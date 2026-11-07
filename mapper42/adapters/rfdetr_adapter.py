"""Adaptador da família RF-DETR-Seg (Roboflow, Apache 2.0).

Traduz o schema do projeto para os argumentos do RF-DETR e devolve previsões no formato COCO, para que o
avaliador do projeto (eval/coco_eval.py) meça este modelo do mesmo jeito que mede qualquer outro.

Referências (versão instalada: rfdetr 1.11.2):
  treino        https://rfdetr.roboflow.com/latest/learn/train/  + rfdetr/config.py (TrainConfig)
  customização  https://rfdetr.roboflow.com/latest/learn/train/customization/
  ONNX          https://rfdetr.roboflow.com/latest/exports/onnx/ + rfdetr/models/postprocess.py

Decisões:
  * Os pesos baixados vão para weights/ (RF_HOME), nunca para ~/.roboflow.
  * O RF-DETR lê datasets no layout Roboflow (train/ e valid/ com _annotations.coco.json). Cada rodada monta
    esse layout em run_dir/dataset_rfdetr/ com hardlinks das imagens (não duplica espaço em disco).
  * O progresso por época vem de um callback do PyTorch Lightning. Como RFDETR.train() não aceita callbacks,
    acrescentamos o nosso ao trainer que ele monta (ver _with_progress_callback).
  * A previsão com ONNX usa só onnxruntime + numpy + OpenCV (sem PyTorch), reproduzindo o pré e o
    pós-processamento do RF-DETR. É o embrião do código de inferência da entrega.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import ExperimentConfig
from ..config.schema import MOMENTUM_OPTIMIZERS
from ..families.rfdetr import RFDETR_VARIANTS, RFDETROptions
from ..data.dataset import DatasetPaths, load_coco
from ..eval.coco_eval import encode_mask
from ..settings import load_settings
from ..strategy import Stage, resolve_init_weights, resolve_stages, total_epochs
from .base import ModelAdapter, PredictResult, TrainResult, combine_stage_curves, resolve_device

# nome no schema -> classe do pacote rfdetr
VARIANT_CLASSES = {
    "rfdetr-seg-nano": "RFDETRSegNano",
    "rfdetr-seg-small": "RFDETRSegSmall",
    "rfdetr-seg-medium": "RFDETRSegMedium",
    "rfdetr-seg-large": "RFDETRSegLarge",
}
BEST_CHECKPOINT = "checkpoint_best_total.pth"  # escolhido pelo RF-DETR entre EMA e não-EMA (maior Mask mAP)
ONNX_META = "model_meta.json"                  # o que fica FORA do ONNX: pré e pós-processamento
IMAGENET_MEAN = (0.485, 0.456, 0.406)          # rfdetr/detr.py: RFDETR.means / RFDETR.stds
IMAGENET_STD = (0.229, 0.224, 0.225)


def setup_cache_env() -> None:
    """Faz o RF-DETR (RF_HOME) e o HuggingFace (HF_HOME) guardarem downloads em weights/, dentro do projeto.

    Precisa rodar antes do primeiro `import rfdetr`.
    """
    weights = load_settings().weights_dir
    os.environ.setdefault("RF_HOME", str(weights))
    os.environ.setdefault("HF_HOME", str(weights / "huggingface"))


def _variant_class(variant: str):
    setup_cache_env()
    import rfdetr

    return getattr(rfdetr, VARIANT_CLASSES[variant])


def _torch_device(device: str) -> str:
    d = resolve_device(device)
    return "cpu" if d == "cpu" else f"cuda:{d}"


# ---------------------------------------------------------------- tradução schema -> RF-DETR

def build_aug_config(cfg: ExperimentConfig) -> dict:
    """Augmentations do schema -> aug_config do RF-DETR (formato Albumentations: {"Transform": {kwargs}}).

    O padrão do schema reproduz o preset AUG_AERIAL de rfdetr/datasets/aug_configs.py.
    Um dicionário vazio desliga as augmentations.
    """
    a = cfg.augment
    out: dict[str, dict] = {}
    if a.fliplr > 0:
        out["HorizontalFlip"] = {"p": a.fliplr}
    if a.flipud > 0:
        out["VerticalFlip"] = {"p": a.flipud}
    if a.rot90 > 0:
        out["RandomRotate90"] = {"p": a.rot90}
    if a.degrees > 0:
        out["Rotate"] = {"limit": a.degrees, "p": 0.5}
    if a.color_p > 0 and (a.brightness > 0 or a.contrast > 0):
        out["RandomBrightnessContrast"] = {"brightness_limit": a.brightness, "contrast_limit": a.contrast,
                                           "p": a.color_p}
    return out


def encoder_lr_ratio(cfg: ExperimentConfig) -> float:
    """lr_encoder / lr. Vazio = a proporção dos padrões do TrainConfig do RF-DETR (1,5e-4 / 1e-4)."""
    if cfg.optimizer.lr_backbone_ratio is not None:
        return cfg.optimizer.lr_backbone_ratio
    setup_cache_env()
    from rfdetr.config import TrainConfig

    f = TrainConfig.model_fields
    return f["lr_encoder"].default / f["lr"].default


def build_train_kwargs(cfg: ExperimentConfig, dataset_dir: Path, output_dir: Path, stage: Stage | None = None) -> dict:
    """Argumentos de RFDETRSeg*.train() para uma etapa. Todos existem em rfdetr.config.SegmentationTrainConfig
    (há um teste que confere), exceto device e resolution, que o próprio train() absorve."""
    t, o, s, a, d = cfg.train, cfg.optimizer, cfg.scheduler, cfg.augment, cfg.data
    l = RFDETROptions.model_validate(cfg.options)  # noqa: E741  (pesos das perdas)
    stage = stage or resolve_stages(cfg)[0]
    sched_kwargs: dict = {}
    if s.type == "cosine":
        sched_kwargs["min_factor"] = s.final_lr_ratio
    elif s.step_epoch is not None:
        sched_kwargs["lr_drop"] = s.step_epoch
    opt_kwargs = {"momentum": o.momentum} if o.name in MOMENTUM_OPTIMIZERS else {}
    kwargs = dict(
        dataset_dir=str(dataset_dir), output_dir=str(output_dir),
        epochs=stage.epochs, batch_size=t.batch, num_workers=d.workers, resolution=d.imgsz,
        device=_torch_device(t.device), seed=cfg.experiment.seed,
        amp_dtype="auto" if t.amp else None,  # "auto" = fp16 em GPUs sem bf16 (RTX 2060)
        # otimizador
        optimizer=o.name.lower(), optimizer_kwargs=opt_kwargs,
        lr=stage.lr, lr_encoder=stage.lr * encoder_lr_ratio(cfg), weight_decay=o.weight_decay,
        # scheduler
        lr_scheduler=s.type, lr_scheduler_kwargs=sched_kwargs, warmup_epochs=stage.warmup_epochs,
        # perdas
        cls_loss_coef=l.cls, mask_ce_loss_coef=l.mask_ce, mask_dice_loss_coef=l.mask_dice,
        # augmentation
        aug_config=build_aug_config(cfg), augmentation_backend="cpu",
        multi_scale="per-batch" if a.multi_scale else "off",
        # early stopping
        early_stopping=t.patience > 0, early_stopping_patience=max(t.patience, 1),
        # saída: sem TensorBoard e sem barra de progresso (o log fica legível; o progresso vai para progress.json)
        tensorboard=False, progress_bar=None, run_test=False,
    )
    if t.grad_accum:
        kwargs["grad_accum_steps"] = t.grad_accum
    if t.clip_grad is not None:
        kwargs["clip_max_norm"] = t.clip_grad
    return kwargs


# ---------------------------------------------------------------- dataset no layout do RF-DETR

def build_dataset_view(ds: DatasetPaths, out: Path, fraction: float = 1.0, seed: int = 0) -> Path:
    """Monta out/train e out/valid (imagens + _annotations.coco.json), o layout Roboflow que o RF-DETR lê.

    As imagens entram como hardlink (mesmo arquivo no disco, sem ocupar espaço). Se o hardlink não for possível
    (ex.: dataset em outro disco), elas são copiadas. `fraction` < 1 sorteia parte do treino com a semente.
    """
    for split, folder in (("train", "train"), ("val", "valid")):
        coco = load_coco(ds.coco(split))
        images = coco["images"]
        if split == "train" and fraction < 1.0:
            rng = np.random.default_rng(seed)
            keep = max(1, round(len(images) * fraction))
            idx = sorted(rng.choice(len(images), size=keep, replace=False).tolist())
            images = [images[i] for i in idx]
            ids = {im["id"] for im in images}
            coco = {**coco, "images": images, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}
        dst = out / folder
        dst.mkdir(parents=True, exist_ok=True)
        for im in images:
            src, target = ds.images(split) / im["file_name"], dst / im["file_name"]
            if target.exists():
                continue
            try:
                os.link(src, target)
            except OSError:
                shutil.copy2(src, target)
        (dst / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return out


# ---------------------------------------------------------------- progresso por época

def _progress_callback_cls():
    from pytorch_lightning import Callback

    class EpochProgress(Callback):
        """Atualiza o progresso a cada época e grava uma linha por época em results.csv.

        No PyTorch Lightning, o on_train_epoch_end dos callbacks roda ANTES de as médias da época
        (on_epoch=True, como train/loss) entrarem em callback_metrics (pytorch_lightning/loops/fit_loop.py,
        on_advance_end: hooks e depois _logger_connector.on_epoch_end). Ler ali devolve a média da época
        anterior. Por isso a linha da época N só é gravada no início da época N+1 (ou no fim do treino),
        quando os valores já estão atualizados. O progresso (barra da interface) é avisado na hora.
        """

        def __init__(self, on_progress, on_row):
            self.on_progress, self.on_row = on_progress, on_row
            self.val: dict = {}
            self.pending: int | None = None  # época cuja linha ainda não foi gravada

        def on_validation_epoch_end(self, trainer, pl_module):
            # Só val/*: neste momento as métricas train/* ainda são as da época anterior.
            if not trainer.sanity_checking:
                self.val = {k: v for k, v in _numeric(trainer.callback_metrics).items() if k.startswith("val/")}

        def on_train_epoch_end(self, trainer, pl_module):
            self.pending = trainer.current_epoch + 1
            self.on_progress(self.pending, dict(self.val))

        def on_train_epoch_start(self, trainer, pl_module):
            self._flush(trainer)

        def on_train_end(self, trainer, pl_module):
            self._flush(trainer)

        def _flush(self, trainer):
            if self.pending is not None:
                self.on_row(self.pending, {**_numeric(trainer.callback_metrics), **self.val})
                self.pending = None

    return EpochProgress


def write_curve_row(csv_path: Path, columns: list[str], epoch: int, metrics: dict) -> None:
    """Acrescenta uma linha ao results.csv da etapa. As colunas são fixadas pela 1ª linha."""
    if not columns:
        columns.extend(sorted(metrics))
        csv_path.write_text("epoch," + ",".join(columns) + "\n", encoding="utf-8")
    with csv_path.open("a", encoding="utf-8") as f:
        f.write(f"{epoch}," + ",".join(f"{metrics.get(c, float('nan')):.6g}" for c in columns) + "\n")


def _numeric(metrics) -> dict:
    out = {}
    for k, v in dict(metrics).items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


@contextlib.contextmanager
def _with_progress_callback(callback):
    """Acrescenta `callback` ao trainer que RFDETR.train() monta.

    RFDETR.train() importa build_trainer de rfdetr.training na hora da chamada e não aceita callbacks como
    argumento. A documentação manda estender trainer.callbacks (e não substituir a lista, que tem EMA,
    avaliação COCO e checkpoints). Trocamos rfdetr.training.build_trainer só durante o treino, por uma
    função que chama a original e acrescenta o nosso callback.
    """
    import rfdetr.training as rt

    original = rt.build_trainer

    def build_trainer(*args, **kwargs):
        trainer = original(*args, **kwargs)
        trainer.callbacks.append(callback)
        return trainer

    rt.build_trainer = build_trainer
    try:
        yield
    finally:
        rt.build_trainer = original


# ---------------------------------------------------------------- adaptador

class RFDETRAdapter(ModelAdapter):
    family = "rfdetr"
    description = "RF-DETR-Seg (Roboflow, Apache 2.0)"

    def _load(self, cfg: ExperimentConfig, weights: Path | None, pretrained: bool, freeze_encoder: bool):
        cls = _variant_class(cfg.model.variant)
        device = _torch_device(cfg.train.device)
        if weights is not None:
            # Lê a arquitetura e o nº de classes do próprio checkpoint (cabeça treinada é mantida).
            return cls.from_checkpoint(str(weights), freeze_encoder=freeze_encoder, device=device)
        if pretrained:
            return cls(freeze_encoder=freeze_encoder, device=device)  # baixa os pesos COCO para weights/
        return cls(pretrain_weights=None, freeze_encoder=freeze_encoder, device=device)

    def train(self, cfg: ExperimentConfig, ds: DatasetPaths, run_dir: Path) -> TrainResult:
        stages = resolve_stages(cfg)
        total = total_epochs(stages)
        init = resolve_init_weights(cfg)
        data_dir = build_dataset_view(ds, run_dir / "dataset_rfdetr", cfg.data.fraction, cfg.experiment.seed)
        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        weights: Path | None = init
        offset = 0
        parts: list[tuple[str, Path]] = []
        stage_info, all_args, extra = [], [], {}
        for i, stage in enumerate(stages):
            if stage.freeze not in ("none", "backbone"):  # o schema já impede; proteção extra
                raise ValueError(f"RF-DETR não suporta freeze = {stage.freeze}")
            freeze = stage.freeze == "backbone"
            model = self._load(cfg, weights, stage.pretrained, freeze)
            net = model.model.model
            n_params = int(sum(p.numel() for p in net.parameters()))
            n_frozen = int(sum(p.numel() for p in net.parameters() if not p.requires_grad))
            out_dir = run_dir / ("train" if len(stages) == 1 else f"s{i + 1}_{stage.name}")
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"== Etapa {i + 1}/{len(stages)} '{stage.name}': {stage.epochs} épocas, lr={stage.lr:g}, "
                  f"encoder {'congelado' if freeze else 'treinando'} ({n_frozen:,} de {n_params:,} parâmetros "
                  f"congelados)", flush=True)

            csv_path = out_dir / "results.csv"
            columns: list[str] = []

            def on_progress(epoch, metrics, _offset=offset, _name=stage.name):
                self.write_progress(run_dir, _offset + epoch, total, metrics, stage=_name)
                ap = metrics.get("val/segm_mAP_50_95")
                print(f"   época {_offset + epoch}/{total}" + (f"  Mask mAP (RF-DETR) = {ap:.4f}" if ap is not None
                                                                else ""), flush=True)

            def on_row(epoch, metrics, _csv=csv_path, _cols=columns):
                write_curve_row(_csv, _cols, epoch, metrics)

            args = build_train_kwargs(cfg, data_dir, out_dir, stage)
            all_args.append(args)
            callback = _progress_callback_cls()(on_progress, on_row)
            with _with_progress_callback(callback):
                model.train(**args)
            # Contado depois do treino: antes, a cabeça ainda tem as 90 classes do COCO (o train() a ajusta ao dataset).
            extra["params"] = int(sum(p.numel() for p in model.model.model.parameters()))

            best = out_dir / BEST_CHECKPOINT
            weights = best if best.exists() else out_dir / "last.ckpt"
            if csv_path.exists():
                parts.append((stage.name, csv_path))
                ran = max(0, sum(1 for _ in csv_path.open(encoding="utf-8")) - 1)
            else:
                ran = stage.epochs
            stage_info.append({**stage.as_dict(), "frozen_params": n_frozen, "total_params": n_params,
                               "epochs_run": ran})
            offset += ran

        import yaml

        (run_dir / "train_args.yaml").write_text(yaml.safe_dump(all_args, sort_keys=False), encoding="utf-8")
        if torch is not None and torch.cuda.is_available():
            extra["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        extra["stages"] = stage_info
        extra["init_from"] = str(init) if init else None
        curves = combine_stage_curves(parts, run_dir / "curves.csv") if parts else None
        return TrainResult(weights=weights, curves_csv=curves, extra=extra)

    # ---------------------------------------------------------------- previsão

    def predict_coco(self, cfg: ExperimentConfig, weights: Path, ds: DatasetPaths, split: str = "val",
                     device: str | None = None) -> PredictResult:
        if Path(weights).suffix == ".onnx":
            return predict_coco_onnx(weights, ds, split, cfg.eval.conf)
        from PIL import Image

        cls = _variant_class(cfg.model.variant)
        model = cls.from_checkpoint(str(weights), device=_torch_device(device or cfg.train.device))
        num_classes = int(model.model_config.num_classes)
        coco = load_coco(ds.coco(split))
        preds, ms = [], []
        for im in coco["images"]:
            img = Image.open(ds.images(split) / im["file_name"]).convert("RGB")
            t0 = time.perf_counter()
            det = model.predict(img, threshold=cfg.eval.conf)
            ms.append((time.perf_counter() - t0) * 1000)
            # A cabeça tem num_classes + 1 posições; a última é "fundo" e o predict() não a remove.
            # Contar essas máscaras como prédios inflaria o AP (visto num teste: AP 0,45 com o modelo sem treino).
            keep = np.asarray(det.class_id) < num_classes
            preds.extend(_detections_to_coco(im, det.mask[keep] if det.mask is not None else None,
                                             det.confidence[keep] if det.confidence is not None else None))
        return PredictResult(predictions=preds,
                             ms_per_image={"inference": round(statistics.mean(ms), 2)} if ms else {})

    # ---------------------------------------------------------------- exportação

    def export_onnx(self, cfg: ExperimentConfig, weights: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        cls = _variant_class(cfg.model.variant)
        model = cls.from_checkpoint(str(weights), device="cpu")
        kwargs = dict(output_dir=str(out_dir), format="onnx", dynamic_batch=cfg.export.dynamic,
                      shape=(cfg.data.imgsz, cfg.data.imgsz), verbose=False)
        if cfg.export.opset:
            kwargs["opset_version"] = cfg.export.opset
        exported = Path(model.export(**kwargs))
        target = out_dir / "model.onnx"
        if exported.resolve() != target.resolve():
            shutil.move(str(exported), target)
        mc = model.model_config
        meta = {"resolution": cfg.data.imgsz, "num_select": int(mc.num_select), "num_classes": int(mc.num_classes),
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD, "input": "input", "outputs": ["dets", "labels", "masks"],
                "inside_onnx": "backbone, decoder e cabeças (caixas, logits, máscaras em baixa resolução)",
                "outside_onnx": "redimensionar para resolution×resolution, normalizar (mean/std), sigmoid, "
                                "top-k (num_select) sobre consulta×classe, descartar a posição de fundo "
                                "(rótulo >= num_classes), redimensionar a máscara para o tamanho original, corte > 0"}
        (out_dir / ONNX_META).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return target


# ---------------------------------------------------------------- inferência ONNX (sem PyTorch)

def _detections_to_coco(im: dict, masks, scores) -> list[dict]:
    out = []
    if masks is None or scores is None:
        return out
    h, w = im["height"], im["width"]
    for m, sc in zip(masks, scores):
        m = np.asarray(m, dtype=bool)
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.any():
            out.append({"image_id": im["id"], "category_id": 1, "score": float(sc), "segmentation": encode_mask(m)})
    return out


def preprocess(image_rgb: np.ndarray, resolution: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Imagem RGB uint8 (H, W, 3) -> tensor (1, 3, R, R) float32, igual ao RFDETR.predict
    (resize bilinear sem antialias, depois normalização ImageNet)."""
    x = cv2.resize(image_rgb, (resolution, resolution), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return x.transpose(2, 0, 1)[None]


def postprocess(logits: np.ndarray, masks: np.ndarray, num_select: int, height: int, width: int,
                conf: float = 0.0, num_classes: int | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Saídas de UMA imagem -> (notas, máscaras bool no tamanho original). Reproduz rfdetr PostProcess:
    sigmoid nos logits (Q, C), top-k sobre todos os pares consulta×classe, máscara (Hm, Wm) redimensionada
    com interpolação bilinear e corte em > 0. Com `num_classes`, descarta os rótulos >= num_classes (a posição
    de fundo), como faz a avaliação do próprio RF-DETR e o caminho PyTorch do adaptador."""
    prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    flat = prob.reshape(-1)
    k = min(num_select, flat.size)
    order = np.argsort(-flat, kind="stable")[:k]
    scores = flat[order]
    queries, labels = order // logits.shape[1], order % logits.shape[1]
    out_scores, out_masks = [], []
    for sc, q, lb in zip(scores, queries, labels):
        if sc <= conf or (num_classes is not None and lb >= num_classes):
            continue
        m = cv2.resize(masks[q].astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR) > 0.0
        out_scores.append(sc)
        out_masks.append(m)
    return np.asarray(out_scores), out_masks


def predict_coco_onnx(onnx_path: Path, ds: DatasetPaths, split: str, conf: float) -> PredictResult:
    import onnxruntime as ort

    meta = json.loads((Path(onnx_path).parent / ONNX_META).read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    i_logits, i_masks = names.index("labels"), names.index("masks")  # pelo nome, nunca pela forma
    coco = load_coco(ds.coco(split))
    preds, timing = [], {"preprocess": [], "inference": [], "postprocess": []}
    for im in coco["images"]:
        t0 = time.perf_counter()
        bgr = cv2.imread(str(ds.images(split) / im["file_name"]), cv2.IMREAD_COLOR)
        x = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), meta["resolution"], meta["mean"], meta["std"])
        t1 = time.perf_counter()
        outputs = session.run(None, {meta["input"]: x})
        t2 = time.perf_counter()
        scores, masks = postprocess(outputs[i_logits][0], outputs[i_masks][0], meta["num_select"],
                                    im["height"], im["width"], conf, meta["num_classes"])
        preds.extend(_detections_to_coco(im, masks, scores))
        t3 = time.perf_counter()
        for k, v in zip(timing, (t1 - t0, t2 - t1, t3 - t2)):
            timing[k].append(v * 1000)
    ms = {k: round(statistics.mean(v), 2) for k, v in timing.items() if v}
    return PredictResult(predictions=preds, ms_per_image=ms)


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None
