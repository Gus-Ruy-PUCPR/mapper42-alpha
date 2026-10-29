"""Adaptador da família Ultralytics (YOLOv8, YOLO11, YOLO26 em segmentação).

Traduz o schema do projeto para os argumentos do `model.train()` do Ultralytics.
Referências:
  argumentos de treino  https://docs.ultralytics.com/usage/cfg
  callbacks             https://docs.ultralytics.com/usage/callbacks
  exportação            https://docs.ultralytics.com/modes/export

Licença do Ultralytics: AGPL-3.0 (ver plano, seção Riscos).
"""

from __future__ import annotations

import shutil
import statistics
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..config import ExperimentConfig
from ..data.dataset import DatasetPaths, load_coco
from ..eval.coco_eval import encode_mask
from .base import ModelAdapter, PredictResult, TrainResult, resolve_device


class UltralyticsAdapter(ModelAdapter):
    family = "ultralytics"
    description = "YOLOv8 / YOLO11 / YOLO26 (segmentação), biblioteca Ultralytics"

    # ---------------------------------------------------------------- treino

    def _dataset_yaml(self, ds: DatasetPaths, run_dir: Path) -> Path:
        """YAML do Ultralytics gerado na hora, com caminho absoluto (o dataset pode mudar de pasta)."""
        path = run_dir / "dataset_ultralytics.yaml"
        data = {"path": str(ds.root.resolve()), "train": "images/train", "val": "images/val",
                "names": {0: "building"}}
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        return path

    def build_train_args(self, cfg: ExperimentConfig, data_yaml: Path, run_dir: Path) -> dict:
        t, o, s, l, a, d = cfg.train, cfg.optimizer, cfg.scheduler, cfg.loss, cfg.augment, cfg.data
        args = dict(
            data=str(data_yaml), epochs=t.epochs, batch=t.batch, imgsz=d.imgsz,
            device=resolve_device(t.device), workers=d.workers,
            cache={"none": False, "ram": "ram", "disk": "disk"}[d.cache],
            fraction=d.fraction, patience=t.patience or t.epochs + 1, amp=t.amp,
            seed=cfg.experiment.seed, deterministic=True,
            # otimizador
            optimizer=o.name, lr0=o.lr, momentum=o.momentum, weight_decay=o.weight_decay,
            # scheduler
            cos_lr=(s.type == "cosine"), lrf=s.final_lr_ratio, warmup_epochs=s.warmup_epochs,
            warmup_momentum=s.warmup_momentum, warmup_bias_lr=s.warmup_bias_lr,
            # perdas
            box=l.box, cls=l.cls, dfl=l.dfl, overlap_mask=l.overlap_mask, mask_ratio=l.mask_ratio,
            # augmentation
            fliplr=a.fliplr, flipud=a.flipud, degrees=a.degrees, translate=a.translate, scale=a.scale,
            hsv_h=a.hsv_h, hsv_s=a.hsv_s, hsv_v=a.hsv_v, mosaic=a.mosaic, close_mosaic=a.close_mosaic,
            copy_paste=a.copy_paste, mixup=a.mixup,
            # saída
            project=str(run_dir), name="train", exist_ok=True, plots=True, verbose=True, val=True,
        )
        if cfg.model.freeze:
            args["freeze"] = cfg.model.freeze
        if t.grad_accum:
            # O Ultralytics acumula até o "lote nominal" nbs: accumulate = round(nbs / batch).
            args["nbs"] = t.batch * t.grad_accum
        return args

    def train(self, cfg: ExperimentConfig, ds: DatasetPaths, run_dir: Path) -> TrainResult:
        from ultralytics import YOLO

        variant = cfg.model.variant
        if not cfg.model.pretrained:
            variant = variant.replace(".pt", ".yaml")  # mesma arquitetura, pesos aleatórios
        model = YOLO(variant, task="segment")
        extra = self._model_size(model, cfg.data.imgsz)

        def on_fit_epoch_end(trainer):
            metrics = {k: float(v) for k, v in (trainer.metrics or {}).items() if _is_number(v)}
            self.write_progress(run_dir, trainer.epoch + 1, trainer.epochs, metrics)

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        args = self.build_train_args(cfg, self._dataset_yaml(ds, run_dir), run_dir)
        (run_dir / "train_args.yaml").write_text(yaml.safe_dump(args, sort_keys=False), encoding="utf-8")

        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model.train(**args)
        if torch is not None and torch.cuda.is_available():
            extra["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)

        save_dir = Path(model.trainer.save_dir)
        best = save_dir / "weights" / "best.pt"
        if not best.exists():
            best = save_dir / "weights" / "last.pt"
        csv = save_dir / "results.csv"
        return TrainResult(weights=best, curves_csv=csv if csv.exists() else None, extra=extra)

    @staticmethod
    def _model_size(model, imgsz: int) -> dict:
        out = {}
        try:
            out["params"] = int(sum(p.numel() for p in model.model.parameters()))
        except Exception:
            pass
        try:
            from ultralytics.utils.torch_utils import get_flops
            out["gflops"] = round(float(get_flops(model.model, imgsz)), 2)
        except Exception:
            pass
        return out

    # ---------------------------------------------------------------- previsão

    def predict_coco(self, cfg: ExperimentConfig, weights: Path, ds: DatasetPaths, split: str = "val",
                     device: str | None = None) -> PredictResult:
        from ultralytics import YOLO

        model = YOLO(str(weights), task="segment")
        coco = load_coco(ds.coco(split))
        images = coco["images"]
        device = device or resolve_device(cfg.train.device)
        preds, speeds = [], {"preprocess": [], "inference": [], "postprocess": []}
        chunk = 16
        for i in range(0, len(images), chunk):
            batch = images[i:i + chunk]
            results = model.predict(
                source=[str(ds.images(split) / im["file_name"]) for im in batch],
                imgsz=cfg.data.imgsz, conf=cfg.eval.conf, iou=cfg.eval.nms_iou, max_det=cfg.eval.max_det,
                retina_masks=True,  # máscaras na resolução original da imagem
                device=device, verbose=False, stream=True,
            )
            for im, r in zip(batch, results):
                for k in speeds:
                    if r.speed and r.speed.get(k) is not None:
                        speeds[k].append(float(r.speed[k]))
                if r.masks is None or r.boxes is None or len(r.boxes) == 0:
                    continue
                masks = r.masks.data.cpu().numpy() > 0.5
                scores = r.boxes.conf.cpu().numpy()
                h, w = im["height"], im["width"]
                for m, sc in zip(masks, scores):
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    if not m.any():
                        continue
                    preds.append({"image_id": im["id"], "category_id": 1, "score": float(sc),
                                  "segmentation": encode_mask(m)})
        ms = {k: round(statistics.mean(v), 2) for k, v in speeds.items() if v}
        return PredictResult(predictions=preds, ms_per_image=ms)

    # ---------------------------------------------------------------- exportação

    def export_onnx(self, cfg: ExperimentConfig, weights: Path, out_dir: Path) -> Path:
        from ultralytics import YOLO

        out_dir.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(weights), task="segment")
        kwargs = dict(format="onnx", imgsz=cfg.data.imgsz, dynamic=cfg.export.dynamic,
                      simplify=cfg.export.simplify, device="cpu")
        if cfg.export.opset:
            kwargs["opset"] = cfg.export.opset
        exported = Path(model.export(**kwargs))  # devolve o caminho do .onnx
        target = out_dir / "model.onnx"
        shutil.copy2(exported, target)
        return target


def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None

