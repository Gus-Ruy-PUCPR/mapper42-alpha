"""Adaptador RF-DETR sem GPU: tradução do schema, dataset no layout Roboflow e inferência ONNX em NumPy."""

import json
import typing

import numpy as np
import pytest
from pydantic import ValidationError

from mapper42.adapters import UNSUPPORTED
from mapper42.adapters.rfdetr_adapter import (VARIANT_CLASSES, build_aug_config, build_dataset_view,
                                              build_train_kwargs, postprocess, preprocess)
from mapper42.config import ExperimentConfig
from mapper42.config.schema import section_model
from mapper42.families.rfdetr import RFDETR_VARIANTS
from mapper42.strategy import resolve_stages

rfdetr = pytest.importorskip("rfdetr")


def cfg(**sections):
    return ExperimentConfig.model_validate(sections)


def kwargs_for(tmp_path, **sections):
    return build_train_kwargs(cfg(**sections), tmp_path / "ds", tmp_path / "out")


# ---------------------------------------------------------------- variantes e argumentos

@pytest.mark.parametrize("variant", list(RFDETR_VARIANTS))
def test_tabela_de_variantes_bate_com_a_biblioteca(variant):
    from rfdetr import config as rc

    mc = getattr(rc, VARIANT_CLASSES[variant] + "Config")()
    resolution, multiple = RFDETR_VARIANTS[variant]
    assert mc.resolution == resolution
    assert mc.patch_size * mc.num_windows == multiple


def test_argumentos_existem_no_rfdetr(tmp_path):
    from rfdetr.config import SegmentationTrainConfig

    kw = kwargs_for(tmp_path, train={"grad_accum": 4, "clip_grad": 0.5}, scheduler={"type": "cosine"})
    absorbed = {"device", "resolution"}  # o próprio RFDETR.train() consome estes dois
    missing = [k for k in kw if k not in absorbed and k not in SegmentationTrainConfig.model_fields]
    assert not missing, f"argumentos desconhecidos para o RF-DETR: {missing}"
    (tmp_path / "ds").mkdir()
    SegmentationTrainConfig(**{k: v for k, v in kw.items() if k not in absorbed})  # valores aceitos


def test_mapeamento_basico(tmp_path):
    kw = kwargs_for(tmp_path, optimizer={"name": "AdamW", "lr": 2e-4, "lr_backbone_ratio": 0.5},
                    scheduler={"type": "cosine", "final_lr_ratio": 0.05}, train={"batch": 2, "grad_accum": 8})
    assert (kw["optimizer"], kw["lr"], kw["lr_encoder"]) == ("adamw", 2e-4, 1e-4)
    assert kw["lr_scheduler"] == "cosine" and kw["lr_scheduler_kwargs"] == {"min_factor": 0.05}
    assert (kw["batch_size"], kw["grad_accum_steps"]) == (2, 8)
    assert kw["optimizer_kwargs"] == {}  # AdamW não recebe momentum
    assert "clip_max_norm" not in kw  # vazio = padrão da biblioteca


def test_lr_encoder_vazio_usa_a_proporcao_padrao(tmp_path):
    from rfdetr.config import TrainConfig

    f = TrainConfig.model_fields
    kw = kwargs_for(tmp_path, optimizer={"lr": 1e-3})
    assert kw["lr_encoder"] == pytest.approx(1e-3 * f["lr_encoder"].default / f["lr"].default)


def test_sgd_recebe_momentum_e_step_recebe_epoca(tmp_path):
    kw = kwargs_for(tmp_path, optimizer={"name": "SGD", "momentum": 0.95}, scheduler={"type": "step", "step_epoch": 7})
    assert kw["optimizer"] == "sgd" and kw["optimizer_kwargs"] == {"momentum": 0.95}
    assert kw["lr_scheduler_kwargs"] == {"lr_drop": 7}


def test_two_stage_reduz_lr_do_encoder_junto(tmp_path):
    c = cfg(train={"strategy": "two_stage", "epochs": 10, "head_epochs": 3},
            optimizer={"lr": 1e-4, "lr_backbone_ratio": 0.5})
    s1, s2 = resolve_stages(c)
    k1 = build_train_kwargs(c, tmp_path, tmp_path, s1)
    k2 = build_train_kwargs(c, tmp_path, tmp_path, s2)
    assert (k1["epochs"], k2["epochs"]) == (3, 7)
    assert k2["lr"] == pytest.approx(1e-5) and k2["lr_encoder"] == pytest.approx(5e-6)
    assert k2["warmup_epochs"] == 0.0


def test_augmentation_padrao_e_desligada():
    aug = build_aug_config(cfg())
    assert set(aug) == {"HorizontalFlip", "VerticalFlip", "RandomRotate90", "RandomBrightnessContrast"}
    zero = {k: 0 for k in ("fliplr", "flipud", "rot90", "degrees", "color_p")}
    assert build_aug_config(cfg(augment=zero)) == {}  # {} desliga as augmentations no RF-DETR


def test_augmentations_sao_conhecidas_pelo_albumentations():
    alb = pytest.importorskip("albumentations")
    aug = build_aug_config(cfg(augment={"degrees": 10}))
    for name, kw in aug.items():
        getattr(alb, name)(**kw)  # nome e argumentos válidos


# ---------------------------------------------------------------- validação do schema

@pytest.mark.parametrize("bad, trecho", [
    ({"data": {"imgsz": 640}}, "múltiplo de 24"),
    ({"model": {"variant": "yolo26n-seg.pt"}}, "não existe no RF-DETR-Seg"),
    ({"model": {"family": "ultralytics"}}, "foi removida"),
    ({"augment": {"mosaic": 1.0}, "loss": {"dfl": 1.5}}, "augment.mosaic"),
])
def test_erros_claros(bad, trecho):
    with pytest.raises(ValidationError, match=trecho):
        cfg(**bad)


def test_nano_aceita_multiplo_de_12():
    assert cfg(model={"variant": "rfdetr-seg-nano"}, data={"imgsz": 312}).data.imgsz == 312


def test_campos_desativados_existem_no_schema():
    for family, fields in UNSUPPORTED.items():
        for path in fields:
            section, name = path.split(".")
            assert name in section_model(section, family).model_fields, (family, path)


def test_otimizadores_existem_no_torch():
    import torch

    names = {n.lower() for n in dir(torch.optim)}
    opts = typing.get_args(ExperimentConfig.model_fields["optimizer"].annotation.model_fields["name"].annotation)
    assert all(o.lower() in names for o in opts)


# ---------------------------------------------------------------- dataset no layout Roboflow

def test_dataset_no_layout_do_rfdetr(synthetic, tmp_path):
    out = build_dataset_view(synthetic, tmp_path / "view", fraction=0.5, seed=1)
    train = json.loads((out / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    valid = json.loads((out / "valid" / "_annotations.coco.json").read_text(encoding="utf-8"))
    assert len(train["images"]) == 6 and len(valid["images"]) == 6  # 50% de 12; validação inteira
    ids = {im["id"] for im in train["images"]}
    assert all(a["image_id"] in ids for a in train["annotations"])
    for im in train["images"]:
        assert (out / "train" / im["file_name"]).exists()
    # mesmo sorteio com a mesma semente
    again = build_dataset_view(synthetic, tmp_path / "view2", fraction=0.5, seed=1)
    train2 = json.loads((again / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    assert [i["file_name"] for i in train2["images"]] == [i["file_name"] for i in train["images"]]


def test_rfdetr_le_o_dataset_montado(synthetic, tmp_path):
    from rfdetr.detr import RFDETR

    out = build_dataset_view(synthetic, tmp_path / "view")
    assert RFDETR._load_classes(str(out)) == ["building"]


# ---------------------------------------------------------------- inferência ONNX em NumPy

def test_posprocessamento_igual_ao_do_rfdetr():
    """O pós-processamento NumPy (usado com o ONNX) dá o mesmo resultado que o PostProcess do RF-DETR."""
    import torch
    from rfdetr.models.postprocess import PostProcess

    rng = np.random.default_rng(0)
    q, c, hm, wm, h, w, k = 50, 2, 24, 24, 97, 130, 20
    logits = rng.normal(size=(q, c)).astype(np.float32)
    masks = rng.normal(size=(q, hm, wm)).astype(np.float32)
    boxes = rng.uniform(0.2, 0.8, size=(q, 4)).astype(np.float32)
    ref = PostProcess(num_select=k)({"pred_logits": torch.from_numpy(logits)[None],
                                     "pred_boxes": torch.from_numpy(boxes)[None],
                                     "pred_masks": torch.from_numpy(masks)[None]},
                                    target_sizes=torch.tensor([[h, w]]))[0]
    scores, ours = postprocess(logits, masks, k, h, w, conf=0.0)
    np.testing.assert_allclose(scores, ref["scores"].numpy(), rtol=1e-5)
    ref_masks = ref["masks"].squeeze(1).numpy()
    assert len(ours) == len(ref_masks)
    for a, b in zip(ours, ref_masks):
        inter, union = (a & b).sum(), (a | b).sum()
        assert union == 0 or inter / union > 0.98  # interpolação do OpenCV x PyTorch: só pixels de borda mudam


def test_posicao_de_fundo_e_descartada():
    """Com 1 classe, a cabeça tem 2 posições; a última é fundo e não pode virar prédio."""
    logits = np.array([[-5.0, 4.0], [2.0, -5.0], [-5.0, 3.0]], np.float32)  # consultas 0 e 2: fundo vence
    masks = np.ones((3, 4, 4), np.float32)
    scores, out = postprocess(logits, masks, 10, 8, 8, conf=0.0, num_classes=1)
    assert len(out) == 3  # top-k pega os 6 pares; sobram os 3 de rótulo 0
    assert scores.max() == pytest.approx(1 / (1 + np.exp(-2.0)))
    all_scores, _ = postprocess(logits, masks, 10, 8, 8, conf=0.0)
    assert len(all_scores) == 6


def test_posprocessamento_respeita_a_nota_minima():
    logits = np.array([[3.0, -9.0], [-3.0, -9.0]], np.float32)  # sigmoid: 0,95 e 0,047
    masks = np.ones((2, 4, 4), np.float32)
    scores, out = postprocess(logits, masks, 10, 8, 8, conf=0.5)
    assert len(scores) == 1 and out[0].shape == (8, 8) and out[0].all()


def test_preprocessamento_igual_ao_do_predict():
    import torch
    import torchvision.transforms.functional as F

    from mapper42.adapters.rfdetr_adapter import IMAGENET_MEAN, IMAGENET_STD

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    ours = preprocess(img, 96)
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    ref = F.normalize(F.resize(t, [96, 96], antialias=False), list(IMAGENET_MEAN), list(IMAGENET_STD))
    assert ours.shape == (1, 3, 96, 96)
    assert np.abs(ours[0] - ref.numpy()).max() < 0.05  # diferença de arredondamento do OpenCV em uint8


def test_curva_usa_a_media_da_propria_epoca():
    """Simula a ordem do PyTorch Lightning: a média da época só entra em callback_metrics DEPOIS do
    on_train_epoch_end. A linha de cada época precisa ter a perda daquela época, não a da anterior."""
    from types import SimpleNamespace

    from mapper42.adapters.rfdetr_adapter import _progress_callback_cls

    rows, progress = {}, []
    cb = _progress_callback_cls()(lambda e, m: progress.append(e), lambda e, m: rows.__setitem__(e, m))
    tr = SimpleNamespace(callback_metrics={}, current_epoch=0, sanity_checking=False)
    for epoch, (loss, ap) in enumerate([(9.0, 0.1), (5.0, 0.4), (2.0, 0.6)]):
        tr.current_epoch = epoch
        cb.on_train_epoch_start(tr, None)
        tr.callback_metrics["val/segm_mAP_50_95"] = ap  # validação no fim da época
        cb.on_validation_epoch_end(tr, None)
        cb.on_train_epoch_end(tr, None)
        tr.callback_metrics["train/loss"] = loss  # _logger_connector.on_epoch_end (depois dos hooks)
    cb.on_train_end(tr, None)
    assert progress == [1, 2, 3]
    assert [rows[e]["train/loss"] for e in (1, 2, 3)] == [9.0, 5.0, 2.0]
    assert [rows[e]["val/segm_mAP_50_95"] for e in (1, 2, 3)] == [0.1, 0.4, 0.6]


def test_callback_de_progresso_restaura_build_trainer():
    import rfdetr.training as rt

    from mapper42.adapters.rfdetr_adapter import _with_progress_callback

    original = rt.build_trainer
    with _with_progress_callback(object()):
        assert rt.build_trainer is not original
    assert rt.build_trainer is original
