"""Avaliador único: Mask AP no padrão COCO (pycocotools), igual para todos os modelos.

Os adaptadores entregam previsões neste formato (uma por prédio):

    {"image_id": int, "category_id": 1, "score": float,
     "segmentation": {"size": [h, w], "counts": "<RLE em texto>"}}

Referência das métricas: https://cocodataset.org/#detection-eval

Detalhe importante: o COCO padrão limita a 100 previsões por imagem, e o
`COCOeval.summarize()` calcula o AP geral sempre com esse limite fixo. Em áreas
densas há mais de 100 prédios por imagem, então usamos `max_det` (padrão 300) e
calculamos as métricas direto das matrizes `precision`/`recall` do COCOeval.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

STAT_NAMES = [
    "mask_AP", "mask_AP50", "mask_AP75", "mask_AP_small", "mask_AP_medium", "mask_AP_large",
    "mask_AR1", "mask_AR10", "mask_AR_maxdet", "mask_AR_small", "mask_AR_medium", "mask_AR_large",
]
_PRED_KEYS = ("image_id", "category_id", "score", "segmentation")


def encode_mask(mask: np.ndarray) -> dict:
    """Máscara binária (H, W) -> RLE COCO serializável em JSON."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _load_gt(gt_json: str | Path) -> COCO:
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(gt_json))


def gt_as_predictions(gt_json: str | Path) -> list[dict]:
    """Converte o próprio gabarito em previsões perfeitas. Teste de sanidade: o AP deve dar 1,0."""
    coco = _load_gt(gt_json)
    return [{"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0,
             "segmentation": encode_mask(coco.annToMask(a))} for a in coco.dataset["annotations"]]


def _ap(ev: COCOeval, iou: float | None = None, area: str = "all", mi: int = -1) -> float | None:
    p = ev.eval["precision"]  # [IoU, recall, classe, área, maxDets]
    if iou is not None:
        p = p[np.isclose(ev.params.iouThrs, iou)]
    p = p[:, :, :, ev.params.areaRngLbl.index(area), mi]
    v = p[p > -1]
    return float(v.mean()) if v.size else None  # None = não há objetos dessa faixa


def _ar(ev: COCOeval, area: str = "all", mi: int = -1) -> float | None:
    r = ev.eval["recall"][:, :, ev.params.areaRngLbl.index(area), mi]  # [IoU, classe, área, maxDets]
    v = r[r > -1]
    return float(v.mean()) if v.size else None  # None = não há objetos dessa faixa


def evaluate_segm(gt_json: str | Path, predictions: list[dict], max_det: int = 300) -> dict:
    """Mask AP@[.50:.95], AP50, AP75, AP e AR por tamanho. Devolve um dict de floats."""
    coco_gt = _load_gt(gt_json)
    if not predictions:
        return {k: 0.0 for k in STAT_NAMES} | {"num_predictions": 0, "max_det": int(max_det)}
    # loadRes altera os dicts recebidos (acrescenta bbox/area/id): passamos cópias limpas.
    preds = [{k: p[k] for k in _PRED_KEYS} for p in predictions]
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, iouType="segm")
        ev.params.maxDets = [1, 10, int(max_det)]
        ev.evaluate()
        ev.accumulate()
    out = {
        "mask_AP": _ap(ev), "mask_AP50": _ap(ev, 0.5), "mask_AP75": _ap(ev, 0.75),
        "mask_AP_small": _ap(ev, area="small"), "mask_AP_medium": _ap(ev, area="medium"),
        "mask_AP_large": _ap(ev, area="large"),
        "mask_AR1": _ar(ev, mi=0), "mask_AR10": _ar(ev, mi=1), "mask_AR_maxdet": _ar(ev),
        "mask_AR_small": _ar(ev, "small"), "mask_AR_medium": _ar(ev, "medium"), "mask_AR_large": _ar(ev, "large"),
    }
    out["num_predictions"] = len(predictions)
    out["max_det"] = int(max_det)
    return out


def save_predictions(predictions: list[dict], path: Path) -> None:
    path.write_text(json.dumps(predictions), encoding="utf-8")
