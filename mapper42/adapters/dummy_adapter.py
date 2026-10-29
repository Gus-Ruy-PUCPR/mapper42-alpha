"""Adaptador de TESTE: não treina rede nenhuma.

Simula épocas (curva de perda fictícia) e "prevê" o próprio gabarito com
ruído: contornos deformados, prédios perdidos, falsos positivos e notas
aleatórias. Serve para testar runner, fila, avaliador e interface sem GPU.
O AP resultante não significa nada.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import ExperimentConfig
from ..data.dataset import DatasetPaths, load_coco
from ..eval.coco_eval import encode_mask
from .base import ModelAdapter, PredictResult, TrainResult


class DummyAdapter(ModelAdapter):
    family = "dummy"
    description = "Teste do pipeline (não treina; prevê o gabarito com ruído)"

    def train(self, cfg: ExperimentConfig, ds: DatasetPaths, run_dir: Path) -> TrainResult:
        rng = np.random.default_rng(cfg.experiment.seed)
        epochs = min(cfg.train.epochs, 20)
        train_dir = run_dir / "train"
        train_dir.mkdir(exist_ok=True)
        curves = train_dir / "results.csv"
        lr = cfg.optimizer.lr
        with curves.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train/seg_loss", "train/box_loss", "val/seg_loss", "lr/pg0"])
            for e in range(1, epochs + 1):
                time.sleep(0.2)
                decay = math.exp(-e / (4 + 40 * lr))
                row = [e, 2.5 * decay + rng.normal(0, .03), 1.2 * decay + rng.normal(0, .02),
                       2.7 * decay + .15 + rng.normal(0, .04), lr * (1 - e / (epochs + 1))]
                w.writerow([f"{v:.5f}" if isinstance(v, float) else v for v in row])
                f.flush()
                self.write_progress(run_dir, e, epochs, {"train/seg_loss": row[1]})
                print(f"[dummy] época {e}/{epochs}  seg_loss={row[1]:.3f}", flush=True)
        weights = train_dir / "dummy_weights.txt"
        weights.write_text("pesos fictícios", encoding="utf-8")
        return TrainResult(weights=weights, curves_csv=curves, extra={"params": 0})

    def predict_coco(self, cfg: ExperimentConfig, weights: Path, ds: DatasetPaths, split: str = "val",
                     device: str | None = None) -> PredictResult:
        rng = np.random.default_rng(cfg.experiment.seed + 1)
        coco = load_coco(ds.coco(split))
        size = {im["id"]: (im["height"], im["width"]) for im in coco["images"]}
        preds = []
        for a in coco["annotations"]:
            if rng.random() < 0.15:
                continue  # prédio não achado
            h, w = size[a["image_id"]]
            m = np.zeros((h, w), np.uint8)
            for p in a["segmentation"]:
                cv2.fillPoly(m, [np.asarray(p).reshape(-1, 2).round().astype(np.int32)], 1)
            k = int(rng.integers(0, 3))
            if k:
                op = cv2.dilate if rng.random() < .5 else cv2.erode
                m = op(m, np.ones((k + 1, k + 1), np.uint8))
            if m.sum() == 0:
                continue
            preds.append({"image_id": a["image_id"], "category_id": 1,
                          "score": float(np.clip(rng.normal(0.7, 0.15), 0.01, 1)),
                          "segmentation": encode_mask(m)})
        for img_id, (h, w) in size.items():  # falsos positivos com nota baixa
            for _ in range(int(rng.integers(0, 3))):
                m = np.zeros((h, w), np.uint8)
                x, y = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
                m[y:y + 15, x:x + 15] = 1
                preds.append({"image_id": img_id, "category_id": 1,
                              "score": float(rng.uniform(0.01, 0.4)), "segmentation": encode_mask(m)})
        return PredictResult(predictions=preds, ms_per_image={"inference": 0.0})
