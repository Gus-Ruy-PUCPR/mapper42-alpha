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
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..config import ExperimentConfig
from ..data.dataset import DatasetPaths, load_coco
from ..eval.coco_eval import encode_mask
from ..strategy import freeze_count, resolve_init_weights, resolve_stages, total_epochs
from .base import ModelAdapter, PredictResult, TrainResult, combine_stage_curves


class DummyAdapter(ModelAdapter):
    family = "dummy"
    description = "Teste do pipeline (não treina; prevê o gabarito com ruído)"

    # Arquitetura fictícia, para exercitar o congelamento por parte.
    N_BACKBONE, N_HEAD = 10, 13

    def train(self, cfg: ExperimentConfig, ds: DatasetPaths, run_dir: Path) -> TrainResult:
        rng = np.random.default_rng(cfg.experiment.seed)
        stages = resolve_stages(cfg)
        init = resolve_init_weights(cfg)
        # O dummy limita as épocas para o teste ser rápido.
        stages = [replace(st, epochs=min(st.epochs, 10)) for st in stages]
        total = total_epochs(stages)
        parts, info, offset, loss = [], [], 0, 2.5
        weights = None
        for i, st in enumerate(stages):
            stage_dir = run_dir / ("train" if len(stages) == 1 else f"s{i + 1}_{st.name}")
            stage_dir.mkdir(exist_ok=True)
            freeze_n = freeze_count(st.freeze, st.freeze_layers, self.N_BACKBONE, self.N_HEAD)
            print(f"[dummy] etapa {i + 1}/{len(stages)} '{st.name}': {st.epochs} épocas, lr={st.lr:g}, "
                  f"congeladas {freeze_n} camadas", flush=True)
            csv_path = stage_dir / "results.csv"
            speed = 0.15 if freeze_n else 0.3  # com o backbone congelado, a perda cai mais devagar
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "train/seg_loss", "train/box_loss", "val/seg_loss", "lr/pg0"])
                for e in range(1, st.epochs + 1):
                    time.sleep(0.1)
                    loss = loss * math.exp(-speed * min(1.0, st.lr * 1000)) + rng.normal(0, .02)
                    row = [e, loss, loss / 2 + rng.normal(0, .01), loss * 1.1 + .15 + rng.normal(0, .03),
                           st.lr * (1 - e / (st.epochs + 1))]
                    w.writerow([f"{v:.5f}" if isinstance(v, float) else v for v in row])
                    f.flush()
                    self.write_progress(run_dir, offset + e, total, {"train/seg_loss": row[1]}, stage=st.name)
                    print(f"[dummy] época {offset + e}/{total}  seg_loss={row[1]:.3f}", flush=True)
            parts.append((st.name, csv_path))
            info.append({**st.as_dict(), "frozen_layers": freeze_n,
                         "total_layers": self.N_BACKBONE + self.N_HEAD, "epochs_run": st.epochs})
            offset += st.epochs
            weights = stage_dir / "dummy_weights.txt"
            weights.write_text("pesos fictícios", encoding="utf-8")
        curves = combine_stage_curves(parts, run_dir / "curves.csv")
        return TrainResult(weights=weights, curves_csv=curves,
                           extra={"params": 0, "stages": info, "init_from": str(init) if init else None})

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
