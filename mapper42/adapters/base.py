"""Contrato que todo adaptador de modelo cumpre.

O resto do projeto (runner, avaliador, interface) só conversa com esta interface.
Assim a comparação entre modelos é justa: mesmos dados, mesmo avaliador.
Para incluir uma família nova (RF-DETR, Mask R-CNN), basta criar um adaptador
e registrá-lo em adapters/__init__.py.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ExperimentConfig
from ..data.dataset import DatasetPaths


class NotSupported(Exception):
    """Etapa que este adaptador ainda não oferece (ex.: exportação no dummy)."""


@dataclass
class TrainResult:
    weights: Path                       # melhor checkpoint
    curves_csv: Path | None = None      # métricas por época (formato livre, colunas numéricas)
    extra: dict = field(default_factory=dict)  # ex.: VRAM de pico, nº de parâmetros, FLOPs


@dataclass
class PredictResult:
    predictions: list[dict]             # formato COCO (ver eval/coco_eval.py)
    ms_per_image: dict = field(default_factory=dict)  # preprocess / inference / postprocess


class ModelAdapter(ABC):
    family: str = ""
    description: str = ""

    # Os parâmetros que cada família ignora ficam em adapters/__init__.py (UNSUPPORTED).

    @abstractmethod
    def train(self, cfg: ExperimentConfig, ds: DatasetPaths, run_dir: Path) -> TrainResult: ...

    @abstractmethod
    def predict_coco(self, cfg: ExperimentConfig, weights: Path, ds: DatasetPaths, split: str = "val",
                     device: str | None = None) -> PredictResult: ...

    def export_onnx(self, cfg: ExperimentConfig, weights: Path, out_dir: Path) -> Path:
        raise NotSupported(f"{self.family}: exportação ONNX ainda não implementada")

    # ------------------------------------------------------------ utilidades comuns

    @staticmethod
    def write_progress(run_dir: Path, epoch: int, epochs: int, metrics: dict | None = None,
                       stage: str | None = None) -> None:
        """Arquivo lido pela interface para mostrar a barra de progresso."""
        data = {"epoch": min(epoch, epochs), "epochs": epochs, "stage": stage,
                "updated": time.time(), "metrics": metrics or {}}
        tmp = run_dir / "progress.json.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(run_dir / "progress.json")


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def combine_stage_curves(parts: list[tuple[str, Path]], out: Path) -> Path:
    """Junta os CSVs de cada etapa numa curva contínua: época global + coluna 'stage'."""
    import pandas as pd

    frames, offset = [], 0
    for name, csv in parts:
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        if "epoch" not in df.columns:
            df.insert(0, "epoch", range(1, len(df) + 1))
        df["epoch"] = range(offset + 1, offset + len(df) + 1)
        df.insert(1, "stage", name)
        offset += len(df)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    return out

