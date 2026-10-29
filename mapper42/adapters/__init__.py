"""Registro de adaptadores. Para incluir uma família nova, adicione-a em ADAPTERS."""

from __future__ import annotations

from .base import ModelAdapter, NotSupported, PredictResult, TrainResult


def _ultralytics():
    from .ultralytics_adapter import UltralyticsAdapter
    return UltralyticsAdapter()


def _dummy():
    from .dummy_adapter import DummyAdapter
    return DummyAdapter()


# Carregamento preguiçoso: a interface não precisa importar torch/ultralytics.
ADAPTERS = {
    "ultralytics": _ultralytics,
    "dummy": _dummy,
}

# Parâmetros ignorados por família (a interface mostra desativados, sem importar nada pesado).
UNSUPPORTED = {
    "ultralytics": {
        "optimizer.lr_backbone_ratio": "o Ultralytics usa um único LR para todas as camadas",
        "train.clip_grad": "o Ultralytics fixa o gradient clipping internamente",
    },
    "dummy": {
        "model.variant": "o dummy não usa pesos",
        "optimizer.lr_backbone_ratio": "o dummy não treina",
        "train.clip_grad": "o dummy não treina",
    },
}


def get_adapter(family: str) -> ModelAdapter:
    try:
        return ADAPTERS[family]()
    except KeyError:
        raise ValueError(f"Família de modelo desconhecida: {family}. Opções: {list(ADAPTERS)}") from None


__all__ = ["get_adapter", "ADAPTERS", "UNSUPPORTED", "ModelAdapter", "NotSupported", "TrainResult", "PredictResult"]
