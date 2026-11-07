"""Adaptadores: o código que treina, prevê e exporta cada família.

O que cada família suporta (variantes, freeze, campos ignorados, opções) fica em `mapper42/families/`.
Aqui só carregamos o adaptador indicado no FamilySpec, e só na hora de rodar: a interface não importa torch.
"""

from __future__ import annotations

import importlib

from ..families import FAMILIES, get_family
from .base import ModelAdapter, NotSupported, PredictResult, TrainResult

# Parâmetros ignorados por família (a interface mostra desativados, com o motivo). Derivado do registro.
UNSUPPORTED = {name: spec.unsupported for name, spec in FAMILIES.items()}


def get_adapter(family: str) -> ModelAdapter:
    module, cls = get_family(family).adapter.split(":")
    return getattr(importlib.import_module(module), cls)()


__all__ = ["get_adapter", "UNSUPPORTED", "ModelAdapter", "NotSupported", "TrainResult", "PredictResult"]
