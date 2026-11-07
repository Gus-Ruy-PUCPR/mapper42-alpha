"""Família de TESTE: não treina nada; serve para testar pipeline e interface sem GPU."""

from __future__ import annotations

from .base import FamilySpec

SPEC = FamilySpec(
    name="dummy",
    label="dummy (teste)",
    description="Teste do pipeline (não treina; prevê o gabarito com ruído)",
    adapter="mapper42.adapters.dummy_adapter:DummyAdapter",
    variants=None,
    requires_onnx=False,
    # Arquitetura fictícia em lista de camadas: exercita todos os modos de congelamento.
    freeze=frozenset({"none", "backbone", "backbone_neck", "layers"}),
    unsupported={
        "model.variant": "o dummy não usa pesos",
        "optimizer.lr_backbone_ratio": "o dummy não treina",
        "train.clip_grad": "o dummy não treina",
    },
)
