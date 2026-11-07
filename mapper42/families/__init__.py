"""Registro das famílias de modelos.

Para incluir uma família nova:
  1. crie `mapper42/families/<nome>.py` com um `SPEC = FamilySpec(...)` (variantes, freeze aceitos, campos
     ignorados, opções próprias e os textos de ajuda delas);
  2. crie o adaptador em `mapper42/adapters/<nome>_adapter.py` (train / predict_coco / export_onnx);
  3. acrescente o SPEC em FAMILIES abaixo.
O schema, a interface e os testes de contrato leem tudo daqui; não é preciso mexer neles.
"""

from __future__ import annotations

from . import dummy, rfdetr
from .base import FamilyOptions, FamilySpec, NoOptions

FAMILIES: dict[str, FamilySpec] = {s.name: s for s in (rfdetr.SPEC, dummy.SPEC)}
DEFAULT_FAMILY = "rfdetr"


def get_family(name: str) -> FamilySpec:
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f"família de modelo desconhecida: {name}. Opções: {', '.join(FAMILIES)}") from None


__all__ = ["FAMILIES", "DEFAULT_FAMILY", "FamilySpec", "FamilyOptions", "NoOptions", "get_family"]
