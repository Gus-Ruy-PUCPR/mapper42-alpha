"""O que uma família de modelos declara sobre si mesma.

Este módulo e os arquivos de cada família são LEVES: não importam torch nem a biblioteca do modelo.
A interface e o schema leem tudo daqui sem esperar o carregamento de um framework pesado.
O código que treina fica no adaptador (`mapper42/adapters/`), carregado só na hora de rodar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict


class FamilyOptions(BaseModel):
    """Base das opções próprias de uma família (seção `options:` do YAML).

    extra="forbid": uma opção digitada errado vira erro, não é ignorada em silêncio.
    """

    model_config = ConfigDict(extra="forbid")


class NoOptions(FamilyOptions):
    """Família sem opções próprias."""


@dataclass(frozen=True)
class FamilySpec:
    name: str
    label: str
    description: str
    # "modulo:Classe" do adaptador; importado só quando a rodada começa.
    adapter: str
    # Variantes: nome -> (resolução padrão, múltiplo exigido em data.imgsz). None = a família não usa variantes.
    variants: Optional[dict[str, tuple[int, int]]] = None
    # Variante usada quando o YAML não diz qual (None = a primeira de `variants`).
    default_variant: Optional[str] = None
    # Valores de model.freeze (e das etapas) que a família entende.
    freeze: frozenset[str] = frozenset({"none"})
    # Campos que a família ignora: "secao.campo" -> motivo (a interface mostra desativado, com o motivo).
    unsupported: dict[str, str] = field(default_factory=dict)
    # Opções próprias (seção options:) e o texto do "?" de cada uma ("options.<campo>" -> texto).
    options: type[FamilyOptions] = NoOptions
    help: dict[str, str] = field(default_factory=dict)
    # Campos antigos do YAML que viraram options: ("loss", "cls") -> "cls". Mantém YAMLs antigos válidos.
    legacy_options: dict[tuple[str, str], str] = field(default_factory=dict)
    # Validação extra da config inteira; recebe o ExperimentConfig e levanta ValueError com a mensagem.
    validate: Optional[Callable[[Any], None]] = None
    # Toda família de verdade precisa exportar ONNX (formato da entrega). Só a de teste fica dispensada.
    requires_onnx: bool = True

    @property
    def first_variant(self) -> Optional[str]:
        if not self.variants:
            return None
        return self.default_variant or next(iter(self.variants))
