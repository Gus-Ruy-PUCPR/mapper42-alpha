"""Varredura de parâmetros: um YAML base + listas de valores -> várias rodadas.

Exemplo no YAML:

    sweep:
      optimizer.name: [SGD, Adam, AdamW]

gera 3 rodadas iguais, exceto pelo otimizador. O guia pede "uma mudança por vez":
com mais de uma chave, o produto cartesiano é gerado, mas a interface avisa.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

from .schema import ExperimentConfig, flatten


class SweepError(ValueError):
    pass


def _set_path(data: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            raise SweepError(f"Parâmetro desconhecido na varredura: '{dotted}'")
        node = node[p]
    if parts[-1] not in node:
        raise SweepError(f"Parâmetro desconhecido na varredura: '{dotted}'")
    node[parts[-1]] = value


def _short(value: Any) -> str:
    text = str(value)
    return "".join(c if c.isalnum() or c in "-." else "-" for c in text)[:20]


def expand(cfg: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Devolve [(rótulo, config)] já validadas. Sem varredura, devolve a própria config."""
    base = cfg.model_dump(mode="json")
    sweep = base.pop("sweep", {}) or {}
    if not sweep:
        return [("", ExperimentConfig.model_validate(base))]

    valid_keys = set(flatten(base))
    for key, values in sweep.items():
        if key not in valid_keys:
            raise SweepError(f"Parâmetro desconhecido na varredura: '{key}'")
        if not isinstance(values, list) or not values:
            raise SweepError(f"A varredura de '{key}' precisa de uma lista com ao menos um valor.")

    keys = list(sweep)
    out: list[tuple[str, ExperimentConfig]] = []
    for combo in itertools.product(*(sweep[k] for k in keys)):
        data = copy.deepcopy(base)
        label_parts = []
        for k, v in zip(keys, combo):
            _set_path(data, k, v)
            label_parts.append(f"{k.split('.')[-1]}-{_short(v)}")
        label = "_".join(label_parts)
        data["experiment"]["tags"] = list(dict.fromkeys(data["experiment"]["tags"] + [label]))
        out.append((label, ExperimentConfig.model_validate(data)))
    return out
