"""Estratégias de treino -> etapas concretas.

Uma rodada pode ter uma ou mais etapas. Cada etapa treina por N épocas com uma
parte do modelo congelada e um LR próprio; a etapa seguinte começa do melhor
checkpoint da anterior. As estratégias são atalhos para combinações comuns:

    finetune            1 etapa, treina tudo (ou congela o que model.freeze mandar)
    feature_extraction  1 etapa, backbone congelado: só a cabeça aprende
    two_stage           cabeça primeiro (backbone congelado), depois tudo com LR menor
    scratch             1 etapa, pesos aleatórios (sem pré-treino)
    custom              etapas escritas à mão em train.stages
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ExperimentConfig
from .settings import load_settings


@dataclass(frozen=True)
class Stage:
    name: str
    epochs: int
    freeze: str            # none | backbone | backbone_neck | layers
    freeze_layers: int
    lr: float
    warmup_epochs: float
    pretrained: bool       # só faz diferença na 1ª etapa

    def as_dict(self) -> dict:
        return asdict(self)


def resolve_stages(cfg: ExperimentConfig) -> list[Stage]:
    t, m, o, s = cfg.train, cfg.model, cfg.optimizer, cfg.scheduler
    if t.strategy == "finetune":
        return [Stage("finetune", t.epochs, m.freeze, m.freeze_layers, o.lr, s.warmup_epochs, m.pretrained)]
    if t.strategy == "feature_extraction":
        return [Stage("cabeca", t.epochs, "backbone", 0, o.lr, s.warmup_epochs, True)]
    if t.strategy == "scratch":
        return [Stage("do_zero", t.epochs, "none", 0, o.lr, s.warmup_epochs, False)]
    if t.strategy == "two_stage":
        return [
            Stage("cabeca", t.head_epochs, "backbone", 0, o.lr, s.warmup_epochs, True),
            # Na 2ª etapa os pesos já estão adaptados: LR menor e sem warmup para não desfazer o que a cabeça aprendeu.
            Stage("completo", t.epochs - t.head_epochs, "none", 0, o.lr * t.unfreeze_lr_ratio, 0.0, True),
        ]
    if t.strategy == "custom":
        return [Stage(st.name, st.epochs, st.freeze, st.freeze_layers,
                      st.lr if st.lr is not None else o.lr,
                      st.warmup_epochs if st.warmup_epochs is not None else s.warmup_epochs,
                      m.pretrained) for st in t.stages]
    raise ValueError(f"Estratégia desconhecida: {t.strategy}")


def total_epochs(stages: list[Stage]) -> int:
    return sum(st.epochs for st in stages)


# ---------------------------------------------------------------- init_from

def resolve_init_weights(cfg: ExperimentConfig) -> Path | None:
    """Converte model.init_from (id de rodada ou caminho) no arquivo de pesos. None = usar a variante."""
    ref = cfg.model.init_from.strip()
    if not ref:
        return None
    path = Path(ref)
    if path.suffix and path.exists():
        return path
    run_dir = load_settings().runs_dir / ref
    status_file = run_dir / "status.json"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        weights = status.get("weights")
        if status.get("state") == "done" and weights and Path(weights).exists():
            return Path(weights)
        raise FileNotFoundError(f"A rodada '{ref}' não terminou ou não tem pesos salvos (estado: {status.get('state')}).")
    raise FileNotFoundError(f"model.init_from: '{ref}' não é uma rodada em {load_settings().runs_dir} nem um arquivo existente.")


def runs_with_weights() -> list[str]:
    """Ids das rodadas concluídas com pesos, para a lista de seleção da interface (mais recentes primeiro)."""
    root = load_settings().runs_dir
    out = []
    for d in sorted(root.iterdir(), reverse=True):
        f = d / "status.json"
        if not f.exists():
            continue
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if st.get("state") == "done" and st.get("weights") and Path(st["weights"]).exists():
            out.append(d.name)
    return out


# ---------------------------------------------------------------- congelamento por parte

def freeze_count(spec: str, n_layers: int, n_backbone: int, n_head: int) -> int:
    """Quantas camadas iniciais congelar para cada opção (modelos organizados em lista de camadas; hoje, o dummy).

    O RF-DETR não usa esta função: ele só congela o encoder inteiro (freeze_encoder).

    backbone       = as n_backbone primeiras camadas
    backbone_neck  = tudo, exceto a última camada (a cabeça de saída)
    layers         = número informado (limitado ao total)
    """
    total = n_backbone + n_head
    if spec == "none":
        return 0
    if spec == "backbone":
        return n_backbone
    if spec == "backbone_neck":
        return total - 1
    if spec == "layers":
        return min(n_layers, total - 1)
    raise ValueError(f"freeze desconhecido: {spec}")
