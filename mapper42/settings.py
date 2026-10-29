"""Configurações da máquina (onde ficam dados, rodadas e pesos).

Ficam em `settings.yaml` na raiz do projeto (copie de `settings.example.yaml`).
Variáveis de ambiente MAPPER42_DATA_DIR, MAPPER42_RUNS_DIR etc. têm prioridade.

Recomendação: aponte data_dir e runs_dir para uma pasta FORA do OneDrive.
Datasets e checkpoints são grandes e o OneDrive tentaria sincronizar tudo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = PROJECT_ROOT / "settings.yaml"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    runs_dir: Path
    queue_dir: Path
    weights_dir: Path
    configs_dir: Path


def _resolve(value: str | None, default: Path) -> Path:
    if not value:
        return default
    p = Path(os.path.expandvars(os.path.expanduser(value)))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_settings() -> Settings:
    raw: dict = {}
    if SETTINGS_FILE.exists():
        raw = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8")) or {}

    def pick(key: str, default: Path) -> Path:
        env = os.environ.get(f"MAPPER42_{key.upper()}")
        return _resolve(env or raw.get(key), default)

    s = Settings(
        data_dir=pick("data_dir", PROJECT_ROOT / "data"),
        runs_dir=pick("runs_dir", PROJECT_ROOT / "runs"),
        queue_dir=pick("queue_dir", PROJECT_ROOT / "queue"),
        weights_dir=pick("weights_dir", PROJECT_ROOT / "weights"),
        configs_dir=PROJECT_ROOT / "configs",
    )
    for d in (s.data_dir, s.runs_dir, s.queue_dir, s.weights_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s


def is_inside_onedrive(path: Path) -> bool:
    return "onedrive" in str(path).lower()
