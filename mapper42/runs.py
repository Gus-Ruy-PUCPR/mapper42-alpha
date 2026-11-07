"""Leitura das pastas de rodada para a interface (comparação, curvas, logs)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import psutil
import yaml

from .config import flatten
from .settings import load_settings

METRIC_COLUMNS = {
    "pytorch.mask_AP": "Mask AP",
    "pytorch.mask_AP50": "AP50",
    "pytorch.mask_AP75": "AP75",
    "pytorch.mask_AP_small": "AP small",
    "pytorch.mask_AP_medium": "AP medium",
    "pytorch.mask_AP_large": "AP large",
    "pytorch.mask_AR_maxdet": "AR",
    "onnx.mask_AP": "Mask AP (ONNX)",
    "onnx.ap_diff_vs_pytorch": "Δ AP ONNX",
    "onnx.ms_per_image_cpu.inference": "ms/img ONNX CPU",
    "onnx.size_mb": "ONNX MB",
    "pytorch.ms_per_image.inference": "ms/img PyTorch",
    "train_minutes": "min treino",
    "model.vram_peak_gb": "VRAM GB",
    "model.params": "parâmetros",
    "model.gflops": "GFLOPs",
}

PARAM_COLUMNS = [
    "model.family", "model.variant", "train.strategy", "model.freeze", "model.init_from",
    "optimizer.name", "optimizer.lr", "optimizer.lr_backbone_ratio",
    "optimizer.weight_decay", "scheduler.type", "scheduler.warmup_epochs", "train.epochs",
    "train.batch", "data.imgsz", "data.dataset", "experiment.seed",
]


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _alive(pid) -> bool:
    try:
        return bool(pid) and psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).is_running()
    except psutil.Error:
        return False


def run_info(run_dir: Path) -> dict:
    status = _read_json(run_dir / "status.json")
    state = status.get("state", "?")
    if state == "running" and not _alive(status.get("pid")):
        state = "interrompido"  # o processo morreu sem atualizar o status
    try:
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except OSError:
        cfg = {}
    return {
        "id": run_dir.name, "dir": run_dir, "state": state, "status": status,
        "config": cfg, "metrics": _read_json(run_dir / "metrics.json"),
        "progress": _read_json(run_dir / "progress.json"),
    }


def list_runs() -> list[dict]:
    root = load_settings().runs_dir
    dirs = [d for d in root.iterdir() if d.is_dir() and (d / "status.json").exists()]
    return [run_info(d) for d in sorted(dirs, reverse=True)]


def runs_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = {"id": r["id"], "estado": r["state"],
               "tags": ", ".join(r["config"].get("experiment", {}).get("tags", []))}
        params = flatten(r["config"]) if r["config"] else {}
        for k in PARAM_COLUMNS:
            row[k] = params.get(k)
        m = _flat(r["metrics"])
        for k, label in METRIC_COLUMNS.items():
            row[label] = m.get(k)
        rows.append(row)
    df = pd.DataFrame(rows)
    # Rodadas antigas gravaram alguns campos com outro tipo (ex.: freeze: 0 em vez de "none"). Coluna com tipos
    # misturados vira texto, senão a tabela da interface (Arrow) reclama.
    for col in PARAM_COLUMNS:
        if col in df and df[col].dtype == object:
            kinds = {type(v) for v in df[col] if v is not None}
            if len(kinds) > 1:
                df[col] = df[col].map(lambda v: None if v is None else str(v))
    return df


def read_curves(run: dict) -> pd.DataFrame | None:
    csv = run["status"].get("curves_csv")
    candidates = [Path(csv)] if csv else []
    candidates.append(run["dir"] / "train" / "results.csv")
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            if "epoch" not in df.columns:
                df.insert(0, "epoch", range(1, len(df) + 1))
            return df
    return None


def tail_log(run: dict, lines: int = 80) -> str:
    path = run["dir"] / "log.txt"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    # barras de progresso usam \r: fica só o último estado de cada linha
    clean = [ln.split("\r")[-1] for ln in text.splitlines()]
    return "\n".join(clean[-lines:])
