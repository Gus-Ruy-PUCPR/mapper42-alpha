"""Executa UMA rodada: treino -> previsão na validação -> Mask AP -> ONNX -> AP do ONNX.

Tudo vai para a pasta da rodada (runs/<id>/), que é a única coisa que a interface lê:

    config.yaml      configuração exata usada
    status.json      queued | running | done | failed | stopped (+ pid, horários, erro)
    progress.json    época atual (atualizado pelo adaptador)
    log.txt          saída do treino (quando roda pela fila)
    metrics.json     métricas finais (PyTorch e ONNX)
    train/           arquivos da biblioteca (checkpoints, results.csv, gráficos)
    export/model.onnx

Uso direto, sem a interface:
    python -m mapper42.runner configs/smoke_dummy.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
import traceback
from pathlib import Path

from .adapters import NotSupported, get_adapter
from .config import ExperimentConfig, dump_config, load_config
from .data.dataset import resolve_dataset
from .eval.coco_eval import evaluate_segm, save_predictions
from .settings import load_settings


def new_run_dir(cfg: ExperimentConfig, label: str = "") -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", cfg.experiment.name).strip("-")[:40] or "run"
    suffix = f"_{label}" if label else ""
    base = load_settings().runs_dir / f"{stamp}_{name}{suffix}"
    run_dir, k = base, 1
    while run_dir.exists():
        k += 1
        run_dir = base.with_name(f"{base.name}-{k}")
    run_dir.mkdir(parents=True)
    return run_dir


def write_status(run_dir: Path, **fields) -> dict:
    path = run_dir / "status.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.update(fields)
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return data


def _environment() -> dict:
    env = {"python": platform.python_version(), "os": platform.platform()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    from importlib.metadata import PackageNotFoundError, version
    for pkg in ("rfdetr", "pytorch_lightning", "onnxruntime"):
        try:
            env[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return env


def run(cfg: ExperimentConfig, run_dir: Path) -> dict:
    dump_config(cfg, run_dir / "config.yaml", include_sweep=False)
    write_status(run_dir, state="running", pid=os.getpid(), started=time.time(), error=None)
    adapter = get_adapter(cfg.model.family)
    ds = resolve_dataset(cfg.data.dataset)
    metrics: dict = {"environment": _environment(), "dataset": str(ds.root)}

    print(f"== Treino: {cfg.model.family} / {cfg.model.variant} em {ds.name}", flush=True)
    t0 = time.time()
    tr = adapter.train(cfg, ds, run_dir)
    metrics["train_minutes"] = round((time.time() - t0) / 60, 2)
    metrics["model"] = tr.extra
    write_status(run_dir, weights=str(tr.weights), curves_csv=str(tr.curves_csv) if tr.curves_csv else None)

    print("== Avaliação COCO na validação (PyTorch)", flush=True)
    pr = adapter.predict_coco(cfg, tr.weights, ds, "val")
    save_predictions(pr.predictions, run_dir / "predictions_val.json")
    metrics["pytorch"] = evaluate_segm(ds.coco("val"), pr.predictions, cfg.eval.max_det)
    metrics["pytorch"]["ms_per_image"] = pr.ms_per_image
    print(f"   Mask AP = {metrics['pytorch']['mask_AP']:.4f}", flush=True)

    if cfg.export.enabled:
        try:
            print("== Exportação ONNX", flush=True)
            onnx_path = adapter.export_onnx(cfg, tr.weights, run_dir / "export")
            metrics["onnx"] = {"path": str(onnx_path), "size_mb": round(onnx_path.stat().st_size / 2 ** 20, 2)}
            if cfg.export.eval_onnx:
                print("== Avaliação COCO na validação (ONNX, CPU)", flush=True)
                po = adapter.predict_coco(cfg, onnx_path, ds, "val", device="cpu")
                ev = evaluate_segm(ds.coco("val"), po.predictions, cfg.eval.max_det)
                metrics["onnx"].update(ev)
                metrics["onnx"]["ms_per_image_cpu"] = po.ms_per_image
                metrics["onnx"]["ap_diff_vs_pytorch"] = round(ev["mask_AP"] - metrics["pytorch"]["mask_AP"], 4)
                print(f"   Mask AP (ONNX) = {ev['mask_AP']:.4f}", flush=True)
        except NotSupported as e:
            metrics["onnx"] = {"skipped": str(e)}
            print(f"   {e}", flush=True)

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_status(run_dir, state="done", finished=time.time())
    print(f"== Rodada concluída: {run_dir}", flush=True)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description="Executa uma rodada do mapper42-alpha.")
    ap.add_argument("config", type=Path, help="YAML do experimento (sem varredura; a fila expande varreduras)")
    ap.add_argument("--run-dir", type=Path, help="Pasta da rodada (criada pela fila). Se omitida, é criada agora.")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if cfg.sweep:
        raise SystemExit("Este YAML tem varredura. Envie pela fila: python -m mapper42.jobqueue add <yaml>")
    run_dir = a.run_dir or new_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        run(cfg, run_dir)
    except KeyboardInterrupt:
        write_status(run_dir, state="stopped", finished=time.time())
        raise
    except Exception as e:
        write_status(run_dir, state="failed", finished=time.time(), error=f"{type(e).__name__}: {e}",
                     traceback=traceback.format_exc())
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":  # obrigatório no Windows (dataloaders criam processos novos)
    main()
