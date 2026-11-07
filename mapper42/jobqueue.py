"""Fila sequencial de rodadas (há uma GPU só: uma rodada por vez).

    queue/pending/*.yaml   esperando (ordem = nome do arquivo)
    queue/done/*.yaml      já processados
    queue/worker.json      pid do worker em execução

Cada rodada roda num processo Python separado: a memória da GPU é liberada
entre uma rodada e outra, e fechar o navegador não interrompe nada.

    python -m mapper42.jobqueue add configs/E0_baseline_rfdetr_seg_small.yaml
    python -m mapper42.jobqueue worker        # processa até a fila esvaziar
    python -m mapper42.jobqueue status
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .config import ExperimentConfig, dump_config, expand, load_config
from .runner import new_run_dir, write_status
from .settings import PROJECT_ROOT, load_settings


def _dirs():
    q = load_settings().queue_dir
    pending, done = q / "pending", q / "done"
    pending.mkdir(parents=True, exist_ok=True)
    done.mkdir(parents=True, exist_ok=True)
    return q, pending, done


def enqueue(cfg: ExperimentConfig) -> list[Path]:
    """Expande a varredura e cria uma pasta de rodada + um item na fila para cada combinação."""
    _, pending, _ = _dirs()
    items = []
    for i, (label, c) in enumerate(expand(cfg)):
        run_dir = new_run_dir(c, label)
        dump_config(c, run_dir / "config.yaml", include_sweep=False)
        write_status(run_dir, state="queued", queued=time.time())
        item = pending / f"{time.strftime('%Y%m%d-%H%M%S')}_{i:03d}_{run_dir.name}.json"
        item.write_text(json.dumps({"run_dir": str(run_dir)}), encoding="utf-8")
        items.append(run_dir)
    return items


def pending_items() -> list[dict]:
    _, pending, _ = _dirs()
    out = []
    for f in sorted(pending.glob("*.json")):
        try:
            out.append({"file": f, **json.loads(f.read_text(encoding="utf-8"))})
        except (OSError, json.JSONDecodeError):
            continue
    return out


def remove_pending(run_dir: str | Path) -> bool:
    for item in pending_items():
        if Path(item["run_dir"]) == Path(run_dir):
            _, _, done = _dirs()
            shutil.move(str(item["file"]), done / item["file"].name)
            write_status(Path(run_dir), state="cancelled", finished=time.time())
            return True
    return False


# ---------------------------------------------------------------- worker

def worker_pid() -> int | None:
    q, _, _ = _dirs()
    f = q / "worker.json"
    if not f.exists():
        return None
    try:
        pid = json.loads(f.read_text(encoding="utf-8"))["pid"]
        p = psutil.Process(pid)
        if p.is_running() and any("mapper42.jobqueue" in part for part in p.cmdline()):
            return pid
    except (psutil.Error, KeyError, json.JSONDecodeError, OSError):
        pass
    return None


def _child_env() -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"  # bibliotecas imprimem emojis/acentos; o console do Windows quebra sem isso
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    weights = load_settings().weights_dir
    env.setdefault("RF_HOME", str(weights))                 # pesos do RF-DETR em weights/, não em ~/.roboflow
    env.setdefault("HF_HOME", str(weights / "huggingface"))  # cache do HuggingFace também dentro do projeto
    return env


def run_worker(watch: bool = False) -> None:
    q, pending, done = _dirs()
    if worker_pid():
        print("Já existe um worker rodando.")
        return
    (q / "worker.json").write_text(json.dumps({"pid": os.getpid(), "started": time.time()}), encoding="utf-8")
    settings = load_settings()
    try:
        while True:
            items = pending_items()
            if not items:
                if not watch:
                    break
                time.sleep(5)
                continue
            item = items[0]
            run_dir = Path(item["run_dir"])
            shutil.move(str(item["file"]), done / item["file"].name)
            print(f"[worker] iniciando {run_dir.name}", flush=True)
            with (run_dir / "log.txt").open("w", encoding="utf-8", errors="replace") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "mapper42.runner", str(run_dir / "config.yaml"), "--run-dir", str(run_dir)],
                    cwd=settings.weights_dir,  # pesos pré-treinados são baixados aqui, uma vez só
                    stdout=log, stderr=subprocess.STDOUT, env=_child_env())
                write_status(run_dir, pid=proc.pid)
                code = proc.wait()
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            if status.get("state") in ("running", "queued"):
                write_status(run_dir, state="stopped" if code != 0 else "done", finished=time.time(),
                             error=status.get("error") or (f"processo terminou com código {code}" if code else None))
            print(f"[worker] {run_dir.name}: código {code}", flush=True)
    finally:
        (q / "worker.json").unlink(missing_ok=True)


def start_worker_background() -> int:
    """Inicia o worker desacoplado da interface (continua mesmo se o Streamlit fechar)."""
    if pid := worker_pid():
        return pid
    q, _, _ = _dirs()
    log = (q / "worker.log").open("a", encoding="utf-8")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-m", "mapper42.jobqueue", "worker"], cwd=PROJECT_ROOT,
                            stdout=log, stderr=subprocess.STDOUT, env=_child_env(), **kwargs)
    return proc.pid


def stop_run(run_dir: Path) -> bool:
    """Interrompe uma rodada em execução (e os processos filhos do dataloader)."""
    status_file = run_dir / "status.json"
    if not status_file.exists():
        return False
    pid = json.loads(status_file.read_text(encoding="utf-8")).get("pid")
    if not pid:
        return False
    try:
        parent = psutil.Process(pid)
        procs = parent.children(recursive=True) + [parent]
        for p in procs:
            p.terminate()
        _, alive = psutil.wait_procs(procs, timeout=10)
        for p in alive:
            p.kill()
    except psutil.NoSuchProcess:
        pass
    write_status(run_dir, state="stopped", finished=time.time(), error="interrompido pelo usuário")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fila de rodadas do mapper42-alpha.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_add = sub.add_parser("add", help="Adiciona um YAML (expande a varredura)")
    a_add.add_argument("config", type=Path)
    a_add.add_argument("--start", action="store_true", help="Inicia o worker em seguida")
    a_w = sub.add_parser("worker", help="Processa a fila")
    a_w.add_argument("--watch", action="store_true", help="Continua esperando novos itens")
    sub.add_parser("status", help="Mostra a fila")
    a = ap.parse_args(argv)

    if a.cmd == "add":
        runs = enqueue(load_config(a.config))
        print(f"{len(runs)} rodada(s) na fila:")
        for r in runs:
            print("  ", r.name)
        if a.start:
            run_worker()
    elif a.cmd == "worker":
        run_worker(watch=a.watch)
    else:
        print("worker:", worker_pid() or "parado")
        for item in pending_items():
            print("  pendente:", Path(item["run_dir"]).name)


if __name__ == "__main__":
    main()
