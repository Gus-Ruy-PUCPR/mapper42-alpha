"""Pipeline completo com o adaptador dummy: fila -> runner -> avaliador -> leitura pela interface."""

import json

import yaml

from mapper42.config import ExperimentConfig
from mapper42.data.dataset import dataset_stats
from mapper42.jobqueue import enqueue, pending_items, run_worker
from mapper42.runs import list_runs, read_curves, runs_table


def test_dataset_sintetico(synthetic):
    st = dataset_stats(synthetic)
    assert st["train"]["images"] == 12 and st["val"]["images"] == 6
    label = next(synthetic.labels("train").glob("*.txt")).read_text().splitlines()
    if label:
        parts = label[0].split()
        assert parts[0] == "0" and all(0 <= float(v) <= 1 for v in parts[1:])


def test_fila_com_varredura(synthetic):
    cfg = ExperimentConfig.model_validate({
        "experiment": {"name": "teste"}, "data": {"dataset": "synthetic"},
        "model": {"family": "dummy"}, "train": {"epochs": 2}, "export": {"enabled": False},
        "sweep": {"optimizer.lr": [0.001, 0.01]},
    })
    created = enqueue(cfg)
    assert len(created) == 2 and len(pending_items()) == 2
    run_worker()
    assert not pending_items()
    runs = list_runs()
    assert {r["state"] for r in runs} == {"done"}
    table = runs_table(runs)
    assert sorted(table["optimizer.lr"]) == [0.001, 0.01]
    assert table["Mask AP"].between(0, 1).all()
    assert read_curves(runs[0]) is not None
    saved = yaml.safe_load((runs[0]["dir"] / "config.yaml").read_text(encoding="utf-8"))
    assert "sweep" not in saved


def test_falha_fica_registrada(synthetic):
    cfg = ExperimentConfig.model_validate({
        "experiment": {"name": "falha"}, "data": {"dataset": "nao-existe"}, "model": {"family": "dummy"}})
    run_dir = enqueue(cfg)[0]
    run_worker()
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "Dataset não encontrado" in status["error"]
