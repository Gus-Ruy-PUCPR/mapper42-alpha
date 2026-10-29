"""Confere a tradução schema -> argumentos do Ultralytics (não precisa de GPU)."""

from pathlib import Path

import pytest

from mapper42.adapters.ultralytics_adapter import UltralyticsAdapter
from mapper42.config import ExperimentConfig


def args_for(**sections):
    return UltralyticsAdapter().build_train_args(ExperimentConfig.model_validate(sections), Path("d.yaml"), Path("r"))


def test_mapeamento_basico():
    a = args_for(optimizer={"name": "SGD", "lr": 0.01}, scheduler={"type": "cosine", "final_lr_ratio": 0.05})
    assert a["optimizer"] == "SGD" and a["lr0"] == 0.01
    assert a["cos_lr"] is True and a["lrf"] == 0.05
    assert "nbs" not in a  # sem grad_accum: padrão da biblioteca


def test_grad_accum_vira_nbs():
    assert args_for(train={"batch": 4, "grad_accum": 4})["nbs"] == 16


def test_argumentos_existem_no_ultralytics():
    cfg_mod = pytest.importorskip("ultralytics.cfg")
    defaults = cfg_mod.get_cfg()
    a = args_for(model={"freeze": 10}, train={"grad_accum": 2})
    missing = [k for k in a if not hasattr(defaults, k)]
    assert not missing, f"argumentos desconhecidos para o Ultralytics: {missing}"
