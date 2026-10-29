from pathlib import Path

import pytest
from pydantic import ValidationError

from mapper42.config import ExperimentConfig, SweepError, expand, load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_yamls_de_exemplo_validam(path):
    cfg = load_config(path)
    assert expand(cfg)


def test_parametro_digitado_errado_vira_erro():
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"optimizer": {"lrr": 0.01}})


def test_varredura_gera_uma_rodada_por_valor():
    cfg = ExperimentConfig.model_validate({"sweep": {"optimizer.name": ["SGD", "Adam", "AdamW"]}})
    runs = expand(cfg)
    assert [c.optimizer.name for _, c in runs] == ["SGD", "Adam", "AdamW"]
    assert all(not c.sweep for _, c in runs)


def test_varredura_com_parametro_inexistente():
    cfg = ExperimentConfig.model_validate({"sweep": {"optimizer.nome": [1]}})
    with pytest.raises(SweepError):
        expand(cfg)


def test_varredura_valida_os_valores():
    cfg = ExperimentConfig.model_validate({"sweep": {"optimizer.lr": [0.01, -1]}})
    with pytest.raises(ValidationError):
        expand(cfg)
