"""Erros de validação chegam ao usuário em português, com a seção e o campo."""

import pytest
from pydantic import ValidationError

from mapper42.config import ExperimentConfig
from mapper42.config.messages import friendly_errors


def _errors(data: dict) -> list[str]:
    with pytest.raises(ValidationError) as e:
        ExperimentConfig.model_validate(data)
    return friendly_errors(e.value)


def test_limite_numerico_em_portugues():
    assert _errors({"optimizer": {"lr": 0}}) == ["Otimizador › lr: precisa ser maior que 0"]
    assert _errors({"scheduler": {"step_epoch": 0}}) == ["Scheduler › step_epoch: precisa ser no mínimo 1"]


def test_validador_da_config_inteira_sem_prefixo_do_pydantic():
    (msg,) = _errors({"model": {"freeze": "layers"}})
    assert msg.startswith("Configuração: a família rfdetr não suporta freeze = layers")
    assert "Value error" not in msg


def test_texto_vazio_e_parametro_desconhecido():
    assert _errors({"experiment": {"name": ""}}) == ["Experimento › name: não pode ficar vazio"]
    (msg,) = _errors({"optimizer": {"lrr": 0.1}})
    assert msg.startswith("Otimizador › lrr: parâmetro desconhecido")


def test_etapa_numerada_a_partir_de_1():
    (msg,) = _errors({"train": {"strategy": "custom", "stages": [{"name": "a", "epochs": 0}]}})
    assert msg == "Treino › etapa 1 › epochs: precisa ser no mínimo 1"
