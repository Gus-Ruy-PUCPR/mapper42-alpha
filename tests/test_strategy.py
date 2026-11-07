"""Estratégias de treino, etapas, congelamento por parte e init_from."""

import json
import typing

import pandas as pd
import pytest
from pydantic import ValidationError

from mapper42.config import SECTION_ORDER, ExperimentConfig
from mapper42.config.help import OPTION_HELP, OPTION_LABELS, help_for
from mapper42.config.schema import section_model
from mapper42.families import FAMILIES
from mapper42.jobqueue import enqueue, run_worker
from mapper42.strategy import freeze_count, resolve_init_weights, resolve_stages


def cfg(**sections):
    return ExperimentConfig.model_validate(sections)


# ---------------------------------------------------------------- etapas

def test_finetune_uma_etapa_sem_congelar():
    [st] = resolve_stages(cfg(train={"epochs": 12}))
    assert (st.epochs, st.freeze, st.pretrained) == (12, "none", True)


def test_feature_extraction_congela_backbone():
    [st] = resolve_stages(cfg(train={"strategy": "feature_extraction"}))
    assert st.freeze == "backbone"


def test_scratch_sem_pretreino():
    [st] = resolve_stages(cfg(train={"strategy": "scratch"}))
    assert st.pretrained is False and st.freeze == "none"


def test_two_stage_cabeca_depois_tudo_com_lr_menor():
    s1, s2 = resolve_stages(cfg(train={"strategy": "two_stage", "epochs": 30, "head_epochs": 5,
                                       "unfreeze_lr_ratio": 0.1}, optimizer={"lr": 0.002}))
    assert (s1.epochs, s1.freeze, s1.lr) == (5, "backbone", 0.002)
    assert (s2.epochs, s2.freeze, s2.warmup_epochs) == (25, "none", 0.0)
    assert s2.lr == pytest.approx(0.0002)


def test_custom_usa_padroes_do_otimizador_quando_vazio():
    c = cfg(train={"strategy": "custom", "stages": [{"name": "a", "epochs": 3, "freeze": "backbone_neck"},
                                                    {"name": "b", "epochs": 4, "lr": 0.0001}]},
            optimizer={"lr": 0.01}, scheduler={"warmup_epochs": 2}, model={"family": "dummy"})
    a, b = resolve_stages(c)
    assert (a.lr, a.warmup_epochs, a.freeze) == (0.01, 2, "backbone_neck")
    assert b.lr == 0.0001


@pytest.mark.parametrize("bad", [
    {"train": {"strategy": "custom"}},
    {"train": {"strategy": "two_stage", "epochs": 5, "head_epochs": 5}},
    {"train": {"stages": [{"name": "x"}]}},
    {"train": {"strategy": "scratch"}, "model": {"init_from": "alguma-rodada"}},
    # RF-DETR: só congela o encoder inteiro
    {"model": {"family": "rfdetr", "freeze": "backbone_neck"}},
    {"train": {"strategy": "custom", "stages": [{"name": "x", "freeze": "layers", "freeze_layers": 3}]}},
])
def test_combinacoes_invalidas(bad):
    with pytest.raises(ValidationError):
        cfg(**bad)


def test_freeze_numerico_antigo_continua_valendo():
    c = cfg(model={"family": "dummy", "freeze": 10})
    assert (c.model.freeze, c.model.freeze_layers) == ("layers", 10)
    assert cfg(model={"freeze": 0}).model.freeze == "none"


def test_freeze_count_por_parte():
    # Arquitetura em lista de camadas (como a fictícia do dummy): 10 de backbone, 13 na cabeça
    assert freeze_count("none", 0, 10, 13) == 0
    assert freeze_count("backbone", 0, 10, 13) == 10
    assert freeze_count("backbone_neck", 0, 10, 13) == 22
    assert freeze_count("layers", 99, 10, 13) == 22  # nunca congela a camada de saída


# ---------------------------------------------------------------- textos de ajuda

def test_todo_parametro_tem_ajuda():
    faltando = []
    for family in FAMILIES:
        for section in SECTION_ORDER:
            for name in section_model(section, family).model_fields:
                if not help_for(f"{section}.{name}", family=family):
                    faltando.append(f"{family}: {section}.{name}")
    assert not faltando, f"Parâmetros sem texto de ajuda: {faltando}"


def test_toda_opcao_tem_rotulo_e_explicacao():
    fields = {"train.strategy": ExperimentConfig.model_fields["train"].annotation.model_fields["strategy"],
              "model.freeze": ExperimentConfig.model_fields["model"].annotation.model_fields["freeze"]}
    for path, info in fields.items():
        for value in typing.get_args(info.annotation):
            assert value in OPTION_HELP[path] and value in OPTION_LABELS[path], (path, value)


# ---------------------------------------------------------------- pipeline (dummy)

def test_two_stage_ponta_a_ponta(synthetic):
    c = cfg(experiment={"name": "dois"}, data={"dataset": "synthetic"}, model={"family": "dummy"},
            train={"strategy": "two_stage", "epochs": 6, "head_epochs": 2}, export={"enabled": False})
    run_dir = enqueue(c)[0]
    run_worker()
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done"
    curves = pd.read_csv(status["curves_csv"])
    assert list(curves["epoch"]) == list(range(1, 7))
    assert list(curves["stage"].unique()) == ["cabeca", "completo"]
    stages = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["model"]["stages"]
    assert [s["frozen_layers"] for s in stages] == [10, 0]
    progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    assert (progress["epoch"], progress["epochs"], progress["stage"]) == (6, 6, "completo")


def test_init_from_rodada_anterior(synthetic):
    base = cfg(experiment={"name": "base"}, data={"dataset": "synthetic"}, model={"family": "dummy"},
               train={"epochs": 2}, export={"enabled": False})
    first = enqueue(base)[0]
    run_worker()
    weights = resolve_init_weights(cfg(model={"init_from": first.name}))
    assert weights is not None and weights.exists()


def test_init_from_inexistente(tmp_settings):
    with pytest.raises(FileNotFoundError):
        resolve_init_weights(cfg(model={"init_from": "nao-existe"}))
