"""Teste de contrato: vale para TODA família registrada em mapper42/families.

Parte rápida (sempre roda): a declaração da família é coerente com o schema e com o adaptador.
Ciclo completo: treina 1 época no sintético, prevê no formato COCO, avalia e exporta ONNX.
  * dummy: sempre;
  * famílias reais: treinam de verdade na CPU (minutos), então só rodam com MAPPER42_SLOW=1
    (o scripts/run_tests.bat liga isso).
"""

import json
import os
import typing
from pathlib import Path

import pytest

from mapper42.adapters import ModelAdapter
from mapper42.config import SECTION_ORDER, ExperimentConfig
from mapper42.config.help import help_for
from mapper42.config.schema import FreezeSpec, section_model
from mapper42.families import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("MAPPER42_SLOW") == "1"


@pytest.fixture(params=list(FAMILIES))
def spec(request):
    return FAMILIES[request.param]


# ---------------------------------------------------------------- declaração

def test_nome_e_adaptador(spec):
    import importlib

    module, cls_name = spec.adapter.split(":")
    cls = getattr(importlib.import_module(module), cls_name)
    assert issubclass(cls, ModelAdapter)
    assert cls.family == spec.name


def test_config_padrao_da_familia_e_valida(spec):
    cfg = ExperimentConfig.model_validate({"model": {"family": spec.name}})
    if spec.variants:
        assert cfg.model.variant == spec.first_variant
        resolution, multiple = spec.variants[cfg.model.variant]
        cfg = ExperimentConfig.model_validate({"model": {"family": spec.name}, "data": {"imgsz": resolution}})
    assert set(cfg.options) == set(spec.options.model_fields)


def test_variantes_coerentes(spec):
    for name, (resolution, multiple) in (spec.variants or {}).items():
        assert multiple > 0 and resolution % multiple == 0, name


def test_freeze_declarado_existe(spec):
    assert "none" in spec.freeze
    assert spec.freeze <= set(typing.get_args(FreezeSpec))


def test_campos_ignorados_existem(spec):
    for path, reason in spec.unsupported.items():
        section, name = path.split(".")
        assert name in section_model(section, spec.name).model_fields, path
        assert reason


def test_toda_opcao_tem_ajuda_e_limites(spec):
    for name, info in spec.options.model_fields.items():
        assert help_for(f"options.{name}", family=spec.name), f"{spec.name}: options.{name} sem ajuda"
        assert info.default is not None or info.default_factory is not None


def test_campos_antigos_apontam_para_opcoes(spec):
    for (section, old), new in spec.legacy_options.items():
        assert section not in SECTION_ORDER, f"{section} ainda é seção do schema"
        assert new in spec.options.model_fields, (section, old, new)
        value = spec.options.model_fields[new].default
        cfg = ExperimentConfig.model_validate({"model": {"family": spec.name}, section: {old: value}})
        assert cfg.options[new] == value


def test_opcao_errada_vira_erro_com_local(spec):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as e:
        ExperimentConfig.model_validate({"model": {"family": spec.name}, "options": {"nao_existe": 1}})
    assert e.value.errors()[0]["loc"] == ("options", "nao_existe")


# ---------------------------------------------------------------- ciclo completo

def _cycle_config(spec) -> dict:
    model = {"family": spec.name}
    imgsz = 128
    if spec.variants:
        multiple = spec.variants[spec.first_variant][1]
        imgsz = max(multiple, 192 // multiple * multiple)
    return {
        "experiment": {"name": f"contrato-{spec.name}"},
        "data": {"dataset": "synthetic", "imgsz": imgsz, "workers": 0},
        "model": model,
        "train": {"epochs": 1, "batch": 2, "device": "cpu", "patience": 0, "amp": False},
        "export": {"enabled": True, "eval_onnx": True},
    }


def test_ciclo_completo(spec, tmp_settings, monkeypatch):
    if spec.requires_onnx and not SLOW:
        pytest.skip("treino real na CPU: rode com MAPPER42_SLOW=1 (scripts/run_tests.bat)")
    # Pesos pré-treinados: usa os já baixados do projeto, em vez de baixar de novo na pasta temporária.
    monkeypatch.setenv("MAPPER42_WEIGHTS_DIR", str(ROOT / "weights"))
    from mapper42.data.synthetic import build
    from mapper42.runner import new_run_dir, run

    build("synthetic", n_train=4, n_val=2, size=192, seed=0)
    cfg = ExperimentConfig.model_validate(_cycle_config(spec))
    run_dir = new_run_dir(cfg)
    run(cfg, run_dir)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    ap = metrics["pytorch"]["mask_AP"]
    assert 0 <= ap <= 1
    assert (run_dir / "curves.csv").exists()
    if spec.requires_onnx:
        onnx = metrics["onnx"]
        assert "skipped" not in onnx, onnx.get("skipped")
        assert Path(onnx["path"]).exists()
        assert 0 <= onnx["mask_AP"] <= 1
        # Mesmo modelo, dois caminhos de inferência: o AP precisa bater (pequena diferença numérica é aceita).
        assert abs(onnx["ap_diff_vs_pytorch"]) < 0.02, onnx["ap_diff_vs_pytorch"]
