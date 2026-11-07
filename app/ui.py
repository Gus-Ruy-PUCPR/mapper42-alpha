"""Peças comuns da interface: caminhos, formulário gerado do schema, ambiente."""

from __future__ import annotations

import math
import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import annotated_types as at  # noqa: E402  (vem com o pydantic)
import streamlit as st  # noqa: E402
import yaml  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402

from mapper42.adapters import UNSUPPORTED  # noqa: E402
from mapper42.config import SECTION_ORDER, ExperimentConfig  # noqa: E402
from mapper42.config.schema import MOMENTUM_OPTIMIZERS, section_model  # noqa: E402
from mapper42.families import DEFAULT_FAMILY, FAMILIES  # noqa: E402
from mapper42.config.messages import friendly_errors  # noqa: E402
from mapper42.config.help import (FIXED_OPTIONS, OPTION_HELP, OPTION_LABELS, SECTION_HELP,  # noqa: E402
                                  help_for)

SECTION_LABELS = {
    "experiment": "Experimento", "data": "Dados", "model": "Modelo", "train": "Treino",
    "optimizer": "Otimizador", "scheduler": "Scheduler", "options": "Opções da família", "augment": "Augmentation",
    "eval": "Avaliação", "export": "ONNX",
}


def current_family() -> str:
    """Família escolhida no formulário (o model.family do widget, ou o padrão)."""
    family = st.session_state.get("_family", DEFAULT_FAMILY)
    return family if family in FAMILIES else DEFAULT_FAMILY

STATE_ICON = {"queued": "⏳", "running": "▶️", "done": "✅", "failed": "❌", "stopped": "⏹️",
              "cancelled": "🚫", "interrompido": "⚠️"}


def page(title: str, icon: str = "🛰️"):
    st.set_page_config(page_title=f"mapper42 · {title}", page_icon=icon, layout="wide")
    st.title(title)


# ---------------------------------------------------------------- formulário gerado do schema

def _limits(info) -> dict:
    out = {}
    for m in info.metadata:
        if isinstance(m, at.Ge):
            out["min"] = m.ge
        elif isinstance(m, at.Gt):
            out["min_open"] = m.gt
        elif isinstance(m, at.Le):
            out["max"] = m.le
        elif isinstance(m, at.Lt):
            out["max_open"] = m.lt
        elif isinstance(m, at.MultipleOf):
            out["step"] = m.multiple_of
    return out


def _lower(lim: dict, cast):
    """Mínimo do number_input. Para 'maior que X' usamos X: bloqueia negativos, e o próprio X cai na validação
    com a mensagem clara ("precisa ser maior que 0")."""
    if "min" in lim:
        return cast(lim["min"])
    if "min_open" in lim:
        return cast(lim["min_open"])
    return None


def _unwrap_optional(tp):
    if typing.get_origin(tp) is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return tp, False


def _float_step(value: float) -> float:
    """Passo do botão +/-: uma casa abaixo da ordem de grandeza do valor (0,001 -> 0,0001)."""
    if value == 0:
        return 0.01
    return 10 ** math.floor(math.log10(abs(value))) / 10


# Campos que só fazem sentido em certas combinações: devolvem o motivo para ficarem desativados.
def _conditions(cur) -> dict:
    strategy = cur("train", "strategy")
    by_strategy = f"definido pela estratégia {strategy}"
    return {
        "model.freeze": None if strategy == "finetune" else by_strategy,
        "model.freeze_layers": (None if strategy == "finetune" and cur("model", "freeze") == "layers"
                                else "só vale com strategy = finetune e freeze = layers"),
        "model.pretrained": None if strategy in ("finetune", "custom") else by_strategy,
        "model.init_from": "scratch começa de pesos aleatórios" if strategy == "scratch" else None,
        "train.head_epochs": None if strategy == "two_stage" else "só vale com strategy = two_stage",
        "train.unfreeze_lr_ratio": None if strategy == "two_stage" else "só vale com strategy = two_stage",
        "train.epochs": "em custom, a duração vem da tabela de etapas" if strategy == "custom" else None,
        "optimizer.momentum": (None if cur("optimizer", "name") in MOMENTUM_OPTIMIZERS
                               else "só vale com SGD ou RMSprop (os outros usam betas)"),
        "scheduler.final_lr_ratio": None if cur("scheduler", "type") == "cosine" else "só vale com type = cosine",
        "scheduler.step_epoch": None if cur("scheduler", "type") == "step" else "só vale com type = step",
    }


def _label_for(path: str, value) -> str:
    if value is None:
        return "padrão (da biblioteca)"
    if path == "model.init_from" and value == "":
        return "(nenhum — pesos pré-treinados da variante)"
    return OPTION_LABELS.get(path, {}).get(value, str(value))


def field_help(path: str, info) -> str:
    return help_for(path, info.description or "", family=current_family())


def field_widget(section: str, name: str, info, value, *, key: str, options: dict | None = None,
                 disabled_reason: str | None = None):
    """Desenha um widget para um campo do schema e devolve o valor escolhido."""
    path = f"{section}.{name}"
    family = current_family()
    reason = UNSUPPORTED.get(family, {}).get(path) or disabled_reason
    help_text = field_help(path, info) + (f"\n\n⚠️ Desativado: {reason}." if reason else "")
    tp, optional = _unwrap_optional(info.annotation)
    lim = _limits(info)
    disabled = reason is not None
    label = name

    choices = (options or {}).get(path) or FIXED_OPTIONS.get(path)
    if typing.get_origin(tp) is typing.Literal:
        choices = list(typing.get_args(tp))
    if path == "model.family":
        choices = list(FAMILIES)
    if path == "model.variant" and FAMILIES[family].variants:
        choices = list(FAMILIES[family].variants)
        if value not in choices:  # trocou de família: começa da variante padrão da nova
            value = FAMILIES[family].first_variant
    if path == "model.freeze":
        # Só as partes que a família sabe congelar (as outras dariam erro de validação).
        choices = freeze_options(family)
        if value not in choices:
            value = choices[0]
    if choices is not None:
        opts = list(dict.fromkeys(list(choices) + ([value] if value not in choices else [])))
        return st.selectbox(label, opts, index=opts.index(value), key=key, help=help_text, disabled=disabled,
                            format_func=lambda v, _p=path: _label_for(_p, v))
    if tp is bool:
        return st.checkbox(label, value=bool(value), key=key, help=help_text, disabled=disabled)
    if optional and tp in (int, float):
        text = st.text_input(label, value="" if value is None else str(value), key=key,
                             help=help_text + "\n\nDeixe vazio para usar o padrão.", disabled=disabled,
                             placeholder="padrão")
        text = text.strip().replace(",", ".")
        if not text:
            return None
        try:
            return int(float(text)) if tp is int else float(text)
        except ValueError:
            st.caption(f":red[valor inválido: {text}]")
            return value
    if tp is int:
        return int(st.number_input(label, value=int(value), step=int(lim.get("step", 1)),
                                   min_value=_lower(lim, int),
                                   max_value=int(lim["max"]) if "max" in lim else None,
                                   key=key, help=help_text, disabled=disabled))
    if tp is float:
        return float(st.number_input(label, value=float(value), step=_float_step(float(value)), format="%g",
                                     min_value=_lower(lim, float),
                                     max_value=float(lim["max"]) if "max" in lim else None,
                                     key=key, help=help_text, disabled=disabled))
    if typing.get_origin(tp) is list:
        text = st.text_input(label, value=", ".join(map(str, value)), key=key,
                             help=help_text + "\n\nSepare por vírgula.", disabled=disabled)
        return [t.strip() for t in text.split(",") if t.strip()]
    if name == "notes":
        return st.text_area(label, value=str(value), key=key, help=help_text, disabled=disabled, height=80)
    return st.text_input(label, value=str(value), key=key, help=help_text, disabled=disabled)


def freeze_options(family: str) -> list[str]:
    """Valores de freeze aceitos pela família, na ordem do schema."""
    from mapper42.config.schema import FreezeSpec
    allowed = FAMILIES[family].freeze if family in FAMILIES else None
    return [o for o in typing.get_args(FreezeSpec) if allowed is None or o in allowed]


STAGE_COLUMNS = ["name", "epochs", "freeze", "freeze_layers", "lr", "warmup_epochs"]


def stages_editor(stages: list[dict], key: str) -> list[dict]:
    """Tabela editável das etapas da estratégia custom (linhas podem ser adicionadas e removidas)."""
    import pandas as pd

    from mapper42.config.schema import StageSection

    freeze_opts = freeze_options(current_family())
    rows = stages or [StageSection(name="cabeca", epochs=5, freeze="backbone").model_dump(),
                      StageSection(name="completo", epochs=20, freeze="none", warmup_epochs=0).model_dump()]
    df = pd.DataFrame(rows, columns=STAGE_COLUMNS)
    cc = st.column_config
    edited = st.data_editor(
        df, key=key, num_rows="dynamic", hide_index=True,
        column_config={
            "name": cc.TextColumn("name", help=help_for("stage.name"), required=True),
            "epochs": cc.NumberColumn("epochs", help=help_for("stage.epochs"), min_value=1, max_value=1000,
                                      required=True),
            "freeze": cc.SelectboxColumn("freeze", help=help_for("stage.freeze"), required=True,
                                         options=freeze_opts),
            "freeze_layers": cc.NumberColumn("freeze_layers", help=help_for("stage.freeze_layers"), min_value=0),
            "lr": cc.NumberColumn("lr", help=help_for("stage.lr"), min_value=0.0, format="%g"),
            "warmup_epochs": cc.NumberColumn("warmup_epochs", help=help_for("stage.warmup_epochs"), min_value=0.0),
        })
    out = []
    for row in edited.to_dict("records"):
        clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
        if not clean.get("name"):
            continue
        clean["epochs"] = int(clean["epochs"] or 1)
        clean["freeze_layers"] = int(clean.get("freeze_layers") or 0)
        out.append(clean)
    return out


def config_form(cfg_dict: dict, version: int, options: dict | None = None) -> dict:
    """Formulário completo, uma aba por seção. Devolve o dict editado (sem validar)."""
    out = {}

    def cur(section: str, name: str):
        """Valor atual de um campo: o que está no widget (se já existe) ou o da config carregada."""
        key = f"f{version}.{section}.{name}"
        if key in st.session_state:
            return st.session_state[key]
        return cfg_dict.get(section, {}).get(name, section_model(section, current_family())
                                             .model_fields[name].get_default(call_default_factory=True))

    st.session_state["_family"] = cur("model", "family")
    conditions = _conditions(cur)
    tabs = st.tabs([SECTION_LABELS[s] for s in SECTION_ORDER])
    for tab, section in zip(tabs, SECTION_ORDER):
        model_cls: type[BaseModel] = section_model(section, current_family())
        current = cfg_dict.get(section, {})
        with tab:
            st.caption(SECTION_HELP.get(section, model_cls.__doc__ or "") +
                       "  Passe o mouse no **?** de cada campo para ver o que ele faz.")
            cols = st.columns(3)
            values = {}
            fields = [(n, i) for n, i in model_cls.model_fields.items() if n != "stages"]
            if not fields:
                st.caption(f"A família **{current_family()}** não tem opções próprias.")
            for i, (name, info) in enumerate(fields):
                with cols[i % 3]:
                    values[name] = field_widget(
                        section, name, info, current.get(name, info.get_default(call_default_factory=True)),
                        key=f"f{version}.{section}.{name}", options=options,
                        disabled_reason=conditions.get(f"{section}.{name}"))
            if section == "train":
                strategy = values["strategy"]
                st.info(f"**{_label_for('train.strategy', strategy)}** — {OPTION_HELP['train.strategy'][strategy]}")
                if strategy == "custom":
                    st.markdown("**Etapas** (executadas em ordem; cada uma começa do melhor checkpoint da anterior)",
                                help=help_for("train.stages"))
                    values["stages"] = stages_editor(current.get("stages", []), key=f"f{version}.train.stages")
                else:
                    values["stages"] = []
            out[section] = values
            if section == "model":
                st.session_state["_family"] = values["family"]
    if out["train"]["strategy"] == "scratch":
        out["model"]["init_from"] = ""  # campo desativado: scratch sempre começa de pesos aleatórios
    return out


def field_info(path: str):
    """FieldInfo do schema a partir de 'secao.parametro' (usado na varredura)."""
    section, name = path.split(".", 1)
    return section_model(section, current_family()).model_fields[name]


def choices_for(path: str) -> list | None:
    """Valores possíveis de um campo, quando são fixos (listas de seleção). None = valor livre."""
    tp, _ = _unwrap_optional(field_info(path).annotation)
    if path == "model.variant" and FAMILIES[current_family()].variants:
        return list(FAMILIES[current_family()].variants)
    if path == "model.freeze":
        return freeze_options(current_family())
    if typing.get_origin(tp) is typing.Literal:
        return list(typing.get_args(tp))
    if tp is bool:
        return [True, False]
    return FIXED_OPTIONS.get(path)


def validate(cfg_dict: dict) -> tuple[ExperimentConfig | None, list[str]]:
    try:
        return ExperimentConfig.model_validate(cfg_dict), []
    except ValidationError as e:
        return None, friendly_errors(e)


def parse_values(text: str) -> list:
    """'0.001, 0.01, AdamW' -> [0.001, 0.01, 'AdamW'] (tipos via YAML)."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if part:
            out.append(yaml.safe_load(part))
    return out


# ---------------------------------------------------------------- ambiente

@st.cache_data(ttl=300)
def environment() -> dict:
    env = {"python": sys.version.split()[0]}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_build"] = torch.version.cuda
        env["cuda_ok"] = torch.cuda.is_available()
        if env["cuda_ok"]:
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = p.name
            env["vram_gb"] = round(p.total_memory / 1024 ** 3, 1)
            env["capability"] = f"{p.major}.{p.minor}"
            env["bf16"] = torch.cuda.is_bf16_supported()
    except Exception as e:  # noqa: BLE001
        env["torch_error"] = str(e)
    from importlib.metadata import PackageNotFoundError, version
    for mod in ("rfdetr", "pycocotools", "onnx", "onnxruntime"):
        try:
            env[mod] = version(mod)  # sem importar: o rfdetr é pesado de carregar
        except PackageNotFoundError:
            env[mod] = None
    return env
