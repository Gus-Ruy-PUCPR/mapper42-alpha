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

SECTION_LABELS = {
    "experiment": "Experimento", "data": "Dados", "model": "Modelo", "train": "Treino",
    "optimizer": "Otimizador", "scheduler": "Scheduler", "loss": "Perda", "augment": "Augmentation",
    "eval": "Avaliação", "export": "ONNX",
}
KNOWN_VARIANTS = ["yolov8n-seg.pt", "yolov8s-seg.pt", "yolo11n-seg.pt", "yolo11s-seg.pt",
                  "yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]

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


def field_widget(section: str, name: str, info, value, *, key: str, options: dict | None = None):
    """Desenha um widget para um campo do schema e devolve o valor escolhido."""
    path = f"{section}.{name}"
    family = st.session_state.get("_family", "ultralytics")
    reason = UNSUPPORTED.get(family, {}).get(path)
    label = name
    help_text = (info.description or "") + (f"\n\n⚠️ Ignorado: {reason}." if reason else "")
    tp, optional = _unwrap_optional(info.annotation)
    lim = _limits(info)
    disabled = reason is not None

    if options and path in options:
        opts = list(dict.fromkeys(options[path] + ([value] if value not in options[path] else [])))
        return st.selectbox(label, opts, index=opts.index(value), key=key, help=help_text, disabled=disabled)
    if typing.get_origin(tp) is typing.Literal:
        opts = list(typing.get_args(tp))
        return st.selectbox(label, opts, index=opts.index(value), key=key, help=help_text, disabled=disabled)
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
            return tp(float(text)) if tp is int else float(text)
        except ValueError:
            st.caption(f":red[valor inválido: {text}]")
            return value
    if tp is int:
        return int(st.number_input(label, value=int(value), step=int(lim.get("step", 1)),
                                   min_value=int(lim["min"]) if "min" in lim else None,
                                   max_value=int(lim["max"]) if "max" in lim else None,
                                   key=key, help=help_text, disabled=disabled))
    if tp is float:
        return float(st.number_input(label, value=float(value), step=_float_step(float(value)), format="%g",
                                     min_value=float(lim["min"]) if "min" in lim else None,
                                     max_value=float(lim["max"]) if "max" in lim else None,
                                     key=key, help=help_text, disabled=disabled))
    if typing.get_origin(tp) is list:
        text = st.text_input(label, value=", ".join(map(str, value)), key=key,
                             help=help_text + "\n\nSepare por vírgula.", disabled=disabled)
        return [t.strip() for t in text.split(",") if t.strip()]
    if name == "notes":
        return st.text_area(label, value=str(value), key=key, help=help_text, disabled=disabled, height=80)
    return st.text_input(label, value=str(value), key=key, help=help_text, disabled=disabled)


def config_form(cfg_dict: dict, version: int, options: dict | None = None) -> dict:
    """Formulário completo, uma aba por seção. Devolve o dict editado (sem validar)."""
    out = {}
    st.session_state["_family"] = cfg_dict.get("model", {}).get("family", "ultralytics")
    tabs = st.tabs([SECTION_LABELS[s] for s in SECTION_ORDER])
    for tab, section in zip(tabs, SECTION_ORDER):
        model_cls: type[BaseModel] = ExperimentConfig.model_fields[section].annotation
        current = cfg_dict.get(section, {})
        with tab:
            st.caption(model_cls.__doc__ or "")
            cols = st.columns(3)
            values = {}
            for i, (name, info) in enumerate(model_cls.model_fields.items()):
                with cols[i % 3]:
                    values[name] = field_widget(section, name, info, current.get(name, info.get_default(call_default_factory=True)),
                                                key=f"f{version}.{section}.{name}", options=options)
            out[section] = values
            if section == "model":
                st.session_state["_family"] = values["family"]
    return out


def validate(cfg_dict: dict) -> tuple[ExperimentConfig | None, list[str]]:
    try:
        return ExperimentConfig.model_validate(cfg_dict), []
    except ValidationError as e:
        return None, [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]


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
    for mod in ("ultralytics", "pycocotools", "onnx", "onnxruntime"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "ok")
        except Exception:  # noqa: BLE001
            env[mod] = None
    return env
