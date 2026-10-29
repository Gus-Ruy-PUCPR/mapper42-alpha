"""Configurar um experimento pelo schema, salvar YAML e enviar para a fila."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from mapper42.config import ExperimentConfig, dump_config, expand, flatten  # noqa: E402
from mapper42.data.dataset import list_datasets  # noqa: E402
from mapper42.jobqueue import enqueue, start_worker_background, worker_pid  # noqa: E402
from mapper42.settings import load_settings  # noqa: E402

ui.page("Novo experimento", "🧪")
s = load_settings()

if "form_version" not in st.session_state:
    st.session_state.form_version = 0
    st.session_state.cfg = ExperimentConfig().model_dump(mode="json")

# ---------------------------------------------------------------- modelo de partida
templates = sorted(p.name for p in s.configs_dir.glob("*.yaml"))
c1, c2 = st.columns([3, 1])
choice = c1.selectbox("Partir de um YAML em configs/", ["(padrões do schema)"] + templates)
if c2.button("Carregar", width="stretch"):
    if choice == "(padrões do schema)":
        st.session_state.cfg = ExperimentConfig().model_dump(mode="json")
    else:
        raw = yaml.safe_load((s.configs_dir / choice).read_text(encoding="utf-8")) or {}
        cfg, errors = ui.validate(raw)
        if errors:
            st.error("O YAML tem erros:\n\n" + "\n".join(f"- {e}" for e in errors))
            st.stop()
        st.session_state.cfg = cfg.model_dump(mode="json")
    st.session_state.form_version += 1
    st.rerun()

# ---------------------------------------------------------------- formulário
datasets = [d.name for d in list_datasets()]
options = {"model.variant": ui.KNOWN_VARIANTS}
if datasets:
    options["data.dataset"] = datasets
else:
    st.warning("Nenhum dataset encontrado. Crie um na página Dataset.")

edited = ui.config_form(st.session_state.cfg, st.session_state.form_version, options)

# ---------------------------------------------------------------- varredura
st.subheader("Varredura (opcional)")
st.caption("Gera uma rodada por valor. O guia recomenda mudar uma coisa por vez; sementes extras servem para medir a variação.")
base_cfg, _ = ui.validate(edited)
keys = sorted(flatten(base_cfg)) if base_cfg else []
prev = st.session_state.cfg.get("sweep", {}) or {}
prev_param = next((k for k in prev if k != "experiment.seed"), None)
v = st.session_state.form_version
sc1, sc2, sc3 = st.columns([2, 3, 2])
param = sc1.selectbox("Parâmetro", ["(nenhum)"] + keys,
                      index=(keys.index(prev_param) + 1) if prev_param in keys else 0, key=f"sw{v}.param")
values_txt = sc2.text_input("Valores, separados por vírgula", key=f"sw{v}.values",
                            value=", ".join(map(str, prev.get(prev_param, []))) if prev_param else "",
                            placeholder="ex.: SGD, Adam, AdamW   ou   0.0005, 0.001, 0.002")
seeds_txt = sc3.text_input("Sementes extras (opcional)", key=f"sw{v}.seeds",
                           value=", ".join(map(str, prev.get("experiment.seed", []))), placeholder="ex.: 1, 2, 3")
sweep = {}
if param != "(nenhum)" and values_txt.strip():
    sweep[param] = ui.parse_values(values_txt)
if seeds_txt.strip():
    sweep["experiment.seed"] = ui.parse_values(seeds_txt)
edited["sweep"] = sweep

# ---------------------------------------------------------------- validação e ações
cfg, errors = ui.validate(edited)
if errors:
    st.error("Corrija antes de enviar:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()
try:
    runs = expand(cfg)
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

st.session_state.cfg = cfg.model_dump(mode="json")
st.info(f"Isto gera **{len(runs)} rodada(s)**: " + ", ".join(label or cfg.experiment.name for label, _ in runs))
with st.expander("Ver YAML"):
    st.code(dump_config(cfg), language="yaml")

a1, a2, a3 = st.columns([2, 1, 1])
fname = a1.text_input("Nome do arquivo em configs/", value=f"{cfg.experiment.name}.yaml")
if a2.button("💾 Salvar YAML", width="stretch"):
    target = s.configs_dir / (fname if fname.endswith(".yaml") else fname + ".yaml")
    dump_config(cfg, target)
    st.success(f"Salvo em {target}")
start = a3.checkbox("Iniciar worker", value=True, help="Começa a processar a fila logo após enviar.")
if st.button(f"🚀 Enviar {len(runs)} rodada(s) para a fila", type="primary"):
    created = enqueue(cfg)
    msg = f"{len(created)} rodada(s) na fila."
    if start:
        pid = start_worker_background()
        msg += f" Worker rodando (pid {pid})."
    elif not worker_pid():
        msg += " O worker está parado: inicie na página Execuções."
    st.success(msg + " Acompanhe em **Execuções**.")
