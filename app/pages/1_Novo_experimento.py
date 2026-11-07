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
from mapper42.strategy import resolve_stages, runs_with_weights  # noqa: E402

ui.page("Novo experimento", "🧪")
s = load_settings()

if "form_version" not in st.session_state:
    st.session_state.form_version = 0
    st.session_state.cfg = ExperimentConfig().model_dump(mode="json")

# ---------------------------------------------------------------- modelo de partida
templates = sorted(p.name for p in s.configs_dir.glob("*.yaml"))
c1, c2 = st.columns([3, 1])
choice = c1.selectbox("Partir de um YAML em configs/", ["(padrões do schema)"] + templates,
                      help="Carrega uma configuração pronta (os experimentos E0, E1... e os testes smoke) para "
                           "editar. **(padrões do schema)** volta todos os campos ao valor padrão.")
if c2.button("Carregar", width="stretch",
              help="Preenche o formulário com o YAML escolhido. Alterações não salvas no formulário são perdidas."):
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
options = {"model.init_from": [""] + runs_with_weights()}  # variantes vêm da família (ui.field_widget)
if datasets:
    options["data.dataset"] = datasets
else:
    st.warning("Nenhum dataset encontrado. Crie um na página Dataset.")

edited = ui.config_form(st.session_state.cfg, st.session_state.form_version, options)

# ---------------------------------------------------------------- varredura
st.subheader("Varredura (opcional)")
st.caption("Gera uma rodada por valor. O guia recomenda mudar uma coisa por vez; sementes extras servem para medir "
           "a variação.")
base_cfg, _ = ui.validate({**edited, "sweep": {}})
keys = sorted(k for k in flatten(base_cfg) if k != "train.stages") if base_cfg else []
prev = st.session_state.cfg.get("sweep", {}) or {}
prev_param = next((k for k in prev if k != "experiment.seed"), None)
v = st.session_state.form_version
sc1, sc2, sc3 = st.columns([2, 3, 2])
param = sc1.selectbox("Parâmetro", ["(nenhum)"] + keys,
                      index=(keys.index(prev_param) + 1) if prev_param in keys else 0, key=f"sw{v}.param",
                      help="O parâmetro que vai variar entre as rodadas. Todo o resto fica igual ao formulário "
                           "acima, então a diferença no Mask AP vem só dele.")
sweep = {}
if param != "(nenhum)":
    param_help = ui.field_help(param, ui.field_info(param))
    choices = ui.choices_for(param)
    if choices is not None:
        default = [x for x in prev.get(param, []) if x in choices]
        picked = sc2.multiselect("Valores", choices, default=default, key=f"sw{v}.values.{param}",
                                 format_func=lambda x, _p=param: ui._label_for(_p, x),
                                 help="Escolha os valores a comparar (uma rodada para cada).\n\n" + param_help)
        if picked:
            sweep[param] = picked
    else:
        values_txt = sc2.text_input("Valores, separados por vírgula", key=f"sw{v}.values.{param}",
                                    value=", ".join(map(str, prev.get(param, []))),
                                    placeholder="ex.: 0.0005, 0.001, 0.002",
                                    help="Uma rodada para cada valor. Use ponto como separador decimal.\n\n"
                                         + param_help)
        if values_txt.strip():
            sweep[param] = ui.parse_values(values_txt)
seeds_txt = sc3.text_input("Sementes extras (opcional)", key=f"sw{v}.seeds",
                           value=", ".join(map(str, prev.get("experiment.seed", []))), placeholder="ex.: 1, 2, 3",
                           help="Repete cada rodada com estas sementes. Mostra quanto o resultado varia só por "
                                "acaso; com 3 sementes, a página Comparar calcula média e desvio.")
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
with st.expander("Etapas de treino de cada rodada", expanded=cfg.train.strategy in ("two_stage", "custom")):
    for label, run_cfg in runs[:6]:
        st.markdown(f"**{label or run_cfg.experiment.name}** · estratégia `{run_cfg.train.strategy}`")
        st.dataframe([{"etapa": st_.name, "épocas": st_.epochs, "congelado": st_.freeze,
                       "lr": st_.lr, "warmup": st_.warmup_epochs, "pré-treino": st_.pretrained}
                      for st_ in resolve_stages(run_cfg)], hide_index=True)
    if len(runs) > 6:
        st.caption(f"... e mais {len(runs) - 6} rodada(s).")
with st.expander("Ver YAML"):
    st.code(dump_config(cfg), language="yaml")

a1, a2, a3 = st.columns([2, 1, 1])
fname = a1.text_input("Nome do arquivo em configs/", value=f"{cfg.experiment.name}.yaml",
                      help="Salva esta configuração (com a varredura) para repetir ou compartilhar depois. "
                           "Um arquivo com o mesmo nome é substituído.")
if a2.button("💾 Salvar YAML", width="stretch",
              help="Grava a configuração em configs/ com o nome ao lado."):
    target = s.configs_dir / (fname if fname.endswith(".yaml") else fname + ".yaml")
    dump_config(cfg, target)
    st.success(f"Salvo em {target}")
start = a3.checkbox("Iniciar worker", value=True,
                    help="O worker é o processo que executa a fila, uma rodada por vez. Ligado: começa assim que "
                         "você enviar. Desligado: as rodadas esperam até você iniciar na página Execuções.")
if st.button(f"🚀 Enviar {len(runs)} rodada(s) para a fila", type="primary",
             help="Coloca as rodadas na fila. Elas rodam uma por vez; acompanhe em Execuções."):
    created = enqueue(cfg)
    msg = f"{len(created)} rodada(s) na fila."
    if start:
        pid = start_worker_background()
        msg += f" Worker rodando (pid {pid})."
    elif not worker_pid():
        msg += " O worker está parado: inicie na página Execuções."
    st.success(msg + " Acompanhe em **Execuções**.")
