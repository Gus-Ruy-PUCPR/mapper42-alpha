"""Fila, rodadas em andamento, logs e curvas por época."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402
import streamlit as st  # noqa: E402

from mapper42.jobqueue import pending_items, remove_pending, start_worker_background, stop_run, worker_pid  # noqa: E402
from mapper42.runs import list_runs, read_curves, run_info, tail_log  # noqa: E402

ui.page("Execuções", "▶️")

REFRESH_S = 3  # a fila, a lista de rodadas e os detalhes se atualizam sozinhos neste intervalo


# ---------------------------------------------------------------- fila
# Tudo fica dentro de fragmentos com run_every: sem isso, só os detalhes se atualizavam e a fila e a lista de
# rodadas ficavam paradas até recarregar a página.
@st.fragment(run_every=REFRESH_S)
def queue_panel():
    c1, c2 = st.columns([3, 1])
    pid = worker_pid()
    c1.markdown(f"**Worker:** {'rodando (pid ' + str(pid) + ')' if pid else 'parado'}")
    if not pid and c2.button("Iniciar worker", width="stretch",
                             help="Inicia o processo que executa a fila, uma rodada por vez, em segundo plano."):
        start_worker_background()
        st.rerun(scope="fragment")

    pending = pending_items()
    with st.expander(f"Fila: {len(pending)} pendente(s)", expanded=bool(pending)):
        if not pending:
            st.caption("Nenhuma rodada esperando.")
        for item in pending:
            name = Path(item["run_dir"]).name
            a, b = st.columns([5, 1])
            a.write(name)
            if b.button("Cancelar", key=f"cancel-{name}", help="Tira esta rodada da fila antes de ela começar."):
                remove_pending(item["run_dir"])
                st.rerun(scope="fragment")


queue_panel()


# ---------------------------------------------------------------- rodadas
@st.fragment(run_every=REFRESH_S)
def runs_panel():
    runs = list_runs()
    if not runs:
        st.info("Nenhuma rodada ainda. Crie uma em **Novo experimento**.")
        return
    labels = {r["id"]: f"{ui.STATE_ICON.get(r['state'], '·')} {r['id']}" for r in runs}
    ids = list(labels)
    # A lista muda (rodada nova, ícone de estado novo) e o Streamlit recria o selectbox: guardamos a escolha
    # à parte para ela não voltar sozinha para a primeira rodada.
    chosen = st.session_state.get("_run_selected")
    selected = st.selectbox("Rodada", ids, index=ids.index(chosen) if chosen in ids else 0, format_func=labels.get,
                            help="Rodadas da mais recente para a mais antiga. O ícone mostra o estado: ⏳ na fila, "
                                 "▶️ treinando, ✅ concluída, ❌ falhou, ⏹️ parada.")
    st.session_state["_run_selected"] = selected
    details(next(r["dir"] for r in runs if r["id"] == selected))


def details(run_dir):
    r = run_info(run_dir)
    state = r["state"]
    st.markdown(f"### {ui.STATE_ICON.get(state, '')} {state}")
    cfg = r["config"]
    st.caption(f"{cfg.get('model', {}).get('family')} · {cfg.get('model', {}).get('variant')} · "
               f"{cfg.get('optimizer', {}).get('name')} lr={cfg.get('optimizer', {}).get('lr')} · "
               f"dataset {cfg.get('data', {}).get('dataset')}")

    prog = r["progress"]
    if prog.get("epochs"):
        stage_txt = f" · etapa {prog['stage']}" if prog.get("stage") else ""
        st.progress(min(prog["epoch"] / prog["epochs"], 1.0),
                    text=f"época {prog['epoch']} de {prog['epochs']}{stage_txt}")

    if state == "running" and st.button("⏹️ Parar esta rodada", type="secondary",
                                         help="Interrompe o treino agora. O que já foi treinado não é avaliado."):
        stop_run(run_dir)
        st.rerun(scope="fragment")
    if state in ("failed", "interrompido", "stopped") and r["status"].get("error"):
        st.error(r["status"]["error"])
        if r["status"].get("traceback"):
            with st.expander("Traceback"):
                st.code(r["status"]["traceback"])

    m = r["metrics"]
    if m.get("pytorch"):
        p = m["pytorch"]
        cols = st.columns(5)
        cols[0].metric("Mask AP", f"{p['mask_AP']:.4f}")
        cols[1].metric("AP75", f"{p['mask_AP75']:.4f}")
        cols[2].metric("AP50", f"{p['mask_AP50']:.4f}")
        cols[3].metric("AR", f"{p['mask_AR_maxdet']:.4f}")
        cols[4].metric("Treino", f"{m.get('train_minutes', 0):.1f} min")
        onnx = m.get("onnx", {})
        if "mask_AP" in onnx:
            st.caption(f"ONNX: Mask AP {onnx['mask_AP']:.4f} (Δ {onnx['ap_diff_vs_pytorch']:+.4f}) · "
                       f"{onnx.get('size_mb')} MB · {onnx.get('ms_per_image_cpu', {}).get('inference', '?')} ms/img na CPU")
        elif onnx.get("skipped"):
            st.caption(f"ONNX: {onnx['skipped']}")

    stages = m.get("model", {}).get("stages") or []
    if len(stages) > 1 or any(s_.get("frozen_layers") for s_ in stages):
        st.markdown("**Etapas**", help="Como a estratégia foi executada: épocas, LR e camadas congeladas em cada "
                                       "etapa. Cada etapa começou do melhor checkpoint da anterior.")
        st.dataframe([{"etapa": s_["name"], "épocas": s_.get("epochs_run", s_["epochs"]), "lr": s_["lr"],
                       "congelado": s_["freeze"],
                       "camadas congeladas": f"{s_.get('frozen_layers', 0)} de {s_.get('total_layers', '?')}"}
                      for s_ in stages], hide_index=True)

    curves = read_curves(r)
    if curves is not None and len(curves):
        numeric = [c for c in curves.columns if c != "epoch" and curves[c].dtype.kind in "fi"]
        losses = [c for c in numeric if "loss" in c]
        others = [c for c in numeric if c not in losses]
        t1, t2 = st.tabs(["Perdas", "Métricas e LR"])
        with t1:
            if losses:
                st.line_chart(curves.set_index("epoch")[losses])
        with t2:
            if others:
                st.line_chart(curves.set_index("epoch")[others])
        st.caption("Curvas por época = métricas internas da biblioteca, para acompanhar o treino. "
                   "A comparação entre modelos usa o avaliador COCO único (cards acima).")

    log = tail_log(r, 60)
    if log:
        with st.expander("Log (últimas linhas)", expanded=state == "running"):
            st.code(log, language="text")


runs_panel()
