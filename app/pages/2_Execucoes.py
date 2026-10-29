"""Fila, rodadas em andamento, logs e curvas por época."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402
import streamlit as st  # noqa: E402

from mapper42.jobqueue import pending_items, remove_pending, start_worker_background, stop_run, worker_pid  # noqa: E402
from mapper42.runs import list_runs, read_curves, run_info, tail_log  # noqa: E402

ui.page("Execuções", "▶️")

# ---------------------------------------------------------------- fila
c1, c2 = st.columns([3, 1])
pid = worker_pid()
c1.markdown(f"**Worker:** {'rodando (pid ' + str(pid) + ')' if pid else 'parado'}")
if not pid and c2.button("Iniciar worker", width="stretch"):
    start_worker_background()
    st.rerun()

pending = pending_items()
with st.expander(f"Fila: {len(pending)} pendente(s)", expanded=bool(pending)):
    for item in pending:
        name = Path(item["run_dir"]).name
        a, b = st.columns([5, 1])
        a.write(name)
        if b.button("Cancelar", key=f"cancel-{name}"):
            remove_pending(item["run_dir"])
            st.rerun()

# ---------------------------------------------------------------- rodadas
runs = list_runs()
if not runs:
    st.info("Nenhuma rodada ainda. Crie uma em **Novo experimento**.")
    st.stop()

labels = {r["id"]: f"{ui.STATE_ICON.get(r['state'], '·')} {r['id']}" for r in runs}
selected = st.selectbox("Rodada", list(labels), format_func=labels.get)
run_dir = next(r["dir"] for r in runs if r["id"] == selected)


@st.fragment(run_every=3)
def details():
    r = run_info(run_dir)
    state = r["state"]
    st.markdown(f"### {ui.STATE_ICON.get(state, '')} {state}")
    cfg = r["config"]
    st.caption(f"{cfg.get('model', {}).get('family')} · {cfg.get('model', {}).get('variant')} · "
               f"{cfg.get('optimizer', {}).get('name')} lr={cfg.get('optimizer', {}).get('lr')} · "
               f"dataset {cfg.get('data', {}).get('dataset')}")

    prog = r["progress"]
    if prog.get("epochs"):
        st.progress(min(prog["epoch"] / prog["epochs"], 1.0), text=f"época {prog['epoch']} de {prog['epochs']}")

    if state == "running" and st.button("⏹️ Parar esta rodada", type="secondary"):
        stop_run(run_dir)
        st.rerun()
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


details()
