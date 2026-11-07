"""Datasets: estatísticas, visualização das anotações e criação."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from mapper42.data.dataset import dataset_stats, draw_annotations, list_datasets, load_coco  # noqa: E402
from mapper42.data.synthetic import build as build_synthetic  # noqa: E402

ui.page("Dataset", "🗺️")

with st.expander("Criar dataset", expanded=not list_datasets()):
    t1, t2 = st.tabs(["Sintético (teste rápido)", "CrowdAI (subconjunto)"])
    with t1:
        st.caption("Retângulos girados sobre fundo com textura. Só para testar o pipeline.")
        c = st.columns(4)
        name = c[0].text_input("Nome", "synthetic", help="Nome da pasta do dataset. É o nome que aparece em data.dataset.")
        n_train = c[1].number_input("Imagens de treino", 10, 5000, 200,
                                     help="Quantas imagens o modelo usa para aprender.")
        n_val = c[2].number_input("Imagens de validação", 5, 2000, 50,
                                   help="Imagens separadas, nunca usadas no treino, que medem o Mask AP.")
        seed = c[3].number_input("Semente", 0, 10_000, 42, help="Mesma semente = mesmas imagens geradas.")
        if st.button("Criar sintético", help="Gera retângulos que imitam prédios. Serve só para testar o app, "
                                                   "não para medir modelos."):
            try:
                ds = build_synthetic(name, int(n_train), int(n_val), 320, int(seed))
                st.success(f"Criado em {ds.root}")
                st.rerun()
            except FileExistsError as e:
                st.error(str(e))
    with t2:
        st.markdown(
            "Baixe o *Mapping Challenge* no site do AIcrowd (exige conta) e rode no terminal, "
            "com o ambiente ativado. Isso pode levar alguns minutos:")
        st.code('python -m mapper42.data.prepare_crowdai --images "C:/caminho/train/images" '
                '--annotations "C:/caminho/train/annotation-small.json" '
                '--name crowdai_8k --n-train 8000 --n-val 1500 --scale 0.6', language="powershell")
        st.caption("--scale 0.6 reduz a imagem para simular 0,5 m a partir de 0,3 m. "
                   "Duplicatas são removidas antes da divisão. Dado externo: nunca entra no modelo da competição.")

datasets = list_datasets()
if not datasets:
    st.stop()
chosen_name = st.selectbox("Dataset", [d.name for d in datasets], key="dataset_inspect",
                           help="Dataset a inspecionar.")
ds = next(d for d in datasets if d.name == chosen_name)

info_file = ds.root / "dataset_info.json"
if info_file.exists():
    info = json.loads(info_file.read_text(encoding="utf-8"))
    if info.get("warning"):
        st.info(info["warning"])
    if info.get("dedup"):
        st.caption(f"Deduplicação: {info['dedup']}")


@st.cache_data(show_spinner="Calculando estatísticas...")
def stats(path: str, mtime: float):
    return dataset_stats(ds)


st_ = stats(str(ds.root), ds.coco("train").stat().st_mtime)
cols = st.columns(2)
for col, split in zip(cols, ("train", "val")):
    s = st_[split]
    with col:
        st.markdown(f"**{split}**")
        a, b, c = st.columns(3)
        a.metric("Imagens", s["images"])
        b.metric("Prédios", s["instances"])
        c.metric("Prédios/imagem", f"{s['per_image_mean']:.1f}", help=f"máximo {s['per_image_max']}")
        st.caption(f"Área mediana {s['area_px_median']:.0f} px · pequenos (<32²) {s['small_lt_32x32']} · "
                   f"médios {s['medium']} · grandes (≥96²) {s['large_ge_96x96']} · imagens vazias {s['empty_images']}")

h1, h2 = st.columns(2)
with h1:
    st.markdown("**Prédios por imagem (treino)**")
    st.bar_chart(pd.Series(st_["train"]["per_image"]).value_counts().sort_index())
with h2:
    st.markdown("**Área dos prédios em px (treino)**")
    areas = np.asarray(st_["train"]["areas"])
    if areas.size:
        counts, edges = np.histogram(np.sqrt(areas), bins=20)
        st.bar_chart(pd.Series(counts, index=[f"{e:.0f}" for e in edges[:-1]]))
        st.caption("Eixo: lado equivalente do prédio (√área) em pixels.")

st.subheader("Inspeção visual")
st.caption("O guia recomenda olhar 30 a 50 imagens: prédios sem rótulo, polígonos deslocados, prédios colados anotados como um só.")
split = st.radio("Split", ["train", "val"], horizontal=True,
                 help="train: imagens de treino. val: imagens de validação, usadas no Mask AP.")
images = [im["file_name"] for im in load_coco(ds.coco(split))["images"]]
idx = st.slider("Imagem", 0, len(images) - 1, 0, help="Passe pelas imagens e confira se os polígonos batem "
                                                       "com os prédios.")
st.image(draw_annotations(ds, split, images[idx]), caption=images[idx], width=480)
