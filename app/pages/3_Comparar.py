"""Comparação de todas as rodadas pelo avaliador COCO único."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from mapper42.runs import PARAM_COLUMNS, list_runs, read_curves, runs_table  # noqa: E402

ui.page("Comparar", "📊")
runs = list_runs()
df = runs_table(runs)
if df.empty:
    st.info("Nenhuma rodada ainda.")
    st.stop()

# ---------------------------------------------------------------- filtros
f1, f2, f3 = st.columns(3)
states = f1.multiselect("Estado", sorted(df["estado"].unique()), default=["done"] if "done" in set(df["estado"]) else None,
                        help="Filtra pelo estado da rodada. Só as concluídas (done) têm Mask AP.")
all_tags = sorted({t.strip() for ts in df["tags"] for t in ts.split(",") if t.strip()})
tags = f2.multiselect("Tags (qualquer uma)", all_tags,
                      help="Mostra as rodadas que têm pelo menos uma destas etiquetas (definidas em experiment.tags "
                           "ou criadas pela varredura).")
families = f3.multiselect("Família", sorted(df["model.family"].dropna().unique()),
                          help="Filtra pela biblioteca/família do modelo.")
view = df
if states:
    view = view[view["estado"].isin(states)]
if tags:
    view = view[view["tags"].apply(lambda s: any(t in s.split(", ") for t in tags))]
if families:
    view = view[view["model.family"].isin(families)]
view = view.sort_values("Mask AP", ascending=False, na_position="last")

st.subheader(f"{len(view)} rodada(s)")
st.dataframe(view, hide_index=True,
             column_config={"Mask AP": st.column_config.NumberColumn(format="%.4f"),
                            "AP75": st.column_config.NumberColumn(format="%.4f"),
                            "AP50": st.column_config.NumberColumn(format="%.4f")})
st.download_button("Baixar tabela (CSV, para o relatório)", view.to_csv(index=False).encode("utf-8"),
                   file_name="mapper42_resultados.csv", mime="text/csv",
                   help="Salva a tabela filtrada para abrir no Excel ou usar no relatório técnico.")

done = view.dropna(subset=["Mask AP"])
if done.empty:
    st.stop()

st.subheader("Mask AP por rodada")
st.bar_chart(done.set_index("id")[["Mask AP", "AP75"]], horizontal=True)

# ---------------------------------------------------------------- agrupamento
st.subheader("Média por parâmetro")
st.caption("Agrupe pelo parâmetro testado. Com várias sementes, o desvio mostra o ruído: "
           "uma diferença menor que o desvio não é diferença de verdade.")
group = st.selectbox("Agrupar por", PARAM_COLUMNS, index=PARAM_COLUMNS.index("optimizer.name"),
                     help="Junta as rodadas que têm o mesmo valor deste parâmetro e mostra média, desvio e "
                          "quantidade. Use o parâmetro que você variou na varredura.")
agg = (done.groupby(group, dropna=False)[["Mask AP", "AP75"]]
       .agg(["mean", "std", "count"]).round(4))
agg.columns = [f"{a} {b}" for a, b in agg.columns]
st.dataframe(agg, width="stretch")

# ---------------------------------------------------------------- curvas lado a lado
st.subheader("Curvas por época lado a lado")
by_id = {r["id"]: r for r in runs}
chosen = st.multiselect("Rodadas", list(done["id"]), default=list(done["id"])[:3],
                        help="Rodadas cujas curvas aparecem sobrepostas no gráfico abaixo.")
curves = {rid: read_curves(by_id[rid]) for rid in chosen}
curves = {k: v for k, v in curves.items() if v is not None}
if curves:
    common = set.intersection(*(set(c.columns) for c in curves.values())) - {"epoch"}
    if common:
        metric = st.selectbox("Coluna", sorted(common),
                              help="Métrica por época a comparar. Colunas com loss: menor é melhor; "
                                   "metrics/...(M): métricas de máscara, maior é melhor.")
        merged = pd.DataFrame({rid: c.set_index("epoch")[metric] for rid, c in curves.items()})
        st.line_chart(merged)
    else:
        st.caption("As rodadas escolhidas não têm colunas em comum (famílias diferentes registram nomes diferentes).")
