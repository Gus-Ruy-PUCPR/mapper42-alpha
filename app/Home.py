"""Página inicial do mapper42-alpha.   Rodar com:  streamlit run app/Home.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402  (ajusta o sys.path para o projeto)
import streamlit as st  # noqa: E402

from mapper42.data.dataset import list_datasets  # noqa: E402
from mapper42.jobqueue import pending_items, worker_pid  # noqa: E402
from mapper42.runs import list_runs  # noqa: E402
from mapper42.settings import SETTINGS_FILE, is_inside_onedrive, load_settings  # noqa: E402

ui.page("mapper42-alpha", "🛰️")
st.caption("Bancada de testes de estratégias de treino para segmentação de instância de prédios · AI4SDG Track 1")

s = load_settings()
runs = list_runs()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Datasets", len(list_datasets()))
c2.metric("Rodadas", len(runs))
c3.metric("Na fila", len(pending_items()))
c4.metric("Worker", "rodando" if worker_pid() else "parado")

st.subheader("Ambiente")
env = ui.environment()
if env.get("torch") is None:
    st.error("PyTorch não está instalado neste ambiente. Veja o README, seção Instalação.")
else:
    cols = st.columns(4)
    cols[0].metric("PyTorch", env["torch"], help=f"CUDA da build: {env.get('cuda_build')}")
    if env.get("cuda_ok"):
        cols[1].metric("GPU", env["gpu"], help=f"compute capability {env.get('capability')}")
        cols[2].metric("VRAM", f"{env['vram_gb']} GB")
        cols[3].metric("bf16 nativo", "sim" if env.get("bf16") else "não (use fp16)")
    else:
        st.warning("PyTorch não encontrou a GPU (torch.cuda.is_available() = False). "
                   "O treino vai rodar na CPU, muito mais devagar. Confira o driver NVIDIA e a build do PyTorch.")
missing = [m for m in ("ultralytics", "pycocotools", "onnx", "onnxruntime") if not env.get(m)]
if missing:
    st.warning("Pacotes faltando: " + ", ".join(missing) + ". Rode: pip install -r requirements.txt")
else:
    st.caption(" · ".join(f"{m} {env[m]}" for m in ("ultralytics", "pycocotools", "onnx", "onnxruntime")))

st.subheader("Pastas")
st.write({"dados": str(s.data_dir), "rodadas": str(s.runs_dir), "fila": str(s.queue_dir), "pesos": str(s.weights_dir)})
heavy = [p for p in (s.data_dir, s.runs_dir, s.weights_dir) if is_inside_onedrive(p)]
if heavy:
    st.warning(
        "Dados, rodadas ou pesos estão dentro do OneDrive. Esses arquivos são grandes e o OneDrive vai tentar "
        f"sincronizar tudo. Crie `{SETTINGS_FILE.name}` (copie de `settings.example.yaml`) apontando para uma pasta "
        "fora do OneDrive, por exemplo `C:/mapper42-dados`.")

st.subheader("Como usar")
st.markdown(
    """
1. **Dataset**: crie o sintético (teste rápido) ou prepare o CrowdAI.
2. **Novo experimento**: escolha um modelo de YAML em `configs/`, ajuste os parâmetros e envie para a fila.
3. **Execuções**: acompanhe a época, o log e as curvas; pare uma rodada se precisar.
4. **Comparar**: Mask AP de todas as rodadas, médias por parâmetro e curvas lado a lado.

Primeiro teste sugerido: `smoke_dummy.yaml` (sem GPU) e depois `smoke_yolo26n.yaml` (GPU, poucos minutos).
"""
)
