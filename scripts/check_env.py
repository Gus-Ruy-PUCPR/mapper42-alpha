"""Confere se o ambiente está pronto para treinar.   python scripts/check_env.py"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OK, WARN, FAIL = "OK  ", "AVISO", "FALHA"
problems = 0


def line(tag: str, text: str) -> None:
    global problems
    if tag == FAIL:
        problems += 1
    print(f"[{tag}] {text}")


line(OK if sys.version_info >= (3, 11) else WARN, f"Python {sys.version.split()[0]}")

if shutil.which("nvidia-smi"):
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    line(OK, f"nvidia-smi: {out}")
else:
    line(WARN, "nvidia-smi não encontrado (driver NVIDIA ausente ou fora do PATH)")

try:
    import torch
    line(OK, f"PyTorch {torch.__version__} (CUDA da build: {torch.version.cuda})")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        cap = f"sm_{p.major}{p.minor}"
        line(OK, f"GPU {p.name}, {p.total_memory / 1024 ** 3:.1f} GB, {cap}")
        archs = torch.cuda.get_arch_list()
        line(OK if cap in archs else FAIL,
             f"Build compilada para {cap}: {'sim' if cap in archs else 'NÃO'} (lista: {', '.join(archs)})")
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # PyTorch antigo, sem o parâmetro
            native = torch.cuda.is_bf16_supported()
        line(OK, f"bf16 em hardware: {'sim' if native else 'não'} (sem bf16 em hardware, o treino usa fp16)")
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        line(OK, f"Teste fp16 na GPU: soma = {(x @ x).float().sum().item():.1f}")
    else:
        line(FAIL, "torch.cuda.is_available() = False. Confira o driver NVIDIA e se instalou a build com CUDA.")
except ImportError:
    line(FAIL, "PyTorch não instalado")

from importlib.metadata import PackageNotFoundError, version  # noqa: E402

for mod in ("rfdetr", "pytorch_lightning", "albumentations", "pycocotools", "onnx", "onnxruntime", "streamlit",
            "pydantic"):
    try:
        line(OK, f"{mod} {version(mod)}")
    except PackageNotFoundError:
        line(FAIL, f"{mod} não instalado (pip install -r requirements.txt)")

try:
    import onnxruntime as ort
    line(OK, f"ONNX Runtime providers: {', '.join(ort.get_available_providers())}")
except ImportError:
    pass

try:
    from mapper42.settings import is_inside_onedrive, load_settings
    s = load_settings()
    for name in ("data_dir", "runs_dir", "weights_dir"):
        p = getattr(s, name)
        line(WARN if is_inside_onedrive(p) else OK, f"{name}: {p}" + ("  (dentro do OneDrive!)" if is_inside_onedrive(p) else ""))
except Exception as e:  # noqa: BLE001
    line(FAIL, f"settings: {e}")

print()
print("Tudo certo." if problems == 0 else f"{problems} problema(s) acima.")
sys.exit(1 if problems else 0)
