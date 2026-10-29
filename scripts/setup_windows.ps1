# Instala o ambiente do mapper42-alpha no Windows.
#
# Rode no PowerShell, a partir da pasta do projeto:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# O ambiente virtual fica dentro do projeto, na pasta .venv (ignorada pelo Git).
# Para remover tudo depois do projeto: apague a pasta do projeto. Nada fica instalado no sistema.
#
# CUDA: você NÃO precisa instalar o CUDA Toolkit. O PyTorch já traz o runtime CUDA
# dentro do pacote; só é preciso um driver NVIDIA recente (580 ou mais novo para CUDA 13).

param(
    [string]$VenvDir = "",
    # cu130 = build CUDA 13.0 do PyTorch. Suporta Turing (RTX 2060 Super) e mais novas.
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu130"
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
if (-not $VenvDir) { $VenvDir = Join-Path $ProjectDir ".venv" }

function Invoke-Checked {
    # Comandos externos (python, pip) não disparam erro no PowerShell 5.1: conferimos o código de saída.
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Falhou: $Exe $($Arguments -join ' ')" }
}

Write-Host "== 1/6 Verificando o driver NVIDIA" -ForegroundColor Cyan
try {
    $driver = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) 2>$null
    Write-Host "   GPU e driver: $driver"
    $version = [double](($driver -split ",")[1].Trim().Split(".")[0])
    if ($version -lt 580) {
        Write-Warning "Driver $version é antigo para CUDA 13 (precisa 580+). Atualize pelo NVIDIA App ou nvidia.com/drivers e rode este script de novo."
    }
} catch {
    Write-Warning "nvidia-smi não encontrado. Instale o driver NVIDIA antes de treinar na GPU."
}

Write-Host "== 2/6 Verificando o Python" -ForegroundColor Cyan
$py = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $py) { throw "Python não encontrado no PATH. Instale o Python 3.11 ou mais novo (python.org)." }
$pyver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "   Python $pyver"
if ([version]$pyver -lt [version]"3.11") { throw "O PyTorch atual exige Python 3.11+. Você tem $pyver." }

Write-Host "== 3/6 Criando o ambiente virtual em $VenvDir" -ForegroundColor Cyan
if (-not (Test-Path "$VenvDir\Scripts\python.exe")) {
    Invoke-Checked "python" @("-m", "venv", $VenvDir)
}
$vpy = "$VenvDir\Scripts\python.exe"
Invoke-Checked $vpy @("-m", "pip", "install", "--upgrade", "pip")

Write-Host "== 4/6 Instalando PyTorch com CUDA ($TorchIndex) - download grande, pode demorar" -ForegroundColor Cyan
Invoke-Checked $vpy @("-m", "pip", "install", "torch", "torchvision", "--index-url", $TorchIndex)

Write-Host "== 5/6 Instalando as demais dependências" -ForegroundColor Cyan
Invoke-Checked $vpy @("-m", "pip", "install", "-r", "$ProjectDir\requirements.txt")
& $vpy -m pip freeze | Out-File -Encoding utf8 "$ProjectDir\requirements.lock.txt"
Write-Host "   Versões exatas gravadas em requirements.lock.txt"

Write-Host "== 6/6 Conferindo o ambiente" -ForegroundColor Cyan
Push-Location $ProjectDir
& $vpy scripts\check_env.py
Pop-Location

Write-Host ""
Write-Host "Pronto. Para abrir a interface:  scripts\run_app.bat" -ForegroundColor Green
Write-Host "Para rodar os testes:           scripts\run_tests.bat"
Write-Host "Para ativar o ambiente num terminal:  $VenvDir\Scripts\Activate.ps1"
