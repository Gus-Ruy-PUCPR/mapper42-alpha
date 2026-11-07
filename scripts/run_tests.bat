@echo off
REM Roda a bateria de testes do mapper42-alpha e grava tudo em test_output.txt
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
set PY=%CD%\.venv\Scripts\python.exe
if not exist "%PY%" (echo Ambiente nao encontrado. Rode antes: scripts\setup.bat & pause & exit /b 1)
set LOG=test_output.txt
echo mapper42-alpha - testes iniciados em %DATE% %TIME% > %LOG%
echo. >> %LOG%
echo ===== 1. check_env ===== >> %LOG%
"%PY%" scripts\check_env.py >> %LOG% 2>&1
echo. >> %LOG%
echo ===== 2. pytest ===== >> %LOG%
"%PY%" -m pytest -q -p no:cacheprovider >> %LOG% 2>&1
echo. >> %LOG%
echo ===== 2b. teste de contrato: ciclo completo de cada familia na CPU ===== >> %LOG%
set MAPPER42_SLOW=1
"%PY%" -m pytest -q -p no:cacheprovider tests/test_contract.py -k ciclo >> %LOG% 2>&1
set MAPPER42_SLOW=
echo. >> %LOG%
echo ===== 3. dataset sintetico ===== >> %LOG%
if exist data\synthetic\annotations\instances_val.json (echo ja existe >> %LOG%) else ("%PY%" -m mapper42.data.synthetic >> %LOG% 2>&1)
echo. >> %LOG%
echo ===== 4. smoke_dummy (pipeline sem GPU) ===== >> %LOG%
"%PY%" -m mapper42.jobqueue add configs\smoke_dummy.yaml --start >> %LOG% 2>&1
echo. >> %LOG%
echo ===== 5. smoke_rfdetr_seg (treino real na GPU + ONNX) ===== >> %LOG%
"%PY%" -m mapper42.jobqueue add configs\smoke_rfdetr_seg.yaml --start >> %LOG% 2>&1
echo. >> %LOG%
echo ===== 6. smoke_two_stage_rfdetr_seg (estrategia em duas etapas na GPU) ===== >> %LOG%
"%PY%" -m mapper42.jobqueue add configs\smoke_two_stage_rfdetr_seg.yaml --start >> %LOG% 2>&1
echo. >> %LOG%
echo ===== FIM %DATE% %TIME% ===== >> %LOG%
echo Testes concluidos. Resultado em test_output.txt
