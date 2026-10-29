@echo off
REM Abre a interface do mapper42-alpha no navegador (http://localhost:8501).
REM Deixe esta janela aberta enquanto usa a interface; fechar a janela encerra a interface
REM (treinos que ja estao rodando continuam).
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
set PY=%CD%\.venv\Scripts\python.exe
if not exist "%PY%" (
  echo Ambiente nao encontrado em %CD%\.venv. Rode antes: scripts\setup.bat
  pause
  exit /b 1
)
"%PY%" -m streamlit run app\Home.py
