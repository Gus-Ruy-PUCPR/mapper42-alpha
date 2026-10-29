@echo off
REM Instala (ou reinstala) o ambiente do mapper42-alpha em .venv, dentro do projeto.
REM A saida tambem e gravada em setup_output.txt.
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[Text.Encoding]::UTF8; & '%~dp0setup_windows.ps1' *>&1 | ForEach-Object { $_ } | Tee-Object -FilePath '%CD%\setup_output.txt'"
echo.
pause
