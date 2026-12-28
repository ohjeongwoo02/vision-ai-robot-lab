@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\..\..\code\D5\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\vision-ai-robot-lab\code\D5\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if /i "%~1"=="sample" (
  "%PY%" -B -X utf8 align_app.py sample
  exit /b
)
if /i "%~1"=="check" (
  "%PY%" -B -X utf8 align_app.py check
  exit /b
)
"%PY%" -B -X utf8 align_app.py real
if errorlevel 1 pause
