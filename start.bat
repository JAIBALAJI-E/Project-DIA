@echo off
setlocal
title Healthcare Assistant
cd /d "%~dp0"

rem Install again only when requirements.txt has changed.
if exist ".venv\installed.txt" fc /b requirements.txt ".venv\installed.txt" >nul 2>&1 && goto run

echo Installing the packages. This needs internet and takes a few minutes.
set "PY="
for %%V in (3.10 3.11 3.12 3.13) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/
  goto fail
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
copy /y requirements.txt ".venv\installed.txt" >nul

:run
echo Opening the assistant at http://localhost:8501 - close this window to stop it.
".venv\Scripts\python.exe" -m streamlit run ui.py --server.address localhost
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong. Read the message above.
pause
exit /b 1
