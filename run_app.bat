@echo off
REM Starts the dashboard. First run creates a private Python environment and installs packages.
REM If this laptop has no internet, put the "wheels" folder next to this file first (see README).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\installed.flag (
  if exist wheels ( .venv\Scripts\python -m pip install --no-index --find-links wheels -r requirements.txt ) else ( .venv\Scripts\python -m pip install -r requirements.txt )
  if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )
  echo ok> .venv\installed.flag
)
.venv\Scripts\python -m streamlit run app.py
