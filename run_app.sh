#!/usr/bin/env bash
# Starts the dashboard. First run creates a private Python environment and installs packages.
# With no internet, put the "wheels" folder next to this file first (see README).
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
if [ ! -f .venv/installed.flag ]; then
  if [ -d wheels ]; then .venv/bin/python -m pip install --no-index --find-links wheels -r requirements.txt
  else .venv/bin/python -m pip install -r requirements.txt; fi && touch .venv/installed.flag
fi
.venv/bin/python -m streamlit run app.py
