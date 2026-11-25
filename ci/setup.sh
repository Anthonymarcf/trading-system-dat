#!/usr/bin/env bash
# Entorno reproducible: Python del runner + dependencias con hash fijo (pip rechaza cualquier wheel distinto).
set -euo pipefail
python3 --version
python3 -m venv .venv
.venv/bin/pip install --quiet --disable-pip-version-check --no-deps --only-binary=:all: --require-hashes -r requirements.lock
.venv/bin/pip freeze > /tmp/pip_freeze.txt
python3 ci/check_policy.py
(cd CODIGO_PYTHON && ../.venv/bin/python -I -m unittest discover -s tests 2>&1 | tail -3)
