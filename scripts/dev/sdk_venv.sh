#!/usr/bin/env bash
# Development-only: a virtual environment with the official OpenAI and Anthropic Python SDKs for
# tests/test_native_server_sdk.py. Downloads the two packages and their dependencies from PyPI into .deps/venv-sdk.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$ROOT/.deps/venv-sdk"
mkdir -p "$ROOT/.deps"
[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check "openai==3.76.1" "anthropic==2.25.0"
"$VENV/bin/python" -c 'import anthropic, openai, sys; print(f"python {sys.version.split()[0]}, openai {openai.__version__}, anthropic {anthropic.__version__}")'
