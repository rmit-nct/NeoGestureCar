#!/usr/bin/env bash
# Tạo môi trường Python 3.11 và cài thư viện cho NEO HandNav Car (Linux/macOS).
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
else
    echo "Cần Python 3.11 (hoặc cài 'uv' để tự tải Python 3.11)." >&2
    exit 1
fi

[ -f .env ] || cp .env.example .env
echo "Xong. Chạy: ./run_handnav.sh --dry-run"
