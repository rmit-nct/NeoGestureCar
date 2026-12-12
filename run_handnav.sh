#!/usr/bin/env bash
# Bản Linux/macOS của run_handnav.cmd
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "Chưa có .venv. Chạy ./setup.sh trước (xem README.md)." >&2
    exit 1
fi
# OpenCV wheel chỉ có Qt plugin xcb -> chạy qua XWayland, tránh cảnh báo plugin wayland.
export QT_QPA_PLATFORM=xcb
exec .venv/bin/python main.py "$@"
