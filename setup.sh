#!/usr/bin/env bash
# Create a virtual environment and install Video Sorter.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt --upgrade-strategy only-if-needed

echo
echo "Installed. Start Video Sorter with:"
echo "  .venv/bin/python -m video_sorter"
