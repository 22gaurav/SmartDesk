#!/usr/bin/env bash
# Build "SmartDesk AI.app" on macOS (Apple Silicon or Intel).
#   ./build.sh              venv + deps + tests + model download + .app
#   SKIP_TESTS=1 ./build.sh
#   PREFETCH_MODEL=0 ./build.sh   (model then downloads on first Smart Scan)
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "build.sh packages a macOS app and must run on macOS." >&2
  exit 1
fi
# Build for this Mac's CPU: arm64 (Apple Silicon) or x86_64 (Intel).
export SMARTDESK_ARCH="${SMARTDESK_ARCH:-$(uname -m)}"

PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || { echo "Python 3.11 not found. Install with: brew install python@3.11" >&2; exit 1; }

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt

if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  python -m pytest -q tests
fi

if [[ "${PREFETCH_MODEL:-1}" == "1" ]]; then
  echo "Downloading all-MiniLM-L6-v2 into ~/Library/Caches/SmartDeskAI/models (one time, ~90 MB)…"
  python - <<'PYEOF'
import sys; sys.path.insert(0, ".")
from core.embedder import SentenceTransformerEmbedder
SentenceTransformerEmbedder.load()
print(f"Model ready (cold load {SentenceTransformerEmbedder.last_load_seconds:.1f}s)")
PYEOF
fi

rm -rf build "dist/SmartDesk AI.app"
pyinstaller --noconfirm SmartDeskAI.spec
# Ad-hoc signature so macOS can track Desktop/Automation permissions for the app.
codesign --force --deep --sign - "dist/SmartDesk AI.app"
echo
echo "Built: dist/SmartDesk AI.app"
echo "Install: cp -R \"dist/SmartDesk AI.app\" /Applications/"
