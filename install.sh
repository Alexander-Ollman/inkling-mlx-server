#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "Use a native Apple Silicon shell on macOS 15 or newer." >&2
  exit 1
fi
command -v uv >/dev/null || { echo "Install uv first (brew install uv)." >&2; exit 1; }
wheel=omlx-0.8.1-cp312-cp312-macosx_15_0_universal2.whl
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fLsS --retry 3 "https://github.com/jundot/omlx/releases/download/v0.8.1/$wheel" -o "$tmp/$wheel"
(cd "$tmp" && echo "f17d8398e6186a4893eba534ed3909e69f983cc21dabe7974b51564e01117469  $wheel" | shasum -a 256 -c -)
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python "$tmp/$wheel" 'transformers==5.22.2' 'huggingface-hub==2.4.0'
echo "Runtime installed. Run .venv/bin/python serve.py to download and serve Inkling."
