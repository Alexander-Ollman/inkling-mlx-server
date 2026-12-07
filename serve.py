"""Serve the pinned Inkling checkpoint on loopback using oMLX."""
import argparse
import json
import os
from pathlib import Path
import sys

MODEL = "Inkling-2-Mini-oQ3e-mtp"
REVISION = "5552e32ec7a50fa8e9b0bfe2002aab72f8b78975"
WEIGHTS = {
    "model-00001-of-00003.safetensors": 5210355613,
    "model-00002-of-00003.safetensors": 5262058719,
    "model-00003-of-00003.safetensors": 2565819942,
    "mtp.safetensors": 635801416,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Reuse a complete local oQ3e-mtp snapshot.")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/inkling-omlx")
    parser.add_argument("--port", type=int, default=8083)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    executable = Path(sys.executable).parent / "omlx"
    if not executable.is_file():
        parser.error("Run ./install.sh and invoke this script with .venv/bin/python.")
    snapshot = args.snapshot
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download("mlx-community/" + MODEL, revision=REVISION))
    snapshot = snapshot.expanduser().resolve()
    for name, size in WEIGHTS.items():
        weight = snapshot / name
        if not weight.is_file() or weight.stat().st_size != size:
            parser.error(f"Incomplete or incompatible checkpoint: {weight}")
    for name in ("config.json", "processor_config.json", "tokenizer.json", "chat_template.jinja",
                 "model.safetensors.index.json", "tokenizer_config.json"):
        if not (snapshot / name).is_file():
            parser.error(f"Missing checkpoint asset: {name}")
    base = args.data_dir.expanduser().resolve()
    models = base / "models"
    models.mkdir(parents=True, exist_ok=True)
    link = models / MODEL
    try:
        link.symlink_to(snapshot, target_is_directory=True)
    except FileExistsError:
        if link.resolve() != snapshot:
            parser.error("This data directory already points to another checkpoint; use a fresh --data-dir.")
    settings = base / "model_settings.json"
    if not settings.exists():
        with settings.open("x") as stream:
            json.dump({"version": 2, "models": {MODEL: {"mtp_enabled": True}}}, stream)
    if json.loads(settings.read_text()).get("models", {}).get(MODEL, {}).get("mtp_enabled") is not True:
        parser.error("DSpark requires mtp_enabled=true in model_settings.json.")
    os.execv(executable, [str(executable), "serve", "--base-path", str(base), "--model-dir", str(models),
                          "--host", "127.0.0.1", "--port", str(args.port), "--headless",
                          "--no-cache", "--no-hf-cache", "--max-concurrent-requests", "1"])


if __name__ == "__main__":
    main()
