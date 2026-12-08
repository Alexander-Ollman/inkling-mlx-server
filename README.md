# Inkling 2 Mini on Apple Silicon

Serve Inkling locally with image input, tool calls and an OpenAI-compatible chat endpoint. This launcher pairs the oQ3e mixed-precision checkpoint with its bundled DSpark draft model. On an M4 Max with 128 GiB unified memory we measured **73.91 decode tokens/s** and **69.99 end-to-end tokens/s** on a warmed 512-token stream (medians of 26 requests).

**[Read the serving guide and measurements](https://alexander-ollman.github.io/inkling-mlx-server/)** · [Benchmark data](docs/benchmarks.json) · [Checkpoint](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp/tree/5552e32ec7a50fa8e9b0bfe2002aab72f8b78975)

## Paste into your coding agent

```text
Serve Inkling 2 Mini with DSpark on this Apple Silicon Mac.
Use https://github.com/Alexander-Ollman/inkling-mlx-server and follow its README.
Reuse an existing checkout or clone the repo. Check prerequisites, run ./install.sh,
and start .venv/bin/python serve.py in a persistent local session.
Use --snapshot if the pinned oQ3e checkpoint is already on disk.
Use loopback port 8083 if available, or choose a free port.

Verify that GET /v1/models lists Inkling-2-Mini-oQ3e-mtp and that a real
POST /v1/chat/completions request asking “What is 27 times 6?” answers 162.
Leave the server running and give me the base URL, model ID, and stop command.
```

## Start the server

Use an Apple Silicon Mac running macOS 15 or newer, Xcode Command Line Tools (for Git/build tools), and [uv](https://docs.astral.sh/uv/). Allow space for the Python runtime and roughly 13.7 GB of model tensors. Runtime memory also depends on the prompt, images and generated tokens.

```sh
git clone https://github.com/Alexander-Ollman/inkling-mlx-server.git
cd inkling-mlx-server
./install.sh
.venv/bin/python serve.py
```

The installer creates a local Python 3.12 environment and checks the SHA-256 of the upstream oMLX 0.8.1 wheel. On first launch Hugging Face downloads the pinned revision to its cache. The launcher links the snapshot into a dedicated model directory under `~/.local/share/inkling-omlx`, enables MTP and starts one request slot on loopback, with paged prefix caching disabled. The first completion loads the model. Look for **Inkling 2 DSpark drafter loaded** in the server log.

To reuse existing weights, pass the directory containing `mtp.safetensors` and the three oQ3e model shards:

```sh
.venv/bin/python serve.py --snapshot /path/to/Inkling-2-Mini-oQ3e-mtp
```

An explicit snapshot is trusted local input. The launcher checks the expected shard sizes and required assets. For a revision-pinned download use the default launch. Use `--port` and `--data-dir` to choose a different port or isolated settings directory. Stop the foreground server with Ctrl-C.

## Send a request

```sh
curl -fsS http://127.0.0.1:8083/v1/models
curl -fsS http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Mini-oQ3e-mtp","messages":[{"role":"user","content":"What is 27 times 6?"}],"temperature":0,"max_tokens":256}'
```

For a local coding client, select its OpenAI-compatible provider, base URL `http://127.0.0.1:8083/v1`, and model ID `Inkling-2-Mini-oQ3e-mtp`. If the client requires an API-key string, use a placeholder such as `local` for this loopback configuration. The repository ships the server launcher and benchmark; the linked Qwen project has its own menu bar app.

## Measure your Mac

With the server running, open another terminal in this checkout:

```sh
.venv/bin/python benchmark.py --runs 3
```

The benchmark discards a 48-token warm-up, requests up to 512 tokens per stream, and prints actual token counts, time to first output, decode speed, and end-to-end speed. It counts reasoning deltas as output, matching the historical measurements. `--port` selects a different local server. The [guide](https://alexander-ollman.github.io/inkling-mlx-server/) explains why a high decode rate can coexist with a long wait for the first token.

The [upstream model](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [oMLX runtime](https://github.com/jundot/omlx/releases/tag/v0.8.1) are downloaded separately. No weights or machine-specific server state are distributed here.
