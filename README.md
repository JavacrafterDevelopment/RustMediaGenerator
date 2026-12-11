# RustMediaGenerator

A portable desktop app, written in Rust, for generating and editing images with AI models
that run on your own computer.

- **Portable.** One folder. Everything the app writes (settings, its private Python runtime,
  your images) goes in `RustMediaGenerator-data/` next to the app. Delete it to reset.
- **Your Hugging Face CLI does the downloading.** The app only runs `hf download …`,
  `hf auth whoami` and `hf cache ls`. It never asks for, reads or stores a Hugging Face
  token. For gated models you sign in yourself, in a terminal, with `hf auth login`.
- **Allowlisted models.** The app only offers models listed in [`src/models.rs`](src/models.rs).
- **Modern UI.** Light mode with a white background, a graphite dark mode, or follow the system.

## Models

| Model | Variants | Notes |
| :--- | :--- | :--- |
| [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | bf16 (38 GB), [fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) (21 GB), [nf4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) (14 GB) | Gated, Ideogram 4.6 Non-Commercial license. nf4 needs an NVIDIA (CUDA) or AMD (ROCm) GPU. |

### Ideogram 4.6 dev features in the app

Everything the model card and the [official inference code](https://github.com/ideogram-oss/ideogram4.6) offer:

| Feature | In the app |
| :--- | :--- |
| Text-to-image | **Create** mode |
| Image editing / image-to-image | **Edit** mode: describe one change to image 1 |
| Multiple reference images | Up to 8, reorderable; refer to them as "image 1", "image 2"… The reference-token budget (20,480) is checked before running |
| Multi-turn editing | **Edit this image** puts any result back in as image 1 |
| Output size matches the reference | "Same size as image 1" (default in Edit) |
| Resolutions | All 9 presets from the model docs, plus typeable width/height that snap to what the model accepts: multiples of 16, 256–8192 px per side, at most 4096×4096 px in total, aspect ratio up to 6:1. Typing 9999 gives the largest width allowed for the current height |
| Magic prompt (prompt enhancer) | Local `qwen3-vl-lora` on the model's own text encoder (no key, private), your own vLLM / OpenAI-compatible server, or hosted `claude-opus-v1` / `gemini-flash-v1` via OpenRouter. **Enhance now** shows the JSON caption so you can edit it before generating |
| Structured JSON captions | Write JSON in the prompt, or edit the magic-prompt caption |
| Color palette conditioning | Up to 16 colors, added to `style_description.color_palette` |
| Quantized weights (fp8, nf4) | Variant picker in the top bar |
| Snapback | On by default for edits; toggle under Advanced |
| Caption schema check | Error by default, or warn only (Advanced) |
| Sampler preset `V4_6_TURBO_12` | Steps, mu, std and alpha under Advanced, with reset |
| Seeds | Fixed or random; batches use consecutive seeds |
| Device | auto (CUDA, then Apple Silicon MPS, then CPU), or pick one |
| GPU memory | Auto (moves parts between RAM and GPU, streams layers that don't fit: nf4 runs on 8 GB GPUs), Keep all on GPU, or Lowest VRAM (Advanced) |
| Hive safety screening | Optional keys under Advanced (session only), or the `HIVE_*` environment variables |

Each image is saved as a PNG in `RustMediaGenerator-data/outputs/` with a `.json` next to it
holding the prompt, caption, seed and settings (never any keys).

## How it runs the model (and why Python)

Ideogram 4.6 dev's only official inference code is Python + PyTorch, so a pure-Rust
implementation would mean re-implementing and maintaining a 9.3B-parameter DiT, a Qwen3-VL
text encoder, a VAE, fp8 / bitsandbytes nf4 loading and the magic-prompt LoRA. Instead:

- The release zip bundles [uv](https://github.com/astral-sh/uv), a single small binary.
- **Setup → Install engine** uses it to download a standalone Python 3.12, create a virtual
  environment, and install PyTorch (`--torch-backend auto` picks the right CUDA / ROCm / CPU
  build) and the official `ideogram-4-6` package, pinned to a commit. All of it lives in
  `RustMediaGenerator-data/runtime/`; nothing is installed system-wide.
- A small worker script ([`python/worker.py`](python/worker.py), embedded in the binary)
  keeps the model loaded between runs and talks to the UI over JSON lines.
- The worker runs with `HF_HUB_OFFLINE=1`, so it only reads what your `hf download` already
  put in the Hugging Face cache. It never downloads or signs in. It loads from the repo's local
  snapshot folder, which every variant has complete (image model, text encoder, tokenizer, VAE,
  magic-prompt LoRA).
- Weights are loaded without ever building a full-precision copy in RAM (the 9.3B model starts
  on PyTorch's meta device and checkpoint tensors are assigned in place), so nf4 needs about
  6 GB of RAM to load instead of ~40 GB.
- On NVIDIA/AMD GPUs a small memory manager keeps as much on the GPU as fits: the text encoder,
  the image model and the VAE take turns when they don't all fit, layers that still don't fit
  are copied in for each pass, and large embedding tables run on the CPU.

**Tradeoff.** The app itself is a single native binary that starts instantly, but the first
run needs a one-time engine install of a few GB (PyTorch with CUDA is large). The
alternatives were worse for portability: requiring a system Python breaks on most machines,
and shipping PyTorch inside the zip would make a multi-GB download per platform and GPU type.
If you move the app folder after installing the engine, click **Reinstall engine**.

## Using it

1. Download the zip for your platform from [Releases](../../releases) and unzip it.
2. Install the Hugging Face CLI if needed (`pip install -U huggingface_hub`, or the button in
   Setup, which runs `uv tool install huggingface_hub`).
3. Accept the license on the model page, then run `hf auth login` in a terminal.
4. In the app, open **Setup**: install the engine, then download a model variant.
5. Write a prompt and press **Generate** (Ctrl/Cmd+Enter), or drop an image on the window to edit it.

macOS: the app is ad-hoc signed but not notarized. Right-click → Open the first time, or run
`xattr -dr com.apple.quarantine RustMediaGenerator.app`.

## Building

```bash
cargo run            # debug
cargo test           # unit tests (resolution rules, hf CLI parsing, download checks)
cargo build --release

# Worker tests: tiny stand-in models on the CPU, no GPU or network needed
uv venv --python 3.12 && uv pip install --torch-backend cpu torch pytest \
  "ideogram-4-6 @ https://github.com/ideogram-oss/ideogram4.6/archive/8d4685de27e2ba222dee8c757842c923f4cbb67d.zip"
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest python/tests
```

Add a model by adding an entry to `MODELS` in `src/models.rs` and, if it needs different
inference code, an adapter class in `python/worker.py`.

## Releases

`.github/workflows/release.yml` builds the macOS Apple Silicon `.app` and the Windows `.exe`,
bundles uv, zips them and publishes a GitHub release. It runs automatically when a version bump
in `Cargo.toml` is merged to `main` (whenever that `v<version>` tag does not exist yet), when a
`v*` tag is pushed (for example `git tag v0.0.4 && git push origin v0.0.4`), or by hand from the
Actions tab.
