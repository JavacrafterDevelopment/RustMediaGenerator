Bug-fix release of **RustMediaGenerator**: fixes NF4 model loading on NVIDIA GPUs when memory management is active, plus GPU memory, FP8 Magic Prompt, and UI/reliability fixes.

### Downloads
- **macOS (Apple Silicon)**: `RustMediaGenerator-v0.0.4-macos-apple-silicon.zip`. Unzip, then right-click `RustMediaGenerator.app` → Open the first time (the app is not notarized). Needs macOS 14 or later.
- **Windows (x64)**: `RustMediaGenerator-v0.0.4-windows-x64.zip`. Unzip anywhere and run `RustMediaGenerator.exe`. Keep `uv.exe` next to it.

Upgrading: replace the app files and keep your `RustMediaGenerator-data` folder. The engine and your downloaded models are reused; nothing needs reinstalling or downloading again.

### Fixed
- **"The nf4 weights need an NVIDIA (CUDA) or AMD (ROCm) GPU." on NVIDIA GPUs**: when GPU memory management staged NF4 transformer weights in CPU RAM first (on 8–12 GB cards or in `low` memory mode), the loader treated the CPU staging device as a non-GPU system and aborted. CPU-staged NF4 loading is now allowed whenever CUDA is active while non-CUDA machines still report the error cleanly.
- **GPU memory budgeting and low-VRAM loading**: NF4 quantization metadata (`quant_state`) is now included in VRAM estimates, `low` memory mode always stages on CPU instead of attempting to fit the full model on GPU, out-of-memory loads fall back to CPU staging cleanly, language-model layers are kept ahead of vision blocks when memory is tight, and layer-streaming headroom is reserved so generations do not OOM mid-step.
- **FP8 local Magic Prompt hook conflict & VRAM leak**: managed FP8 models now remove memory-manager hooks before attaching the local Magic Prompt LoRA and track LoRA weights as managed buffers so they stream and evict cleanly instead of failing with `already has a forward hook` or leaking VRAM.
- **Edit-mode first run & error recovery**: the memory manager now accounts for reference images on the first edit run after load and resets/frees GPU memory cleanly if a job fails.
- **UI, worker, and download reliability**: `Unload model` updates UI state reliably and disables when no model is loaded; saved gallery prompts from `.json` sidecars are preserved; `\r` progress bar updates no longer flood the log; corrupt or empty shard index files are detected as incomplete downloads; and the worker process is reaped cleanly on exit.

### Privacy
Models are downloaded only by your own `hf` CLI. The app stores no Hugging Face token or data; sign in yourself with `hf auth login` for gated models.
