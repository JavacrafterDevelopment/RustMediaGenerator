Bug-fix and performance release of **RustMediaGenerator**: fixes 8 GB GPU stalls during generation and local Magic Prompt, cuts VRAM usage by ~2 GB, and adds live Magic Prompt progress.

### Downloads
- **macOS (Apple Silicon)**: `RustMediaGenerator-v0.0.5-macos-apple-silicon.zip`. Unzip, then right-click `RustMediaGenerator.app` → Open the first time (the app is not notarized). Needs macOS 14 or later.
- **Windows (x64)**: `RustMediaGenerator-v0.0.5-windows-x64.zip`. Unzip anywhere and run `RustMediaGenerator.exe`. Keep `uv.exe` next to it.

Upgrading: replace the app files and keep your `RustMediaGenerator-data` folder. The engine and your downloaded models are reused; nothing needs reinstalling or downloading again.

### Fixed & Improved
- **Stalls near the end of generation (e.g. step 11/12) on 8 GB Windows GPUs**:
  - **Compact text conditioning (~2 GB less VRAM)**: text encoding now runs only on the actual prompt tokens instead of the 4,096+ zero-padded image slots, and caches the projected text conditioning across denoising steps instead of recomputing and holding ~1–2 GB of zero-padded buffers on every step.
  - **Zero-copy-back streaming (2× less PCIe traffic)**: blocks that stream from system RAM no longer copy read-only weights back from GPU to CPU after every forward pass — they release GPU memory immediately and re-bind to their existing CPU tensors.
  - **Windows WDDM Shared GPU Memory protection**: increased transformer/text activation reserves and added per-step CUDA cache trimming when streaming is active so PyTorch's caching allocator no longer fragments past 8 GB physical VRAM into slow system-RAM fallback.
- **Local Magic Prompt stalls & missing progress**:
  - **Visual encoder offloaded during text-to-image**: unused Qwen3-VL vision modules (~600–800 MB with LoRA) now stay off GPU unless reference images are attached, freeing VRAM so language layers stay resident instead of streaming per token.
  - **Live token/s progress & periodic cache trimming**: local Magic Prompt now updates the status bar live with stage (`brief 1/2`, `caption 2/2`, `edit caption`), token count, and tokens/sec (without flooding the log), trims CUDA cache between stages and every 64 tokens when streaming, and generation shows `Decoding image...` during VAE decode.

### Privacy
Models are downloaded only by your own `hf` CLI. The app stores no Hugging Face token or data; sign in yourself with `hf auth login` for gated models.
