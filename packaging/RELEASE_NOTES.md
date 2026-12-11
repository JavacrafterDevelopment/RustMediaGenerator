Bug-fix release of **RustMediaGenerator**: models load again on NVIDIA GPUs.

### Downloads
- **macOS (Apple Silicon)**: `RustMediaGenerator-v0.0.3-macos-apple-silicon.zip`. Unzip, then right-click `RustMediaGenerator.app` → Open the first time (the app is not notarized). Needs macOS 14 or later.
- **Windows (x64)**: `RustMediaGenerator-v0.0.3-windows-x64.zip`. Unzip anywhere and run `RustMediaGenerator.exe`. Keep `uv.exe` next to it.

Upgrading: replace the app files and keep your `RustMediaGenerator-data` folder. The engine and your downloaded models are reused; nothing needs reinstalling or downloading again.

### Fixed
- **"Version 2 of 'kernels-community/activation' is not available in the local cache and Hugging Face Hub is in offline mode"** when loading a model on a GPU. Recent versions of transformers replace some layers with optimized kernels that they download from the Hugging Face Hub while the model loads. The app runs the model offline, so that download failed. The app now turns these Hub kernels off and uses the built-in PyTorch layers, which give the same images.

### Unchanged from v0.0.2
- nf4 loading from the local snapshot folder, low RAM use while loading, and the GPU memory manager for 8 GB cards (Advanced → GPU memory).
- Downloader progress, resume of partial downloads, and clearer download errors.

### Privacy
Models are downloaded only by your own `hf` CLI. The app stores no Hugging Face token or data; sign in yourself with `hf auth login` for gated models.
