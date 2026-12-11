Bug-fix release of **RustMediaGenerator**: the nf4 model now loads, uses far less memory, and runs on 8 GB GPUs.

### Downloads
- **macOS (Apple Silicon)**: `RustMediaGenerator-v0.0.2-macos-apple-silicon.zip`. Unzip, then right-click `RustMediaGenerator.app` → Open the first time (the app is not notarized). Needs macOS 14 or later.
- **Windows (x64)**: `RustMediaGenerator-v0.0.2-windows-x64.zip`. Unzip anywhere and run `RustMediaGenerator.exe`. Keep `uv.exe` next to it.

Upgrading from v0.0.1: replace the app files and keep your `RustMediaGenerator-data` folder. The engine and your downloaded models are reused; nothing needs reinstalling.

### Fixed
- **"We couldn't connect to 'https://huggingface.co' to load the files"** when loading a downloaded model. The model was complete; the loader looked up a file the repo doesn't have, which offline mode can't tell apart from a missing download. Models now load from their local snapshot folder.
- **All RAM in use while loading.** The 9.3B image model was first built in full 32-bit precision (~37 GB) before the 4-bit weights replaced it. It is now built without allocating memory, so nf4 needs about 6 GB of RAM to load.
- **All VRAM in use / too big for 8 GB GPUs.** A new memory manager keeps as much as fits on the GPU and moves the text encoder, image model and VAE between RAM and GPU when they don't all fit. Layers that still don't fit are streamed, and large embedding tables run on the CPU. Choose Auto, Keep all on GPU, or Lowest VRAM under Advanced → GPU memory.
- The local magic prompt's LoRA is kept in bf16 instead of float32, saving about 1.7 GB.
- Out-of-memory errors now say what to change.

### Downloader
- Progress bar with the size downloaded so far.
- Checks every file of a variant (including each weight shard), so an interrupted download shows as partly downloaded with **Resume download**, instead of as downloaded.
- Clearer failure messages (license not accepted, not signed in, disk full, connection lost). Cancelling no longer reports an error.
- No more Windows symlink warning (the cache works fine without symlinks).
- Picks the variant you downloaded if the selected one isn't downloaded, and refuses to start with a variant that isn't downloaded instead of failing later.
- Default variant on Windows is now nf4, the one that fits most GPUs.

### Privacy
Models are downloaded only by your own `hf` CLI. The app stores no Hugging Face token or data; sign in yourself with `hf auth login` for gated models.
