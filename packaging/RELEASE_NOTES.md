First release of **RustMediaGenerator**, a portable desktop app for generating and editing images with local AI models.

### Downloads
- **macOS (Apple Silicon)**: `RustMediaGenerator-v0.0.1-macos-apple-silicon.zip`. Unzip, then right-click `RustMediaGenerator.app` → Open the first time (the app is not notarized). Needs macOS 14 or later.
- **Windows (x64)**: `RustMediaGenerator-v0.0.1-windows-x64.zip`. Unzip anywhere and run `RustMediaGenerator.exe`. Keep `uv.exe` next to it.

### What's in it
- First model: **Ideogram 4.6 dev** (bf16, fp8, and nf4 on NVIDIA/AMD GPUs).
- Text-to-image and image editing with up to 8 reference images, multi-turn editing ("Edit this image"), snapback.
- Magic prompt (prompt enhancer): local LoRA, your own vLLM server, or hosted via OpenRouter. Review and edit the caption before generating.
- Typeable width and height that snap to what the model supports, plus the model's resolution presets.
- Color palette, seeds and batches, sampler settings, optional Hive safety screening.
- Light mode with a white background, dark mode, or follow the system.

### Privacy
Models are downloaded only by your own `hf` CLI. The app stores no Hugging Face token or data; sign in yourself with `hf auth login` for gated models.

See README.txt in the zip for first-run steps.
