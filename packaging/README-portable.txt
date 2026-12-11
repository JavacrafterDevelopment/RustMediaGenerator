RustMediaGenerator (portable)
=============================

Generate and edit images on your own computer with local AI models.

Everything the app writes (settings, its private Python runtime, your images) goes in a
"RustMediaGenerator-data" folder next to the app. Delete that folder to reset the app.
Model weights stay in your Hugging Face cache, managed by your own `hf` CLI.

First run
---------
1. Install the Hugging Face CLI if you don't have it:   pip install -U huggingface_hub
   (or let the app do it from Setup, using the bundled uv).
2. Accept the model license on https://huggingface.co/ideogram-ai/Ideogram-4.6-dev
   and sign in yourself in a terminal:                    hf auth login
   The app never asks for, reads or stores your token.
3. In the app, open Setup and click "Install engine" (installs Python + PyTorch into the
   data folder; several GB).
4. In Setup, download one model variant (bf16 38 GB, fp8 21 GB, nf4 14 GB [NVIDIA/AMD only]).
   Each variant is complete on its own. With an 8-16 GB NVIDIA/AMD GPU, pick nf4.
5. Write a prompt and press Generate.

macOS
-----
The app is not notarized. The first time, right-click RustMediaGenerator.app and choose
Open, or run:  xattr -dr com.apple.quarantine RustMediaGenerator.app
Keep the app in a folder you can write to (not straight out of Downloads in a
quarantined state), so its data folder can sit next to it.

Windows
-------
Keep uv.exe next to RustMediaGenerator.exe. Windows SmartScreen may warn about an
unsigned app: choose "More info" then "Run anyway".
