"""RustMediaGenerator inference worker.

The Rust app starts this script with the Python environment it set up, writes
one JSON request per line to stdin, and reads one JSON event per line from
stdout. Everything else (warnings, library logs) goes to stderr, which the app
shows in its log.

The worker runs with HF_HUB_OFFLINE=1: it only reads models that the user's own
`hf download` already put in the Hugging Face cache, and never downloads,
logs in or reads a token itself. Keys for optional services (OpenRouter, a
magic-prompt server, Hive) arrive per request and are kept in memory only.
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROTOCOL = sys.stdout
sys.stdout = sys.stderr  # keep library prints off the protocol stream


def emit(event: str, **fields) -> None:
  fields["event"] = event
  PROTOCOL.write(json.dumps(fields, ensure_ascii=False) + "\n")
  PROTOCOL.flush()


def log(message: str) -> None:
  emit("log", message=message)


def status(message: str) -> None:
  emit("status", message=message)


# --------------------------------------------------------------------------- #
# Ideogram 4.6 dev adapter
# --------------------------------------------------------------------------- #


class Ideogram46:
  def __init__(self) -> None:
    import torch  # noqa: F401  (fail early if the runtime is broken)

    self.pipe = None
    self.pipe_key: tuple[str, str] | None = None
    self.local_magic = None
    self.progress = {"done": 0, "total": 0, "image": 0, "images": 0}
    self.cancel_requested = False

  # ---- environment -------------------------------------------------------- #

  @staticmethod
  def pick_device(requested: str) -> str:
    import torch

    if requested and requested != "auto":
      return requested
    if torch.cuda.is_available():
      return "cuda"
    if torch.backends.mps.is_available():
      return "mps"
    return "cpu"

  @staticmethod
  def describe() -> dict:
    import torch

    info = {
      "torch": torch.__version__,
      "cuda": torch.cuda.is_available(),
      "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
      "gpus": [],
      "rocm": bool(getattr(torch.version, "hip", None)),
    }
    if info["cuda"]:
      for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info["gpus"].append(f"{props.name} ({props.total_memory / 2**30:.0f} GB)")
    try:
      import ideogram4  # noqa: F401

      info["package"] = "ideogram-4-6"
    except Exception as error:  # pragma: no cover - reported to the UI
      info["package_error"] = str(error)
    return info

  # ---- model -------------------------------------------------------------- #

  def unload(self) -> None:
    self.pipe = None
    self.pipe_key = None
    self.local_magic = None
    gc.collect()
    try:
      import torch

      if torch.cuda.is_available():
        torch.cuda.empty_cache()
      if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    except Exception:
      pass

  def load(self, repo: str, device: str):
    import torch
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

    device = self.pick_device(device)
    key = (repo, device)
    if self.pipe is not None and self.pipe_key == key:
      return self.pipe
    self.unload()
    if repo.endswith("-nf4") and device not in ("cuda",):
      raise RuntimeError(
        "The nf4 weights need an NVIDIA (CUDA) or AMD (ROCm) GPU. "
        "Pick the bf16 or fp8 variant on this machine."
      )
    status(f"Loading {repo} on {device} (the first load can take a few minutes)...")
    started = time.time()
    config = Ideogram4_6PipelineConfig()
    config.weights_repo = repo
    pipe = Ideogram4_6Pipeline.from_pretrained(config=config, device=device, dtype=torch.bfloat16)

    def on_step(_module, _args):
      p = self.progress
      p["done"] += 1
      emit(
        "progress",
        step=min(p["done"], p["total"]),
        steps=p["total"],
        image=p["image"],
        images=p["images"],
      )

    pipe.conditional_transformer.register_forward_pre_hook(on_step)
    self.pipe = pipe
    self.pipe_key = key
    log(f"Model loaded in {time.time() - started:.0f}s")
    emit("loaded", repo=repo, device=device)
    return pipe

  # ---- magic prompt ------------------------------------------------------- #

  def magic(self, req: dict, seed: int):
    from ideogram4 import (
      MAGIC_PROMPTS,
      Qwen3VlLoraMagicPrompt,
      Qwen3VlLoraServerMagicPrompt,
      resolve_lora_dir,
    )

    magic = req.get("magic") or {}
    mode = magic.get("mode", "off")
    repo = req["repo"]
    if mode == "local":
      pipe = self.load(repo, req.get("device", "auto"))
      if self.local_magic is None:
        status("Attaching the magic-prompt LoRA to the text encoder...")
        self.local_magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, resolve_lora_dir(repo))
      self.local_magic.seed = seed
      return self.local_magic, "qwen3-vl-lora (local)"
    if mode == "server":
      url = (magic.get("server_url") or "").strip()
      if not url:
        raise RuntimeError("Enter the magic-prompt server URL (for example http://localhost:8000/v1).")
      return (
        Qwen3VlLoraServerMagicPrompt(
          url,
          resolve_lora_dir(repo, weights=False),
          api_key=magic.get("server_key") or os.environ.get("MAGIC_PROMPT_URL_KEY") or None,
          seed=seed,
        ),
        f"qwen3-vl-lora via {url}",
      )
    if mode == "hosted":
      name = magic.get("hosted_model") or "claude-opus-v1"
      key = magic.get("api_key") or os.environ.get("MAGIC_PROMPT_API_KEY")
      if not key:
        raise RuntimeError(
          "The hosted magic prompt needs an OpenRouter API key "
          "(enter it in the app for this session, or set MAGIC_PROMPT_API_KEY)."
        )
      return MAGIC_PROMPTS[name](api_key=key), f"{name} via OpenRouter"
    return None, "off"

  def expand(self, req: dict, references, seed: int) -> str:
    from ideogram4 import aspect_ratio_from_size

    magic, label = self.magic(req, seed)
    if magic is None:
      return req["prompt"]
    width, height = req.get("width"), req.get("height")
    aspect = "1:1" if not width or not height else aspect_ratio_from_size(width, height)
    task = "edit" if references else f"text-to-image, {aspect}"
    status(f"Magic prompt ({label}): expanding the prompt ({task})...")
    caption = magic.expand(req["prompt"], aspect_ratio=aspect, reference_images=references)
    return caption

  # ---- helpers ------------------------------------------------------------ #

  @staticmethod
  def apply_palette(caption: str, palette: list[str]) -> str:
    if not palette:
      return caption
    try:
      data = json.loads(caption)
    except Exception:
      log("Color palette skipped: the prompt is not a JSON caption (turn on magic prompt or write JSON).")
      return caption
    style = data.get("style_description") if isinstance(data, dict) else None
    if not isinstance(style, dict):
      log("Color palette skipped: the caption has no style_description.")
      return caption
    style.pop("color_palette", None)
    style["color_palette"] = [c.upper() for c in palette][:16]  # must stay the last key
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)

  @staticmethod
  def screen_prompt(text: str, key: str | None) -> None:
    from ideogram4 import moderate_prompt

    if not key:
      log("WARNING: no Hive text moderation key: prompt safety screening is off.")
      return
    flags = moderate_prompt(text, key)
    if flags:
      raise RuntimeError("Prompt rejected by Hive text moderation: " + ", ".join(n for n, _ in flags))

  @staticmethod
  def screen_image(image, key: str | None, what: str) -> None:
    from ideogram4 import moderate_image

    if not key:
      log(f"WARNING: no Hive visual moderation key: {what} safety screening is off.")
      return
    flags = moderate_image(image, key)
    if flags:
      raise RuntimeError(f"{what} rejected by Hive visual moderation: " + ", ".join(n for n, _ in flags))

  @staticmethod
  def open_references(paths: list[str]):
    from PIL import Image

    return [Image.open(p).convert("RGB") for p in paths]

  # ---- requests ----------------------------------------------------------- #

  def enhance(self, req: dict) -> None:
    references = self.open_references(req.get("references") or [])
    seed = int(req.get("seed") or 0)
    hive = req.get("hive") or {}
    self.screen_prompt(req["prompt"], hive.get("text") or os.environ.get("HIVE_TEXT_MODERATION_KEY"))
    caption = self.expand(req, references, seed)
    if not references:
      caption = self.apply_palette(caption, req.get("palette") or [])
    emit("enhanced", caption=caption)

  def generate(self, req: dict) -> None:
    from ideogram4 import Ideogram4_6PipelineConfig, check_sizes

    references = self.open_references(req.get("references") or [])
    width, height = req.get("width"), req.get("height")
    if references and req.get("match_reference", True):
      width = height = None
    config = Ideogram4_6PipelineConfig()
    out_w, out_h = check_sizes([references], height=height, width=width, config=config)

    hive = req.get("hive") or {}
    text_key = hive.get("text") or os.environ.get("HIVE_TEXT_MODERATION_KEY")
    visual_key = hive.get("visual") or os.environ.get("HIVE_VISUAL_MODERATION_KEY")
    self.screen_prompt(req["prompt"], text_key)
    for i, ref in enumerate(references, 1):
      self.screen_image(ref, visual_key, f"Reference image {i}")

    count = max(1, int(req.get("count") or 1))
    seed = int(req.get("seed") or 0)
    seeds = [seed + i for i in range(count)]
    caption_override = (req.get("caption") or "").strip()
    sampler = req.get("sampler") or {}
    steps = int(sampler.get("steps") or 12)
    out_dir = Path(req["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    caption = None
    for index, image_seed in enumerate(seeds):
      if caption_override:
        caption = caption_override
      elif caption is None or req.get("magic_per_image"):
        caption = self.expand(req, references, image_seed)
        if not references:
          caption = self.apply_palette(caption, req.get("palette") or [])
        if caption != req["prompt"]:
          emit("enhanced", caption=caption)
      pipe = self.load(req["repo"], req.get("device", "auto"))
      self.progress = {"done": 0, "total": steps, "image": index + 1, "images": count}
      status(f"Generating image {index + 1} of {count} ({out_w}x{out_h}, seed {image_seed})...")
      started = time.time()
      images = pipe(
        caption,
        reference_images=[references],
        height=height,
        width=width,
        num_steps=steps,
        mu=float(sampler.get("mu", 1.25)),
        std=float(sampler.get("std", 2.25)),
        alpha=float(sampler.get("alpha", 0.25)),
        seed=image_seed,
        raise_on_caption_issues=not req.get("warn_on_caption_issues", False),
        snapback=bool(req.get("snapback", True)),
      )
      image = images[0]
      self.screen_image(image, visual_key, "Generated image")
      stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
      path = out_dir / f"{stamp}_seed{image_seed}.png"
      n = 1
      while path.exists():
        path = out_dir / f"{stamp}_seed{image_seed}_{n}.png"
        n += 1
      image.save(path)
      meta = {
        "model": req.get("model_name"),
        "repo": req["repo"],
        "mode": "edit" if references else "text-to-image",
        "prompt": req["prompt"],
        "caption": caption,
        "seed": image_seed,
        "width": image.width,
        "height": image.height,
        "references": req.get("references") or [],
        "snapback": bool(req.get("snapback", True)),
        "sampler": {"steps": steps, **{k: sampler.get(k) for k in ("mu", "std", "alpha")}},
        "magic_prompt": (req.get("magic") or {}).get("mode", "off") if not caption_override else "edited caption",
        "seconds": round(time.time() - started, 1),
      }
      path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
      emit("image", path=str(path), seed=image_seed, caption=caption, width=image.width, height=image.height,
           seconds=meta["seconds"])


ADAPTERS = {"ideogram4.6": Ideogram46}


def main() -> None:
  adapters: dict[str, object] = {}

  def adapter(name: str):
    if name not in adapters:
      if name not in ADAPTERS:
        raise RuntimeError(f"unknown model backend {name!r}")
      adapters[name] = ADAPTERS[name]()
    return adapters[name]

  try:
    info = Ideogram46.describe()
    emit("ready", **info)
  except Exception as error:
    emit("fatal", message=f"The Python runtime is not working: {error}", trace=traceback.format_exc())
    return

  for line in sys.stdin:
    line = line.strip()
    if not line:
      continue
    try:
      req = json.loads(line)
    except json.JSONDecodeError as error:
      emit("error", message=f"bad request: {error}")
      continue
    cmd = req.get("cmd")
    job = req.get("job")
    try:
      if cmd == "quit":
        break
      if cmd == "unload":
        for a in adapters.values():
          a.unload()
        emit("unloaded", job=job)
      elif cmd == "load":
        adapter(req["backend"]).load(req["repo"], req.get("device", "auto"))
      elif cmd == "enhance":
        adapter(req["backend"]).enhance(req)
      elif cmd == "generate":
        adapter(req["backend"]).generate(req)
      else:
        raise RuntimeError(f"unknown command {cmd!r}")
      emit("done", job=job)
    except Exception as error:
      traceback.print_exc()
      emit("error", job=job, message=str(error) or error.__class__.__name__)


if __name__ == "__main__":
  random.seed()
  main()
