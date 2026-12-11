"""RustMediaGenerator inference worker.

The Rust app starts this script with the Python environment it set up, writes
one JSON request per line to stdin, and reads one JSON event per line from
stdout. Everything else (warnings, library logs) goes to stderr, which the app
shows in its log.

The worker runs with HF_HUB_OFFLINE=1: it only reads models that the user's own
`hf download` already put in the Hugging Face cache, and never downloads,
logs in or reads a token itself. Keys for optional services (OpenRouter, a
magic-prompt server, Hive) arrive per request and are kept in memory only.

Models are loaded from their local snapshot folder (not by repo id), with
parameters created on the meta device so no full-precision copy is ever built
in RAM, and, on CUDA, under a memory manager that moves the text encoder, the
transformer and the VAE between the GPU and RAM so the model runs on 8 GB
cards.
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

# transformers 5 swaps some layers (SiLU, RMSNorm, rotary...) for kernels it
# downloads from the Hub repos under kernels-community whenever a model is
# loaded on a GPU. The worker is offline, so that download fails and the load
# fails with it. The built-in torch layers give the same results.
os.environ["USE_HUB_KERNELS"] = "0"

PROTOCOL = sys.stdout
sys.stdout = sys.stderr  # keep library prints off the protocol stream

GIB = 1 << 30
MIB = 1 << 20


def emit(event: str, **fields) -> None:
  fields["event"] = event
  PROTOCOL.write(json.dumps(fields, ensure_ascii=False) + "\n")
  PROTOCOL.flush()


def log(message: str) -> None:
  emit("log", message=message)


def status(message: str) -> None:
  emit("status", message=message)


def gib(n: float) -> str:
  return f"{n / GIB:.1f} GB"


# --------------------------------------------------------------------------- #
# Local weights
# --------------------------------------------------------------------------- #


def local_snapshot(repo: str) -> str:
  """The folder of `repo` in the Hugging Face cache, without touching the network.

  Loading by folder instead of by repo id matters: with HF_HUB_OFFLINE=1,
  transformers cannot tell a file the repo does not have (such as
  tokenizer/config.json) from a file that was never downloaded, and fails.
  """
  if os.path.isdir(repo):
    return repo
  from huggingface_hub import snapshot_download

  try:
    return snapshot_download(repo_id=repo, local_files_only=True)
  except Exception as error:
    raise RuntimeError(
      f"{repo} is not in your Hugging Face cache. Download it in Setup (step 4) first."
    ) from error


def _component_files(root: str, index_name: str) -> list[str]:
  """Files of a weights component, from its index (sharded) or the single file."""
  index = os.path.join(root, index_name)
  if os.path.isfile(index):
    try:
      with open(index, encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map")
      if not isinstance(weight_map, dict) or not weight_map:
        return [f"{index_name} (invalid)"]
      shards = sorted(set(weight_map.values()))
    except (OSError, ValueError):
      return [f"{index_name} (unreadable)"]
    folder = os.path.dirname(index_name)
    return [index_name] + [f"{folder}/{s}" if folder else s for s in shards]
  return [index_name.removesuffix(".index.json")]


def missing_files(root: str, config) -> list[str]:
  te = config.text_encoder_subfolder
  wanted = [
    *_component_files(root, config.conditional_index_filename),
    config.autoencoder_filename,
    f"{te}/config.json",
    *_component_files(root, f"{te}/model.safetensors.index.json"),
    f"{config.tokenizer_subfolder}/tokenizer_config.json",
  ]
  return [name for name in wanted if not os.path.isfile(os.path.join(root, name))]


def folder_bytes(path: str) -> int:
  total = 0
  for base, _dirs, files in os.walk(path):
    for name in files:
      try:
        total += os.path.getsize(os.path.join(base, name))
      except OSError:
        pass
  return total


# --------------------------------------------------------------------------- #
# Low-memory loading
# --------------------------------------------------------------------------- #


_ALLOW_CPU_BNB = False  # tests build 4-bit weights on the CPU
_TRANSFORMER_CONFIG = None  # tests use a tiny transformer
_IO_MIN_BYTES = 32 * MIB  # embedding tables this big may run on the CPU


def _no_meta(model, what: str) -> None:
  missing = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
  if missing:
    raise RuntimeError(f"{what}: {len(missing)} weights missing from the checkpoint, e.g. {missing[:3]}")


def _load_bnb4bit(model, state_dict: dict, device, dtype) -> None:
  """Like ideogram4's load_bnb4bit_state_dict, for a model built on the meta device."""
  import bitsandbytes as bnb
  from ideogram4.quantized_loading import _BNB_SIBLING_SUFFIXES

  consumed: set[str] = set()
  by_prefix: dict[str, dict] = {}
  for key, value in state_dict.items():
    if ".quant_state." in key or key.endswith(_BNB_SIBLING_SUFFIXES):
      owner = key.split(".weight.", 1)[0] + ".weight"
      by_prefix.setdefault(owner, {})[key] = value
  for full_name in list(state_dict):
    if ".quant_state." in full_name or full_name.endswith(_BNB_SIBLING_SUFFIXES):
      continue
    parent_path, _, param_name = full_name.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    if not isinstance(parent._parameters.get(param_name), bnb.nn.Params4bit):
      continue
    tensor = state_dict.pop(full_name)
    stats = {k: v for k, v in by_prefix.pop(full_name, {}).items() if k.startswith(full_name + ".")}
    for k in stats:
      state_dict.pop(k, None)
    consumed.add(full_name)
    consumed.update(stats)
    parent._parameters[param_name] = bnb.nn.Params4bit.from_prequantized(
      data=tensor, quantized_stats=stats, requires_grad=False, device=device, module=parent
    )
  by_prefix.clear()
  remaining = {}
  for key in list(state_dict):
    value = state_dict.pop(key)
    if key in consumed:
      continue
    remaining[key] = value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
  missing, unexpected = model.load_state_dict(remaining, strict=False, assign=True)
  missing = [m for m in missing if m not in consumed]
  if missing:
    raise RuntimeError(f"missing keys after quantized load: {missing[:10]}")
  if unexpected:
    raise RuntimeError(f"unexpected keys after quantized load: {unexpected[:10]}")


def load_transformer(root: str, config, device, dtype, transformer_config=None, *, allow_cpu_bnb: bool = False):
  """Build the transformer without ever holding a full-precision copy in RAM.

  The upstream loader builds the 9.3B model in float32 on the CPU (~37 GB)
  before swapping in the quantized layers; here parameters start on the meta
  device and the checkpoint tensors are assigned in place.

  ``allow_cpu_bnb`` lets 4-bit weights stage in CPU RAM when a GPU memory
  manager will move their blocks onto CUDA before running them.
  """
  import torch
  from accelerate import init_empty_weights
  from ideogram4 import pipeline_ideogram4_6 as P
  from ideogram4 import quantized_loading as Q
  from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer

  state_dict = P._load_indexed_or_single_state_dict(root, config.conditional_index_filename)
  state_dict = P._fuse_diffusers_attention_keys(state_dict)
  with init_empty_weights():  # parameters on meta, buffers (the rotary table) real
    model = Ideogram4_6Transformer(transformer_config or Ideogram4_6Config())
  inv_freq = model.rotary_emb.inv_freq.detach().clone()
  if Q.is_bnb4bit_state_dict(state_dict):
    if device.type != "cuda" and not (allow_cpu_bnb or _ALLOW_CPU_BNB):
      raise RuntimeError("The nf4 weights need an NVIDIA (CUDA) or AMD (ROCm) GPU.")
    with torch.device("meta"):
      Q.swap_linears_to_bnb4bit(model, state_dict, compute_dtype=dtype)
    _load_bnb4bit(model, state_dict, device, dtype)
  elif Q.is_fp8_state_dict(state_dict):
    with torch.device("meta"):
      Q.swap_linears_to_fp8(model, state_dict, compute_dtype=dtype)
    Q.load_fp8_state_dict(model, state_dict, device=device, dtype=dtype, assign=True)
  else:
    for key in list(state_dict):
      if state_dict[key].is_floating_point():
        state_dict[key] = state_dict[key].to(dtype)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.to(device)
  state_dict.clear()
  # Casting rounds the rotary table, and image positions start at 65536: keep float32.
  model.rotary_emb.inv_freq = inv_freq.to(device)
  _no_meta(model, "transformer")
  model.requires_grad_(False)
  return model.eval()


def load_text_encoder(root: str, config, device, dtype):
  import torch
  from accelerate import init_empty_weights
  from ideogram4 import pipeline_ideogram4_6 as P
  from ideogram4 import quantized_loading as Q
  from transformers import AutoConfig, AutoModel, AutoTokenizer

  tokenizer = AutoTokenizer.from_pretrained(root, subfolder=config.tokenizer_subfolder)
  sub = config.text_encoder_subfolder
  with open(os.path.join(root, sub, "config.json"), encoding="utf-8") as f:
    cfg_data = json.load(f)
  if cfg_data.get(Q.FP8_TEXT_ENCODER_CONFIG_FLAG):
    te_config = AutoConfig.from_pretrained(root, subfolder=sub)
    with init_empty_weights():
      model = AutoModel.from_config(te_config)
    state_dict = P._load_subfolder_state_dict(root, sub, "model")
    with torch.device("meta"):
      Q.swap_linears_to_fp8(model, state_dict, compute_dtype=dtype)
    Q.load_fp8_state_dict(model, state_dict, device=device, dtype=dtype, assign=True, strict=False)
    state_dict.clear()
  else:
    # bitsandbytes 4-bit or plain bf16: transformers loads shard by shard,
    # straight onto the device.
    model = AutoModel.from_pretrained(
      root, subfolder=sub, dtype=dtype, device_map={"": str(device)}, use_kernels=False
    )
  _no_meta(model, "text encoder")
  model.requires_grad_(False)
  return tokenizer, model.eval()


# --------------------------------------------------------------------------- #
# GPU memory manager
# --------------------------------------------------------------------------- #


def _quant_state_tensors(tensor) -> list:
  qs = getattr(tensor, "quant_state", None)
  if qs is None:
    return []
  out = [t for t in (qs.absmax, qs.code, qs.offset) if t is not None]
  state2 = getattr(qs, "state2", None)
  if state2 is not None:
    out.extend(t for t in (state2.absmax, state2.code) if t is not None)
  return out


def _tensors_bytes(tensors) -> int:
  total = 0
  for t in tensors:
    total += t.numel() * t.element_size()
    for q in _quant_state_tensors(t):
      total += q.numel() * q.element_size()
  return total


def _move(value, device):
  import torch

  if isinstance(value, torch.Tensor):
    return value.to(device)
  if isinstance(value, tuple):
    return tuple(_move(v, device) for v in value)
  if isinstance(value, list):
    return [_move(v, device) for v in value]
  if type(value) is dict:
    return {k: _move(v, device) for k, v in value.items()}
  if isinstance(value, dict):  # ModelOutput and other dict subclasses: keep the type
    for k in list(value.keys()):
      value[k] = _move(value[k], device)
  return value


class Unit:
  """Part of a component that moves between RAM and the GPU as one piece.

  kind: "rest" (always on the GPU while its component runs), "block" (a
  transformer layer: on the GPU if it fits, else copied in for its forward
  pass), "io" (an embedding table or LM head: on the GPU if it fits, else run
  on the CPU), "direct" (tensors held by a container module itself).
  """

  __slots__ = ("module", "kind", "mode")

  def __init__(self, module, kind: str) -> None:
    self.module = module
    self.kind = kind
    self.mode = "resident"

  def tensors(self):
    if self.kind == "direct":
      return [t for t in [*self.module._parameters.values(), *self.module._buffers.values()] if t is not None]
    return [*self.module.parameters(), *self.module.buffers()]

  def nbytes(self) -> int:
    return _tensors_bytes(self.tensors())

  def on(self, device_type: str) -> bool:
    ts = self.tensors()
    return bool(ts) and ts[0].device.type == device_type

  def move(self, device) -> None:
    import torch

    target = torch.device(device)
    ts = self.tensors()
    if ts and all(
      t.device.type == target.type
      and (target.index is None or t.device.index == target.index)
      and all(
        q.device.type == target.type and (target.index is None or q.device.index == target.index)
        for q in _quant_state_tensors(t)
      )
      for t in ts
    ):
      return
    if self.kind != "direct":
      self.module.to(target)
      return
    m = self.module
    for name, p in m._parameters.items():
      if p is not None:
        if getattr(p, "quant_state", None) is not None:
          p.quant_state.to(target)
        p.data = p.data.to(target)
    for name, b in m._buffers.items():
      if b is not None:
        m._buffers[name] = b.to(target)


class Component:
  def __init__(self, manager: "MemoryManager", name: str, root, *, blocks: bool = True) -> None:
    self.manager = manager
    self.name = name
    self.root = root
    self.find_blocks = blocks
    self.extra_io: list = []
    self.units: list[Unit] = []
    self.by_module: dict[int, Unit] = {}
    self.hooked: set[int] = set()
    self.handles: list = []
    self.dirty = True
    self.last_used = 0
    self.note = ""

  def add_io(self, module) -> None:
    self.extra_io.append(module)
    self.dirty = True

  def partition(self) -> None:
    """Split the component into units, and hook the modules work enters through."""
    import torch.nn as nn

    blocks: list = []
    ios: list = list(self.extra_io)

    def find(m) -> None:
      # Put language layers ahead of vision blocks so language generation
      # keeps its hot decoder layers resident on the GPU when VRAM is tight.
      children = sorted(m.named_children(), key=lambda item: item[0] == "visual")
      for _name, child in children:
        if self.find_blocks and isinstance(child, nn.ModuleList) and len(child) >= 4:
          blocks.extend(child)
        elif isinstance(child, nn.Embedding) and child.weight.numel() * child.weight.element_size() >= _IO_MIN_BYTES:
          ios.append(child)
        else:
          find(child)

    find(self.root)
    special = {id(m) for m in blocks + ios}
    rest: list = []
    direct: list = []
    glue: list = []

    def visit(m) -> bool:
      if id(m) in special:
        return True
      kids = list(m.children())
      flags = [visit(c) for c in kids]
      if not any(flags):
        return False
      glue.append(m)
      rest.extend(c for c, f in zip(kids, flags) if not f)
      if any(t is not None for t in [*m._parameters.values(), *m._buffers.values()]):
        direct.append(m)
      return True

    if not visit(self.root):
      rest = [self.root]
    self.units = (
      [Unit(m, "direct") for m in direct]
      + [Unit(m, "rest") for m in rest]
      + [Unit(m, "block") for m in blocks]
      + [Unit(m, "io") for m in ios]
    )
    self.by_module = {id(u.module): u for u in self.units if u.kind != "direct"}

    def callables(m) -> list:
      # A ModuleList is never called itself: its items are.
      if isinstance(m, (nn.ModuleList, nn.ModuleDict)):
        return [x for c in m.children() for x in callables(c)]
      return [m]

    # Pipelines call submodules directly (autoencoder.decoder, embed_tokens,
    # each decoder layer), so hook the root, the containers above every unit,
    # every unit, and the children of the "rest" units.
    entry = [self.root, *glue]
    for u in self.units:
      if u.kind != "direct":
        entry.extend(callables(u.module))
      if u.kind == "rest":
        for child in u.module.children():
          entry.extend(callables(child))
    for m in entry:
      if id(m) not in self.hooked:
        self.hooked.add(id(m))
        self.handles.append(m.register_forward_pre_hook(self._pre, with_kwargs=True))
        self.handles.append(m.register_forward_hook(self._post))
    self.dirty = False

  # The hooks: make this component the active one, then stream or redirect.
  def _pre(self, module, args, kwargs):
    self.manager.ensure(self)
    unit = self.by_module.get(id(module))
    if unit is None:
      return None
    if unit.mode == "stream":
      unit.move(self.manager.device)
    elif unit.mode == "cpu":
      return _move(args, "cpu"), _move(kwargs, "cpu")
    return None

  def _post(self, module, args, output):
    unit = self.by_module.get(id(module))
    if unit is None:
      return None
    if unit.mode == "stream":
      unit.move("cpu")
    elif unit.mode == "cpu":
      return _move(output, self.manager.device)
    return None

  def total_bytes(self) -> int:
    return sum(u.nbytes() for u in self.units)

  def gpu_bytes(self) -> int:
    t = self.manager.device.type
    return sum(u.nbytes() for u in self.units if u.on(t))

  def to_cpu(self) -> None:
    for u in self.units:
      u.move("cpu")
      u.mode = "resident"

  def place(self, budget: int) -> str:
    """Put as much of this component on the GPU as `budget` bytes allow."""
    left = budget
    for u in self.units:
      if u.kind in ("rest", "direct"):
        u.mode = "resident"
        left -= u.nbytes()
    blocks = [u for u in self.units if u.kind == "block"]
    # When not every block fits, keep room for the largest streamed block.
    if blocks and sum(u.nbytes() for u in blocks) > left:
      left -= max(u.nbytes() for u in blocks)
    streamed = cpu = 0
    for kind in ("block", "io"):
      for u in self.units:
        if u.kind != kind:
          continue
        size = u.nbytes()
        if size <= left:
          u.mode = "resident"
          left -= size
        elif kind == "block":
          u.mode = "stream"
          streamed += size
        else:
          u.mode = "cpu"
          cpu += size
    for u in self.units:  # free memory first, then fill it
      if u.mode != "resident":
        u.move("cpu")
    for u in self.units:
      if u.mode == "resident":
        u.move(self.manager.device)
    parts = []
    if streamed:
      parts.append(f"{gib(streamed)} streamed per pass")
    if cpu:
      parts.append(f"{gib(cpu)} run on the CPU")
    return ", ".join(parts)

  def remove_hooks(self) -> None:
    for h in self.handles:
      h.remove()
    self.handles.clear()
    self.hooked.clear()


class MemoryManager:
  """Keeps one component at a time on the GPU when they do not all fit.

  A component is moved in when its first module runs (via forward hooks).
  Others stay on the GPU while there is room and are moved to RAM, least
  recently used first, only when it is needed. A component bigger than the
  free memory keeps as many layers on the GPU as fit and copies the rest in
  for each pass. `low` keeps only one component on the GPU at a time and
  streams every layer, for the least VRAM.
  """

  def __init__(self, device, *, low: bool = False) -> None:
    self.device = device
    self.low = low
    self.components: list[Component] = []
    self.active: Component | None = None
    self.tick = 0
    self.size = (1024, 1024)
    self.ref_tokens = 0
    self.magic_refs = False

  def add(self, name: str, root, *, blocks: bool = True) -> Component:
    comp = Component(self, name, root, blocks=blocks)
    comp.partition()
    self.components.append(comp)
    return comp

  def get(self, name: str) -> Component:
    return next(c for c in self.components if c.name == name)

  def hint(self, width: int | None, height: int | None, ref_tokens: int = 0, magic_refs: bool = False) -> None:
    new_size = (width or 1024, height or 1024)
    if new_size != self.size or ref_tokens != self.ref_tokens or magic_refs != self.magic_refs:
      self.size = new_size
      self.ref_tokens = ref_tokens
      self.magic_refs = magic_refs
      self.active = None

  def reserve(self, name: str) -> int:
    """Room to leave for activations while a component runs."""
    w, h = self.size
    if name == "transformer":
      tokens = w * h // 256 + 2048 + self.ref_tokens
      return GIB + tokens * 128 * 1024
    if name == "vae":
      return GIB // 2 + max(w * h, self.ref_tokens * 1024) * 1280
    return int(1.5 * GIB) + (GIB if self.magic_refs else 0)

  def free(self) -> int:
    import torch

    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info(self.device)[0]

  def ensure(self, comp: Component) -> None:
    if self.active is comp and not comp.dirty:
      return
    self.switch(comp)

  def switch(self, comp: Component) -> None:
    if comp.dirty:
      comp.partition()
    self.tick += 1
    comp.last_used = self.tick
    need = comp.total_bytes()
    reserve = self.reserve(comp.name)
    avail = self.free() + comp.gpu_bytes()
    for other in sorted(self.components, key=lambda c: c.last_used):
      if other is comp or (not self.low and avail - reserve >= need):
        continue
      if other.gpu_bytes():
        other.to_cpu()
        avail = self.free() + comp.gpu_bytes()
    budget = 0 if self.low else avail - reserve
    note = comp.place(budget)
    self.active = comp
    if note and note != comp.note:
      log(f"Memory: the {comp.name} part does not fit in the free GPU memory; {note}.")
    comp.note = note

  def evict_all(self) -> None:
    for c in self.components:
      c.to_cpu()
    self.active = None
    self.free()

  def invalidate(self) -> None:
    self.active = None
    for c in self.components:
      c.dirty = True

  def close(self) -> None:
    for c in self.components:
      c.remove_hooks()
    self.components.clear()
    self.active = None


# --------------------------------------------------------------------------- #
# Ideogram 4.6 dev adapter
# --------------------------------------------------------------------------- #


class Ideogram46:
  def __init__(self) -> None:
    import torch  # noqa: F401  (fail early if the runtime is broken)

    self.pipe = None
    self.pipe_key: tuple | None = None
    self.root: str | None = None
    self.memory: MemoryManager | None = None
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
      "vram_gb": [],
      "rocm": bool(getattr(torch.version, "hip", None)),
    }
    try:
      import psutil

      info["ram_gb"] = round(psutil.virtual_memory().total / GIB)
    except Exception:
      pass
    if info["cuda"]:
      for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info["gpus"].append(f"{props.name} ({props.total_memory / GIB:.0f} GB)")
        info["vram_gb"].append(round(props.total_memory / GIB, 1))
    try:
      import ideogram4  # noqa: F401

      info["package"] = "ideogram-4-6"
    except Exception as error:  # pragma: no cover - reported to the UI
      info["package_error"] = str(error)
    return info

  # ---- model -------------------------------------------------------------- #

  def unload(self) -> None:
    was_loaded = self.pipe is not None
    if self.memory is not None:
      self.memory.close()
    self.memory = None
    self.pipe = None
    self.pipe_key = None
    self.local_magic = None
    gc.collect()
    try:
      import torch

      if torch.cuda.is_available():
        torch.cuda.empty_cache()
      if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    except Exception:
      pass
    if was_loaded:
      emit("unloaded")

  def load(self, repo: str, device: str, memory: str = "auto"):
    import torch
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
    from ideogram4.pipeline_ideogram4_6 import _load_autoencoder

    device = self.pick_device(device)
    memory = memory if memory in ("auto", "gpu", "low") else "auto"
    key = (repo, device, memory)
    if self.pipe is not None and self.pipe_key == key:
      return self.pipe
    self.unload()
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
      raise RuntimeError(
        "PyTorch does not see a CUDA or ROCm GPU on this machine "
        f"(installed torch {torch.__version__}). Check your GPU drivers and try "
        "Reinstall engine in Setup, or pick Device: cpu with bf16/fp8."
      )
    if dev.type == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
      raise RuntimeError("Apple Silicon GPU (MPS) is not available on this machine.")
    if repo.endswith("-nf4") and dev.type != "cuda":
      raise RuntimeError(
        "The nf4 weights need an NVIDIA (CUDA) or AMD (ROCm) GPU "
        f"(PyTorch {torch.__version__} did not find one). Pick the bf16 or fp8 variant, "
        "or if you have an NVIDIA/AMD GPU, update your drivers and reinstall the engine in Setup."
      )
    config = Ideogram4_6PipelineConfig()
    root = local_snapshot(repo)
    missing = missing_files(root, config)
    if missing:
      raise RuntimeError(
        f"The download of {repo} is incomplete: {len(missing)} file(s) missing, for example "
        f"{missing[0]}. Click Download again in Setup; it resumes where it stopped."
      )
    config.weights_repo = root
    if dev.type == "cuda" and dev.index is None:
      dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    managed = dev.type == "cuda" and memory != "gpu"
    status(f"Loading {repo} on {device} (the first load can take a few minutes)...")
    started = time.time()

    def fits(path: str) -> bool:
      if not managed:
        return True
      if memory == "low":
        return False
      gc.collect()
      torch.cuda.empty_cache()
      free = torch.cuda.mem_get_info(dev)[0]
      return folder_bytes(os.path.join(root, path)) + GIB < free

    def load_component(path: str, loader):
      target = dev if fits(path) else torch.device("cpu")
      try:
        return loader(target)
      except torch.cuda.OutOfMemoryError:
        if not managed or target.type != "cuda":
          raise
        gc.collect()
        torch.cuda.empty_cache()
        return loader(torch.device("cpu"))

    tokenizer = text_encoder = transformer = autoencoder = None
    try:
      status("Loading the text encoder...")
      tokenizer, text_encoder = load_component(
        config.text_encoder_subfolder,
        lambda d: load_text_encoder(root, config, d, dtype),
      )
      status("Loading the image transformer...")
      transformer = load_component(
        os.path.dirname(config.conditional_index_filename),
        lambda d: load_transformer(root, config, d, dtype, _TRANSFORMER_CONFIG, allow_cpu_bnb=managed),
      )
      autoencoder = load_component(
        os.path.dirname(config.autoencoder_filename),
        lambda d: _load_autoencoder(os.path.join(root, config.autoencoder_filename), d, dtype),
      )
      pipe = Ideogram4_6Pipeline(
        conditional_transformer=transformer,
        text_encoder=text_encoder,
        text_tokenizer=tokenizer,
        autoencoder=autoencoder,
        config=config,
        device=dev,
        dtype=dtype,
      )
    except torch.cuda.OutOfMemoryError as error:
      tokenizer = text_encoder = transformer = autoencoder = None
      self.unload()
      raise RuntimeError(
        "Out of GPU memory while loading. Set GPU memory to 'Lowest VRAM' in Advanced, "
        "or close other programs that use the GPU."
      ) from error
    except Exception:
      tokenizer = text_encoder = transformer = autoencoder = None
      self.unload()
      raise

    if managed:
      self.memory = MemoryManager(dev, low=memory == "low")
      self.memory.add("text", pipe.text_encoder)
      self.memory.add("transformer", pipe.conditional_transformer)
      self.memory.add("vae", pipe.autoencoder, blocks=False)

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
    self.root = root
    gc.collect()
    msg = f"Model loaded in {time.time() - started:.0f}s"
    if dev.type == "cuda":
      torch.cuda.empty_cache()
      msg += f"; GPU memory in use {gib(torch.cuda.memory_allocated(dev))}"
      msg += {
        "auto": " (managed: parts move between RAM and GPU as needed)",
        "low": " (lowest VRAM: one part on the GPU at a time)",
        "gpu": " (everything kept on the GPU)",
      }[memory]
    log(msg)
    emit("loaded", repo=repo, device=device)
    return pipe

  # ---- magic prompt ------------------------------------------------------- #

  @staticmethod
  def _manage_hooked_lora(text_encoder, hooked_lora, lora_dir: str) -> None:
    """Move HookedLora's weights onto each target module as non-persistent buffers
    so MemoryManager tracks, streams, and evicts them with their blocks."""
    import torch.nn.functional as F
    from ideogram4.lora_magic_prompt import ADAPTER_KEY_PREFIX, ADAPTER_WEIGHTS_FILENAME
    from safetensors.torch import load_file

    for handle in hooked_lora.handles:
      handle.remove()
    hooked_lora.handles.clear()

    pairs: dict[str, dict] = {}
    weights = load_file(os.path.join(lora_dir, ADAPTER_WEIGHTS_FILENAME))
    for key, tensor in weights.items():
      if not key.startswith(ADAPTER_KEY_PREFIX):
        continue
      path, part, _ = key[len(ADAPTER_KEY_PREFIX):].rsplit(".", 2)
      pairs.setdefault(path, {})[part] = tensor

    def hook(module, args, output):
      if not hooked_lora.enabled:
        return None
      lora_a = module._rmg_lora_a
      lora_b = module._rmg_lora_b
      delta = F.linear(F.linear(args[0].to(lora_a.dtype), lora_a), lora_b) * hooked_lora.scale
      return (output.to(lora_a.dtype) + delta).to(output.dtype)

    for path, pair in pairs.items():
      module = text_encoder.get_submodule(path)
      dev = module.weight.device
      module.register_buffer("_rmg_lora_a", pair["lora_A"].to(device=dev), persistent=False)
      module.register_buffer("_rmg_lora_b", pair["lora_B"].to(device=dev), persistent=False)
      hooked_lora.handles.append(module.register_forward_hook(hook))

  @staticmethod
  def _cast_peft_lora(text_encoder, dtype) -> None:
    import torch

    # PEFT upcasts the bf16 adapter to float32; bf16 halves its 3.4 GB.
    for name, module in text_encoder.named_modules():
      if ".lora_" in f".{name}":
        for p in module.parameters(recurse=False):
          if p.dtype == torch.float32:
            p.data = p.data.to(dtype)

  def _attach_local_magic(self, pipe):
    from ideogram4 import Qwen3VlLoraMagicPrompt

    lora_dir = os.path.join(self.root, "magic_prompt_lora")
    for name in ("adapter_config.json", "adapter_model.safetensors", "lm_head.safetensors", "system_prompts.json"):
      if not os.path.isfile(os.path.join(lora_dir, name)):
        raise RuntimeError(
          f"The magic-prompt LoRA is not fully downloaded (magic_prompt_lora/{name} is missing). "
          "Click Download again in Setup, or turn the magic prompt off."
        )
    mm = self.memory
    if mm is None:
      magic = Qwen3VlLoraMagicPrompt(pipe.text_encoder, lora_dir)
      if getattr(magic, "_hooked_lora", None) is None:
        self._cast_peft_lora(pipe.text_encoder, pipe.dtype)
      return magic
    text = mm.get("text")
    # Build in RAM with MemoryManager's hooks temporarily removed: HookedLora
    # (used for FP8 encoders) rejects modules that already have forward hooks,
    # and building on CPU keeps the adapter and LM head from overflowing a small GPU.
    mm.evict_all()
    text.remove_hooks()
    try:
      magic = Qwen3VlLoraMagicPrompt(pipe.text_encoder, lora_dir)
      if getattr(magic, "_hooked_lora", None) is not None:
        self._manage_hooked_lora(pipe.text_encoder, magic._hooked_lora, lora_dir)
      else:
        self._cast_peft_lora(pipe.text_encoder, pipe.dtype)
    except Exception:
      mm.invalidate()
      raise
    generator = magic.model
    base = getattr(getattr(generator, "base_model", None), "model", generator)
    lm_head = getattr(base, "lm_head", None)
    if lm_head is not None:
      text.add_io(lm_head)
    magic.device = mm.device
    mm.invalidate()
    return magic

  def magic(self, req: dict, seed: int, *, has_references: bool = False):
    from ideogram4 import (
      MAGIC_PROMPTS,
      Qwen3VlLoraServerMagicPrompt,
    )

    magic = req.get("magic") or {}
    mode = magic.get("mode", "off")
    repo = req["repo"]
    if mode == "local":
      pipe = self.load(repo, req.get("device", "auto"), req.get("memory", "auto"))
      if self.local_magic is None:
        status("Attaching the magic-prompt LoRA to the text encoder...")
        self.local_magic = self._attach_local_magic(pipe)
      self.local_magic.seed = seed
      if self.memory is not None:
        self.memory.hint(req.get("width"), req.get("height"), magic_refs=has_references)
        self.memory.ensure(self.memory.get("text"))
      return self.local_magic, "qwen3-vl-lora (local)"
    if mode == "server":
      url = (magic.get("server_url") or "").strip()
      if not url:
        raise RuntimeError("Enter the magic-prompt server URL (for example http://localhost:8000/v1).")
      lora_dir = os.path.join(local_snapshot(repo), "magic_prompt_lora")
      return (
        Qwen3VlLoraServerMagicPrompt(
          url,
          lora_dir,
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

    magic, label = self.magic(req, seed, has_references=bool(references))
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
    from ideogram4.pipeline_ideogram4_6 import _snap_reference_size

    references = self.open_references(req.get("references") or [])
    width, height = req.get("width"), req.get("height")
    if references and req.get("match_reference", True):
      width = height = None
    config = Ideogram4_6PipelineConfig()
    out_w, out_h = check_sizes([references], height=height, width=width, config=config)
    ref_tokens = 0
    for ref in references:
      rw, rh = _snap_reference_size(config, ref.size)
      ref_tokens += (rw // 32) * (rh // 32)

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
      pipe = self.load(req["repo"], req.get("device", "auto"), req.get("memory", "auto"))
      if self.memory is not None:
        self.memory.hint(out_w, out_h, ref_tokens)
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


def friendly_error(error: Exception) -> str:
  text = str(error) or error.__class__.__name__
  name = error.__class__.__name__
  if name == "OutOfMemoryError" or "out of memory" in text.lower():
    return (
      "Out of GPU memory. Try a smaller image size, or set GPU memory to 'Lowest VRAM' "
      "in Advanced. Details: " + text.splitlines()[0]
    )
  return text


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
        adapter(req["backend"]).load(req["repo"], req.get("device", "auto"), req.get("memory", "auto"))
      elif cmd == "enhance":
        adapter(req["backend"]).enhance(req)
      elif cmd == "generate":
        adapter(req["backend"]).generate(req)
      else:
        raise RuntimeError(f"unknown command {cmd!r}")
      emit("done", job=job)
    except Exception as error:
      traceback.print_exc()
      is_oom = error.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()
      for a in adapters.values():
        mm = getattr(a, "memory", None)
        if mm is not None:
          try:
            if is_oom:
              mm.evict_all()
            else:
              mm.invalidate()
          except Exception:
            pass
      emit("error", job=job, message=friendly_error(error))
      gc.collect()
      try:
        import torch

        if torch.cuda.is_available():
          torch.cuda.empty_cache()
      except Exception:
        pass


if __name__ == "__main__":
  random.seed()
  main()
