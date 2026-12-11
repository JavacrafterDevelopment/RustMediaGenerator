"""Tests for the worker's loading and GPU memory manager, on the CPU with tiny models.

No GPU and no network: a tiny stand-in for an Ideogram 4.6 repo is written into
a temporary Hugging Face cache. The memory manager is tested with a fake GPU
that only records where each part would be.

  uv venv && uv pip install --torch-backend cpu torch pytest "ideogram-4-6 @ <url>"
  HF_HUB_OFFLINE=1 python -m pytest python/tests
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import worker as W  # noqa: E402

from ideogram4 import pipeline_ideogram4_6 as P  # noqa: E402
from ideogram4 import quantized_loading as Q  # noqa: E402
from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams  # noqa: E402
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer  # noqa: E402

TINY = Ideogram4_6Config(
  emb_dim=64, num_layers=4, num_heads=2, intermediate_size=128, adanln_dim=16,
  llm_features_dim=32 * 13, mrope_section=(8, 4, 4),
)
CFG = P.Ideogram4_6PipelineConfig()
BF16 = torch.bfloat16
CPU = torch.device("cpu")
REPO = "test/ideogram-tiny"


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
  events = []
  monkeypatch.setattr(W, "emit", lambda event, **f: events.append((event, f)))
  return events


def transformer_inputs():
  g = torch.Generator().manual_seed(1)
  n = 20
  return dict(
    llm_features=torch.randn(1, n, 32 * 13, generator=g), x=torch.randn(1, n, 128, generator=g),
    ref_latents=torch.zeros(1, n, 512), t=torch.tensor([0.5]),
    position_ids=torch.randint(0, 50, (1, n, 3), generator=g),
    segment_ids=torch.zeros(1, n, dtype=torch.long), indicator=torch.tensor([[3] * 8 + [2] * 12]),
  )


def run(model):
  with torch.no_grad():
    return model(**transformer_inputs())


def save_transformer(sd, root):
  path = os.path.join(root, CFG.conditional_index_filename.removesuffix(".index.json"))
  os.makedirs(os.path.dirname(path), exist_ok=True)
  save_file({k: v.contiguous() for k, v in sd.items()}, path)


@pytest.fixture
def reference():
  torch.manual_seed(0)
  return Ideogram4_6Transformer(TINY).eval()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def test_bf16_transformer_matches_upstream(tmp_path, reference):
  save_transformer({k: v.to(BF16) for k, v in reference.state_dict().items()}, tmp_path)
  sd = P._load_indexed_or_single_state_dict(str(tmp_path), CFG.conditional_index_filename)
  upstream = P._build_transformer(TINY, sd, CPU, BF16)
  mine = W.load_transformer(str(tmp_path), CFG, CPU, BF16, TINY)
  assert torch.equal(run(upstream), run(mine))
  assert mine.rotary_emb.inv_freq.dtype == torch.float32


def test_fp8_transformer_matches_upstream(tmp_path, reference):
  sd = {}
  for name, m in reference.named_modules():
    if isinstance(m, nn.Linear) and name.startswith("layers."):
      sd[name + ".weight"], sd[name + ".weight_scale"] = Q.quantize_weight_to_fp8(m.weight)
      if m.bias is not None:
        sd[name + ".bias"] = m.bias.detach().to(BF16)
  for k, v in reference.state_dict().items():
    sd.setdefault(k, v.to(BF16))
  save_transformer(sd, tmp_path)
  sd = P._load_indexed_or_single_state_dict(str(tmp_path), CFG.conditional_index_filename)
  upstream = P._build_transformer(TINY, sd, CPU, BF16)
  mine = W.load_transformer(str(tmp_path), CFG, CPU, BF16, TINY)
  assert torch.equal(run(upstream), run(mine))


def test_nf4_transformer_matches_upstream(tmp_path, reference, monkeypatch):
  import bitsandbytes as bnb

  monkeypatch.setattr(W, "_ALLOW_CPU_BNB", True)
  q = Ideogram4_6Transformer(TINY).eval()
  names = [n for n, m in q.named_modules() if isinstance(m, nn.Linear) and n.startswith("layers.") and "adaln" not in n]
  Q.swap_linears_to_bnb4bit(q, {f"{n}.weight.quant_state.bitsandbytes__nf4": 0 for n in names}, compute_dtype=BF16)
  for n in names:
    src, dst = reference.get_submodule(n), q.get_submodule(n)
    dst.weight = bnb.nn.Params4bit(src.weight.detach().to(BF16).clone(), requires_grad=False, quant_type="nf4")
    if src.bias is not None:
      dst.bias = nn.Parameter(src.bias.detach().to(BF16).clone(), requires_grad=False)
  for name, p in reference.named_parameters():
    if not any(name.startswith(n + ".") for n in names):
      q.get_parameter(name).data = p.detach().to(BF16).clone()
  q = q.to("cpu")  # quantizes the 4-bit weights
  save_transformer(q.state_dict(), tmp_path)
  sd = P._load_indexed_or_single_state_dict(str(tmp_path), CFG.conditional_index_filename)
  upstream = Ideogram4_6Transformer(TINY)
  inv = upstream.rotary_emb.inv_freq.clone()
  Q.swap_linears_to_bnb4bit(upstream, sd, compute_dtype=BF16)
  Q.load_bnb4bit_state_dict(upstream, sd, device=CPU, dtype=BF16)
  upstream.rotary_emb.inv_freq = inv
  mine = W.load_transformer(str(tmp_path), CFG, CPU, BF16, TINY)
  assert isinstance(mine.layers[0].attention.qkv, bnb.nn.Linear4bit)
  assert torch.equal(run(upstream.eval()), run(mine))


# --------------------------------------------------------------------------- #
# A tiny repo in a temporary Hugging Face cache
# --------------------------------------------------------------------------- #


def write_tokenizer(folder):
  from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

  os.makedirs(folder, exist_ok=True)
  tok = Tokenizer(models.BPE())
  tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
  tok.decoder = decoders.ByteLevel()
  trainer = trainers.BpeTrainer(
    vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
  )
  tok.train_from_iterator(["a cat in a hat user assistant"] * 20, trainer)
  tok.save(os.path.join(folder, "tokenizer.json"))
  with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
    json.dump({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
               "backend": "tokenizers", "bos_token": None, "unk_token": None}, f)


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
  from transformers import Qwen3VLConfig, Qwen3VLModel

  home = tmp_path_factory.mktemp("hf")
  folder = home / "hub" / ("models--" + REPO.replace("/", "--"))
  snap = folder / "snapshots" / "0123abcd"
  (folder / "refs").mkdir(parents=True)
  (folder / "refs" / "main").write_text("0123abcd")
  torch.manual_seed(0)
  te = Qwen3VLModel(Qwen3VLConfig(
    text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=36, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=16, vocab_size=400, max_position_embeddings=4096,
                     rope_parameters={"rope_type": "default", "rope_theta": 5000000,
                                      "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
    vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                       deepstack_visual_indexes=[0]),
  )).to(BF16)
  te.save_pretrained(snap / "text_encoder")
  write_tokenizer(snap / "tokenizer")
  sd = {k: v.to(BF16).contiguous() for k, v in Ideogram4_6Transformer(TINY).state_dict().items()}
  keys = sorted(sd)
  (snap / "transformer").mkdir()
  weight_map = {}
  for i, part in enumerate((keys[: len(keys) // 2], keys[len(keys) // 2:]), 1):
    name = f"diffusion_pytorch_model-0000{i}-of-00002.safetensors"
    save_file({k: sd[k] for k in part}, snap / "transformer" / name)
    weight_map.update({k: name for k in part})
  (snap / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
    json.dumps({"metadata": {}, "weight_map": weight_map}))
  (snap / "vae").mkdir()
  (snap / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")  # the loader is patched below
  return home


@pytest.fixture
def adapter(hub, monkeypatch):
  monkeypatch.setenv("HF_HOME", str(hub))
  monkeypatch.setenv("HF_HUB_CACHE", str(hub / "hub"))
  monkeypatch.setenv("HF_HUB_OFFLINE", "1")
  import huggingface_hub.constants as C

  monkeypatch.setattr(C, "HF_HUB_CACHE", str(hub / "hub"))
  monkeypatch.setattr(C, "HF_HUB_OFFLINE", True)

  def tiny_vae(path, device, dtype):
    torch.manual_seed(0)
    params = AutoEncoderParams(ch=32, ch_mult=[1, 1, 1, 1], num_res_blocks=1)
    return AutoEncoder(params).to(device=device, dtype=dtype).eval()

  monkeypatch.setattr(P, "_load_autoencoder", tiny_vae)
  monkeypatch.setattr(W, "_TRANSFORMER_CONFIG", TINY)
  a = W.Ideogram46()
  yield a
  a.unload()


def test_tokenizer_by_repo_id_fails_offline_but_local_folder_works(adapter):
  """The v0.0.1 bug: transformers looks for tokenizer/config.json, which the repo
  does not have; offline it cannot tell that from a missing download."""
  from transformers import AutoTokenizer

  with pytest.raises(OSError):
    AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
  assert AutoTokenizer.from_pretrained(W.local_snapshot(REPO), subfolder="tokenizer")


def test_no_hub_kernels_offline(adapter, monkeypatch):
  """The v0.0.2 bug: on a GPU, transformers swapped SiLU for a kernel from the
  kernels-community/activation repo while loading, which fails offline."""
  import transformers.modeling_utils as MU
  from transformers.integrations.hub_kernels import _kernels_enabled

  assert os.environ["USE_HUB_KERNELS"] == "0" and not _kernels_enabled()

  def kernelize(*args, **kwargs):
    raise AssertionError("tried to load Hub kernels")

  monkeypatch.setattr(MU, "kernelize", kernelize)
  monkeypatch.setenv("USE_HUB_KERNELS", "1")  # loading passes use_kernels=False too
  _, model = W.load_text_encoder(W.local_snapshot(REPO), CFG, CPU, BF16)
  assert not model.use_kernels


def test_generate_end_to_end(adapter, tmp_path, quiet):
  req = {"repo": REPO, "device": "cpu", "prompt": "a cat in a hat", "width": 256, "height": 256,
         "count": 1, "seed": 3, "sampler": {"steps": 2}, "output_dir": str(tmp_path), "magic": {"mode": "off"}}
  adapter.generate(req)
  images = [f for e, f in quiet if e == "image"]
  assert images and os.path.isfile(images[0]["path"]) and images[0]["width"] == 256


def test_clear_errors_for_missing_and_partial_downloads(adapter):
  with pytest.raises(RuntimeError, match="not in your Hugging Face cache"):
    adapter.load("test/not-downloaded", "cpu")
  snap = W.local_snapshot(REPO)
  shard = os.path.join(snap, "transformer", "diffusion_pytorch_model-00002-of-00002.safetensors")
  os.rename(shard, shard + ".part")
  try:
    with pytest.raises(RuntimeError, match="incomplete"):
      adapter.load(REPO, "cpu")
  finally:
    os.rename(shard + ".part", shard)


# --------------------------------------------------------------------------- #
# Memory manager, with a fake GPU
# --------------------------------------------------------------------------- #


class FakeGpu:
  type = "fake"


@pytest.fixture
def fake_gpu(monkeypatch):
  where: dict = {}
  moves: list = []
  capacity = [0]

  def move(self, device):
    where[id(self.module), self.kind] = isinstance(device, FakeGpu)
    moves.append((self.kind, isinstance(device, FakeGpu)))

  monkeypatch.setattr(W.Unit, "move", move)
  monkeypatch.setattr(W.Unit, "on", lambda self, t: t == "fake" and where.get((id(self.module), self.kind), False))
  monkeypatch.setattr(W, "_move", lambda value, device: value)
  monkeypatch.setattr(
    W.MemoryManager, "free",
    lambda self: capacity[0] - sum(u.nbytes() for c in self.components for u in c.units if u.on("fake")),
  )
  mm = W.MemoryManager(FakeGpu())
  mm.reserve = lambda name: 0
  yield mm, capacity, moves
  mm.close()


class Block(nn.Module):
  def __init__(self, d):
    super().__init__()
    self.a, self.b = nn.Linear(d, d), nn.Linear(d, d)

  def forward(self, x):
    return x + self.b(torch.tanh(self.a(x)))


class Text(nn.Module):
  def __init__(self):
    super().__init__()
    self.embed = nn.Embedding(16384, 1024)  # 64 MB: may run on the CPU
    self.layers = nn.ModuleList([Block(1024) for _ in range(6)])
    self.norm = nn.LayerNorm(1024)

  def forward(self, ids):
    h = self.embed(ids)
    for layer in self.layers:
      h = layer(h)
    return self.norm(h)


def test_memory_manager_places_streams_and_evicts(fake_gpu, reference):
  mm, capacity, moves = fake_gpu
  torch.manual_seed(0)
  text, head = Text().eval(), nn.Linear(1024, 16384, bias=False).eval()
  ids = torch.randint(0, 16384, (1, 12))
  with torch.no_grad():
    want = head(text(ids))
  t = mm.add("text", text)
  tr = mm.add("transformer", reference)
  t.add_io(head)
  mb = 1 << 20

  def check():
    with torch.no_grad():
      assert torch.equal(head(text(ids)), want)
    return {(u.kind, u.mode) for u in t.units}

  capacity[0] = 10_000 * mb  # everything fits
  assert check() == {("rest", "resident"), ("block", "resident"), ("io", "resident")}
  run(reference)
  assert t.gpu_bytes() > 0 and tr.gpu_bytes() > 0, "no eviction needed"

  capacity[0] = t.total_bytes() - 80 * mb  # the blocks fit, the 64 MB tables do not
  mm.invalidate()
  run(reference)
  modes = check()
  assert ("io", "cpu") in modes and ("block", "resident") in modes
  assert tr.gpu_bytes() == 0, "the transformer was moved to RAM to make room"

  capacity[0] = 20 * mb  # stream the blocks: in before each forward, out after
  mm.invalidate()
  moves.clear()
  modes = check()
  streamed = [u for u in t.units if u.mode == "stream"]
  assert streamed and all(not u.on("fake") for u in streamed)
  assert sum(1 for kind, to_gpu in moves if kind == "block" and to_gpu) >= len(streamed)

  mm.low = True  # one part at a time
  capacity[0] = 10_000 * mb
  mm.invalidate()
  run(reference)
  check()
  assert tr.gpu_bytes() == 0


def test_managed_pipeline_matches_unmanaged(adapter, fake_gpu, monkeypatch):
  mm, capacity, _ = fake_gpu
  monkeypatch.setattr(W, "_IO_MIN_BYTES", 1)  # the tiny embedding table counts as big
  pipe = adapter.load(REPO, "cpu")

  def image():
    return np.asarray(pipe("a cat in a hat", height=256, width=256, num_steps=2, seed=5)[0])

  want = image()
  switched = []
  real_switch = W.MemoryManager.switch
  monkeypatch.setattr(W.MemoryManager, "switch", lambda self, c: (switched.append(c.name), real_switch(self, c)))
  mm.add("text", pipe.text_encoder)
  mm.add("transformer", pipe.conditional_transformer)
  mm.add("vae", pipe.autoencoder, blocks=False)
  capacity[0] = mm.get("text").total_bytes() // 2
  assert np.array_equal(want, image())
  assert switched == ["text", "transformer", "vae"]


def test_local_magic_adapter_is_bf16_and_lm_head_is_managed(adapter, fake_gpu, monkeypatch):
  import ideogram4
  from accelerate import init_empty_weights
  from peft import LoraConfig, get_peft_model
  from transformers import Qwen3VLForConditionalGeneration

  mm, capacity, _ = fake_gpu
  monkeypatch.setattr(W, "_IO_MIN_BYTES", 1)

  class Magic:  # the structure of Qwen3VlLoraMagicPrompt: shared encoder, own LM head, PEFT
    def __init__(self, text_encoder, lora_dir):
      self.lm_head = nn.Linear(32, 400, bias=False).to(BF16)
      with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(text_encoder.config)
      model.model, model.lm_head = text_encoder, self.lm_head
      self.model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
      self.device = CPU

  monkeypatch.setattr(ideogram4, "Qwen3VlLoraMagicPrompt", Magic)
  pipe = adapter.load(REPO, "cpu")
  lora = os.path.join(adapter.root, "magic_prompt_lora")
  os.makedirs(lora, exist_ok=True)
  for name in ("adapter_config.json", "adapter_model.safetensors", "lm_head.safetensors", "system_prompts.json"):
    open(os.path.join(lora, name), "a").close()
  mm.add("text", pipe.text_encoder)
  mm.add("transformer", pipe.conditional_transformer)
  adapter.memory = mm
  magic = adapter._attach_local_magic(pipe)
  assert {p.dtype for n, p in pipe.text_encoder.named_parameters() if "lora_" in n} == {BF16}
  assert isinstance(magic.device, FakeGpu)
  ids = torch.tensor([[5, 6, 7, 8]])
  capacity[0] = 10 ** 9
  mm.ensure(mm.get("text"))
  assert any(u.module is magic.lm_head for u in mm.get("text").units)
  with torch.no_grad():
    want = magic.model(input_ids=ids).logits
  capacity[0] = 200_000
  mm.invalidate()
  with torch.no_grad():
    assert torch.equal(want, magic.model(input_ids=ids).logits)
  assert ("io", "cpu") in {(u.kind, u.mode) for u in mm.get("text").units}
  adapter.memory = None


def _build_nf4_transformer_sd(reference):
  import bitsandbytes as bnb

  q = Ideogram4_6Transformer(TINY).eval()
  names = [n for n, m in q.named_modules() if isinstance(m, nn.Linear) and n.startswith("layers.") and "adaln" not in n]
  Q.swap_linears_to_bnb4bit(q, {f"{n}.weight.quant_state.bitsandbytes__nf4": 0 for n in names}, compute_dtype=BF16)
  for n in names:
    src, dst = reference.get_submodule(n), q.get_submodule(n)
    dst.weight = bnb.nn.Params4bit(src.weight.detach().to(BF16).clone(), requires_grad=False, quant_type="nf4")
    if src.bias is not None:
      dst.bias = nn.Parameter(src.bias.detach().to(BF16).clone(), requires_grad=False)
  for name, p in reference.named_parameters():
    if not any(name.startswith(n + ".") for n in names):
      q.get_parameter(name).data = p.detach().to(BF16).clone()
  return q.to("cpu").state_dict()


def test_nf4_cpu_staging_and_quant_state_bytes(tmp_path, reference):
  """Regression: managed CUDA loads stage the nf4 transformer on CPU when VRAM
  already holds the text encoder, and Unit.nbytes must include QuantState."""
  import bitsandbytes as bnb

  assert not W._ALLOW_CPU_BNB
  save_transformer(_build_nf4_transformer_sd(reference), tmp_path)

  # Direct CPU load without allow_cpu_bnb is still rejected.
  with pytest.raises(RuntimeError, match="NVIDIA \\(CUDA\\) or AMD \\(ROCm\\)"):
    W.load_transformer(str(tmp_path), CFG, CPU, BF16, TINY)

  # Managed CUDA staging on CPU succeeds and sets module.quant_state.
  mine = W.load_transformer(str(tmp_path), CFG, CPU, BF16, TINY, allow_cpu_bnb=True)
  qkv = mine.layers[0].attention.qkv
  assert isinstance(qkv, bnb.nn.Linear4bit)
  assert qkv.quant_state is qkv.weight.quant_state and qkv.quant_state is not None

  # Unit.nbytes must count quant_state tensors (absmax, code, nested state).
  unit = W.Unit(mine.layers[0], "block")
  raw_bytes = sum(t.numel() * t.element_size() for t in [*mine.layers[0].parameters(), *mine.layers[0].buffers()])
  qs_bytes = sum(q.numel() * q.element_size() for p in mine.layers[0].parameters() for q in W._quant_state_tensors(p))
  assert qs_bytes > 0
  assert unit.nbytes() == raw_bytes + qs_bytes


def test_managed_cuda_load_stages_nf4_transformer_and_handles_low_vram_and_oom(
  adapter, tmp_path, reference, monkeypatch
):
  """Reproduces the exact crash: loading an nf4 repo on CUDA when the transformer
  does not fit in remaining VRAM and must stage on CPU, plus memory='low' and OOM fallback."""
  import ideogram4

  # Write a complete nf4 stand-in repo into a local directory.
  repo = tmp_path / "ideogram-4.6-dev-nf4"
  snap = W.local_snapshot(REPO)
  import shutil
  shutil.copytree(os.path.join(snap, "text_encoder"), repo / "text_encoder")
  shutil.copytree(os.path.join(snap, "tokenizer"), repo / "tokenizer")
  shutil.copytree(os.path.join(snap, "vae"), repo / "vae")
  save_transformer(_build_nf4_transformer_sd(reference), repo)

  # Simulate an NVIDIA CUDA GPU on this CPU-only test host.
  free_mem = [0]
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
  monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 0)
  monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free_mem[0], 8 * W.GIB))

  seen_devices: list[tuple[str, str]] = []
  real_load_te = W.load_text_encoder
  real_load_tr = W.load_transformer
  fail_cuda_te = [False]

  def fake_load_te(root, cfg, dev, dtype):
    seen_devices.append(("te", dev.type))
    if fail_cuda_te[0] and dev.type == "cuda":
      raise torch.cuda.OutOfMemoryError("simulated OOM during text encoder load")
    return real_load_te(root, cfg, CPU, dtype)

  def spy_load_tr(root, cfg, dev, dtype, tcfg=None, *, allow_cpu_bnb=False):
    seen_devices.append(("tr", dev.type))
    # Run the REAL nf4 loader on CPU with _ALLOW_CPU_BNB=False!
    return real_load_tr(root, cfg, dev, dtype, tcfg, allow_cpu_bnb=allow_cpu_bnb)

  def fake_load_ae(path, dev, dtype):
    seen_devices.append(("ae", dev.type))
    return AutoEncoder(AutoEncoderParams(ch=32, ch_mult=[1, 1, 1, 1], num_res_blocks=1)).to(dtype=dtype).eval()

  class FakePipe:
    def __init__(self, conditional_transformer, text_encoder, text_tokenizer, autoencoder, config, device, dtype):
      self.conditional_transformer = conditional_transformer
      self.text_encoder = text_encoder
      self.text_tokenizer = text_tokenizer
      self.autoencoder = autoencoder
      self.config = config
      self.device = device
      self.dtype = dtype

  monkeypatch.setattr(W, "load_text_encoder", fake_load_te)
  monkeypatch.setattr(W, "load_transformer", spy_load_tr)
  monkeypatch.setattr(P, "_load_autoencoder", fake_load_ae)
  monkeypatch.setattr(ideogram4, "Ideogram4_6Pipeline", FakePipe)

  # Case 1: memory="auto" with insufficient free VRAM -> transformer stages on CPU and succeeds!
  free_mem[0] = 0
  seen_devices.clear()
  pipe = adapter.load(str(repo), "cuda", "auto")
  assert seen_devices == [("te", "cpu"), ("tr", "cpu"), ("ae", "cpu")]
  assert adapter.memory is not None and not adapter.memory.low
  assert pipe.device == torch.device("cuda", 0)

  # Case 2: memory="low" -> ALWAYS stages on CPU even if 100 GB VRAM is free.
  free_mem[0] = 100 * W.GIB
  seen_devices.clear()
  adapter.load(str(repo), "cuda", "low")
  assert seen_devices == [("te", "cpu"), ("tr", "cpu"), ("ae", "cpu")]
  assert adapter.memory is not None and adapter.memory.low

  # Case 3: memory="auto" where fits() says True for te, then CUDA OOMs -> falls back to CPU!
  adapter.unload()
  free_mem[0] = 100 * W.GIB
  fail_cuda_te[0] = True
  seen_devices.clear()
  # Only let transformer stage on CPU by dropping free_mem once te falls back.
  orig_fake_te = fake_load_te

  def te_then_tight(root, cfg, dev, dtype):
    res = orig_fake_te(root, cfg, dev, dtype)
    free_mem[0] = 0
    return res

  monkeypatch.setattr(W, "load_text_encoder", te_then_tight)
  adapter.load(str(repo), "cuda", "auto")
  assert seen_devices == [("te", "cuda"), ("te", "cpu"), ("tr", "cpu"), ("ae", "cpu")]


def test_fp8_local_magic_managed_without_hook_collision(adapter, fake_gpu, tmp_path, monkeypatch):
  """Regression: FP8 text encoders under MemoryManager previously crashed in
  HookedLora (rest children already had forward hooks) and leaked LoRA weights on GPU."""
  from peft import LoraConfig, get_peft_model
  from transformers import GenerationConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLModel
  from ideogram4 import lora_magic_prompt as LMP

  mm, capacity, _ = fake_gpu
  cfg = Qwen3VLConfig(
    text_config=dict(
      hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
      num_key_value_heads=1, head_dim=16, vocab_size=400, max_position_embeddings=512,
      rope_parameters={"rope_type": "default", "rope_theta": 5000000,
                       "mrope_section": [4, 2, 2], "mrope_interleaved": True},
    ),
    vision_config=dict(
      depth=4, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
      deepstack_visual_indexes=[0],
    ),
  )

  # Build a LoRA targeting both decoder layers and visual.merger (a rest child!).
  torch.manual_seed(0)
  base_gen = Qwen3VLForConditionalGeneration(cfg).to(BF16)
  lora_dir = tmp_path / "magic_prompt_lora"
  peft_m = get_peft_model(base_gen, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "linear_fc1"]))
  # Non-zero lora_B so enabling the adapter produces an observable delta.
  for n, p in peft_m.named_parameters():
    if "lora_B" in n:
      p.data.fill_(0.05)
  peft_m.save_pretrained(lora_dir)
  save_file({"lm_head.weight": base_gen.lm_head.weight.detach().to(BF16).contiguous()}, lora_dir / "lm_head.safetensors")
  (lora_dir / "system_prompts.json").write_text(
    json.dumps({k: {"text": "sys"} for k in ("text_to_image_brief", "text_to_image_caption", "image_to_image")})
  )
  GenerationConfig(eos_token_id=2, pad_token_id=0).save_pretrained(lora_dir)

  def make_fp8_encoder():
    torch.manual_seed(7)
    m = Qwen3VLModel(cfg).to(BF16)
    sd = {}
    for name, mod in m.named_modules():
      if isinstance(mod, nn.Linear):
        sd[name + ".weight"], sd[name + ".weight_scale"] = Q.quantize_weight_to_fp8(mod.weight)
        if mod.bias is not None:
          sd[name + ".bias"] = mod.bias.detach().to(BF16)
    for k, v in m.state_dict().items():
      sd.setdefault(k, v.to(BF16))
    fp8_m = Qwen3VLModel(cfg).to(BF16)
    Q.swap_linears_to_fp8(fp8_m, sd, compute_dtype=BF16)
    Q.load_fp8_state_dict(fp8_m, sd, device=CPU, dtype=BF16, assign=True, strict=False)
    return fp8_m.eval()

  monkeypatch.setattr(LMP.AutoProcessor, "from_pretrained", lambda path: None)

  # Reference: unmanaged upstream Qwen3VlLoraMagicPrompt (HookedLora).
  ref_te = make_fp8_encoder()
  ref_magic = LMP.Qwen3VlLoraMagicPrompt(ref_te, str(lora_dir))

  # Managed: MemoryManager hooks registered first (including visual.merger.linear_fc1!).
  te = make_fp8_encoder()
  text_comp = mm.add("text", te)
  before_bytes = text_comp.total_bytes()
  assert te.visual.merger.linear_fc1._forward_hooks, "precondition: rest child is hooked"

  class DummyPipe:
    text_encoder = te
    dtype = BF16

  adapter.root = str(tmp_path)
  adapter.memory = mm
  magic = adapter._attach_local_magic(DummyPipe())

  # LoRA buffers live on modules, are counted by MemoryManager, and move/evict cleanly.
  assert hasattr(te.visual.merger.linear_fc1, "_rmg_lora_a")
  assert hasattr(te.language_model.layers[0].self_attn.q_proj, "_rmg_lora_a")
  mm.ensure(text_comp)
  assert text_comp.total_bytes() > before_bytes

  ids = torch.tensor([[1, 5, 6, 7]])
  with torch.no_grad():
    want_off = ref_magic.model(input_ids=ids).logits
    with ref_magic._adapter_enabled():
      want_on = ref_magic.model(input_ids=ids).logits
  assert not torch.equal(want_off, want_on)

  # Works both resident and streaming, matching upstream HookedLora exactly.
  capacity[0] = 1  # force streaming + CPU IO
  mm.invalidate()
  with torch.no_grad():
    got_off = magic.model(input_ids=ids).logits
    with magic._adapter_enabled():
      got_on = magic.model(input_ids=ids).logits
  assert torch.equal(want_off, got_off)
  assert torch.equal(want_on, got_on)

  # Eviction frees all units including LoRA buffers.
  mm.evict_all()
  assert text_comp.gpu_bytes() == 0
  adapter.memory = None


def test_language_layers_prioritized_over_visual_blocks(fake_gpu):
  """Qwen3VL puts visual before language_model; MemoryManager should keep
  language_model.layers resident ahead of visual.blocks when VRAM is tight."""
  from transformers import Qwen3VLConfig, Qwen3VLModel

  mm, capacity, _ = fake_gpu
  cfg = Qwen3VLConfig(
    text_config=dict(
      hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
      num_key_value_heads=1, head_dim=32, vocab_size=400, max_position_embeddings=512,
      rope_parameters={"rope_type": "default", "rope_theta": 5000000,
                       "mrope_section": [8, 4, 4], "mrope_interleaved": True},
    ),
    vision_config=dict(
      depth=4, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=64,
      deepstack_visual_indexes=[0],
    ),
  )
  te = Qwen3VLModel(cfg).to(BF16).eval()
  comp = mm.add("text", te)
  lm_set = {id(m) for m in te.language_model.layers}
  vis_set = {id(m) for m in te.visual.blocks}
  rest_bytes = sum(u.nbytes() for u in comp.units if u.kind in ("rest", "direct"))
  lm_bytes = sum(u.nbytes() for u in comp.units if id(u.module) in lm_set)
  max_block = max(u.nbytes() for u in comp.units if u.kind == "block")
  # Enough for rest + all language layers + 1 streamed block headroom, not visual blocks.
  capacity[0] = rest_bytes + lm_bytes + max_block
  mm.ensure(comp)
  assert all(u.mode == "resident" for u in comp.units if id(u.module) in lm_set)
  assert all(u.mode == "stream" for u in comp.units if id(u.module) in vis_set)


def test_hint_invalidates_active_and_first_run_sets_magic_refs(adapter, fake_gpu, monkeypatch):
  """Changing resolution/refs must re-place the active component, and expand()
  must pass magic_refs=True even on the first run before load() creates MemoryManager."""
  mm, capacity, _ = fake_gpu
  text = Text().eval()
  comp = mm.add("text", text)
  capacity[0] = 10 ** 9
  mm.ensure(comp)
  assert mm.active is comp
  mm.hint(2048, 2048, ref_tokens=100, magic_refs=True)
  assert mm.active is None

  # First-run expand(): memory starts as None, is created inside load(), and must receive magic_refs=True.
  seen_hint = []
  real_ensure = mm.ensure

  def spy_ensure(c):
    seen_hint.append(mm.magic_refs)
    return real_ensure(c)

  mm.ensure = spy_ensure

  class FakeMagic:
    seed = 0

    def expand(self, prompt, aspect_ratio="1:1", reference_images=None):
      return prompt

  def fake_load(repo, device, memory="auto"):
    adapter.memory = mm
    return object()

  monkeypatch.setattr(adapter, "load", fake_load)
  monkeypatch.setattr(adapter, "_attach_local_magic", lambda pipe: FakeMagic())
  adapter.memory = None
  from PIL import Image
  adapter.expand({"repo": REPO, "prompt": "edit", "magic": {"mode": "local"}}, [Image.new("RGB", (64, 64))], 1)
  assert seen_hint == [True]
  adapter.memory = None


def test_streamed_block_headroom_reserved_in_place(fake_gpu):
  mm, capacity, _ = fake_gpu
  text = Text().eval()
  comp = mm.add("text", text)
  rest_bytes = sum(u.nbytes() for u in comp.units if u.kind in ("rest", "direct"))
  block_bytes = next(u.nbytes() for u in comp.units if u.kind == "block")
  # Budget for rest + 3 blocks (6 blocks total -> must stream). Reserving 1 block
  # for streaming headroom means at most 2 blocks stay resident, leaving room for the 3rd.
  capacity[0] = rest_bytes + 3 * block_bytes
  mm.ensure(comp)
  resident_blocks = [u for u in comp.units if u.kind == "block" and u.mode == "resident"]
  stream_blocks = [u for u in comp.units if u.kind == "block" and u.mode == "stream"]
  assert len(resident_blocks) == 2 and len(stream_blocks) == 4


def test_corrupt_index_reported_as_incomplete(adapter):
  snap = W.local_snapshot(REPO)
  index = os.path.join(snap, "transformer", "diffusion_pytorch_model.safetensors.index.json")
  orig = open(index, encoding="utf-8").read()
  try:
    with open(index, "w", encoding="utf-8") as f:
      f.write("{truncated")
    with pytest.raises(RuntimeError, match="incomplete"):
      adapter.load(REPO, "cpu")
  finally:
    with open(index, "w", encoding="utf-8") as f:
      f.write(orig)


def test_compact_conditioning_matches_upstream_and_caches_projection():
  """Compact text conditioning encodes only active text tokens, caches llm_cond_proj
  across denoising steps, and matches upstream Ideogram4_6Pipeline numerically."""
  import copy
  from PIL import Image
  from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
  from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams
  from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
  from transformers import Qwen3VLConfig, Qwen3VLModel

  torch.manual_seed(0)
  te_cfg = Qwen3VLConfig(
    text_config=dict(
      hidden_size=32, intermediate_size=64, num_hidden_layers=36, num_attention_heads=4,
      num_key_value_heads=2, vocab_size=128, max_position_embeddings=512,
      rope_parameters={"rope_type": "default", "rope_theta": 5000000,
                       "mrope_section": [4, 2, 2], "mrope_interleaved": True},
    ),
    vision_config=dict(
      depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
      deepstack_visual_indexes=[0],
    ),
  )
  tr_cfg = Ideogram4_6Config(
    emb_dim=32, num_layers=2, num_heads=2, intermediate_size=64, adanln_dim=16,
    in_channels=128, ref_in_channels=512, llm_features_dim=32 * 13, mrope_section=(4, 2, 2),
  )
  te = Qwen3VLModel(te_cfg).to(torch.float32).eval()
  tr = Ideogram4_6Transformer(tr_cfg).to(torch.float32).eval()
  ae = AutoEncoder(AutoEncoderParams(ch=32, ch_mult=[1, 1, 1, 1], num_res_blocks=1)).to(torch.float32).eval()

  class DummyTok:
    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
      ids = [((ord(c) % 100) + 1) for c in text[:24]]
      return {"input_ids": torch.tensor([ids], dtype=torch.long)}

  cfg = Ideogram4_6PipelineConfig()
  ref_pipe = Ideogram4_6Pipeline(copy.deepcopy(tr), copy.deepcopy(te), DummyTok(), copy.deepcopy(ae), cfg, CPU, torch.float32)
  opt_pipe = Ideogram4_6Pipeline(tr, te, DummyTok(), ae, cfg, CPU, torch.float32)
  W._install_compact_conditioning(opt_pipe)

  proj_calls = [0]
  opt_pipe.conditional_transformer.llm_cond_proj.register_forward_pre_hook(
    lambda _m, _a: proj_calls.__setitem__(0, proj_calls[0] + 1)
  )

  for prompt, refs in [
    ("a bright red cube", [[]]),
    ("turn the cube blue", [[Image.new("RGB", (256, 256), (90, 140, 210))]]),
  ]:
    proj_calls[0] = 0
    inputs = opt_pipe._build_inputs([prompt], refs, height=256, width=256)
    compact_feats = opt_pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"])
    assert compact_feats.shape[1] < inputs["token_ids"].shape[1] // 4

    want = np.asarray(ref_pipe(prompt, reference_images=refs, height=256, width=256, num_steps=3, seed=7, snapback=False)[0])
    got = np.asarray(opt_pipe(prompt, reference_images=refs, height=256, width=256, num_steps=3, seed=7, snapback=False)[0])
    assert proj_calls[0] == 1, "llm_cond_proj should run once and be cached across denoising steps"
    assert np.max(np.abs(want.astype(np.int16) - got.astype(np.int16))) <= 1


def test_zero_copy_streaming_and_quant_state_cloning():
  """Zero-copy-back staging clones Params4bit + QuantState without mutating the CPU shadow
  and restores exact original CPU tensor references on stage_out() and move('cpu')."""
  import bitsandbytes as bnb

  layer = bnb.nn.Linear4bit(64, 64, bias=True, compute_dtype=BF16, compress_statistics=True, quant_type="nf4")
  qs = bnb.functional.QuantState(
    absmax=torch.ones(64, dtype=torch.uint8),
    shape=torch.Size((64, 64)),
    code=torch.linspace(-1, 1, 16, dtype=torch.float32),
    blocksize=64,
    quant_type="nf4",
    dtype=BF16,
    offset=torch.tensor(0.5, dtype=torch.float32),
    state2=bnb.functional.QuantState(
      absmax=torch.ones(1, dtype=torch.float32),
      shape=torch.Size((64,)),
      code=torch.linspace(0, 1, 256, dtype=torch.float32),
      blocksize=256,
      quant_type="fp8",
      dtype=torch.float32,
    ),
  )
  orig_weight = bnb.nn.Params4bit(
    torch.zeros((2048, 1), dtype=torch.uint8),
    requires_grad=False, quant_state=qs, blocksize=64, compress_statistics=True,
    quant_type="nf4", bnb_quantized=True, module=layer,
  )
  layer._parameters["weight"] = orig_weight
  layer.quant_state = qs
  layer.register_buffer("buf", torch.arange(8, dtype=BF16))
  orig_bias = layer._parameters["bias"]
  orig_buf = layer._buffers["buf"]

  # Cloning QuantState produces independent tensors so CPU shadow stays untouched.
  cloned_qs = W._clone_quant_state(qs, CPU)
  assert cloned_qs is not qs and cloned_qs.state2 is not qs.state2
  assert torch.equal(cloned_qs.absmax, qs.absmax) and torch.equal(cloned_qs.offset, qs.offset)
  assert torch.equal(cloned_qs.state2.absmax, qs.state2.absmax)

  unit = W.Unit(layer, "block")
  unit.mode = "stream"
  # Exercise snapshot capture + replacement + restore directly on CPU tensors.
  unit._cpu_snapshot = [(layer, dict(layer._parameters), dict(layer._buffers), layer.quant_state)]
  layer._parameters["weight"] = W._copy_param_to_device(orig_weight, CPU)
  layer.quant_state = layer._parameters["weight"].quant_state
  layer._parameters["bias"] = W._copy_param_to_device(orig_bias, CPU)
  layer._buffers["buf"] = orig_buf.clone()
  assert layer._parameters["weight"] is not orig_weight

  unit.stage_out()
  assert layer._parameters["weight"] is orig_weight
  assert layer.quant_state is qs
  assert layer._parameters["bias"] is orig_bias
  assert layer._buffers["buf"] is orig_buf

  unit.move("cpu")
  assert unit._cpu_snapshot is None
  assert layer._parameters["weight"] is orig_weight


def test_visual_offloaded_during_text_only_and_kept_for_edit(fake_gpu):
  """When not editing (magic_refs=False), visual rest and visual blocks stay off GPU
  to save VRAM for language_model layers + LoRA; edit mode brings visual back."""
  from transformers import Qwen3VLConfig, Qwen3VLModel

  mm, capacity, _ = fake_gpu
  cfg = Qwen3VLConfig(
    text_config=dict(
      hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
      num_key_value_heads=1, head_dim=32, vocab_size=400, max_position_embeddings=512,
      rope_parameters={"rope_type": "default", "rope_theta": 5000000,
                       "mrope_section": [8, 4, 4], "mrope_interleaved": True},
    ),
    vision_config=dict(
      depth=4, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=64,
      deepstack_visual_indexes=[0],
    ),
  )
  te = Qwen3VLModel(cfg).to(BF16).eval()
  comp = mm.add("text", te)
  vis_units = [u for u in comp.units if u.is_visual]
  lm_units = [u for u in comp.units if not u.is_visual and u.kind == "block"]
  assert vis_units and any(u.kind == "rest" for u in vis_units) and any(u.kind == "block" for u in vis_units)

  # Text-only: even with abundant VRAM, visual stays off GPU and does not report streaming.
  capacity[0] = 10 ** 9
  mm.hint(1024, 1024, magic_refs=False, magic_active=True)
  mm.ensure(comp)
  assert all(u.mode == "stream" and not u.on("fake") for u in vis_units)
  assert all(u.mode == "resident" and u.on("fake") for u in lm_units)
  assert not comp.has_streamed()
  assert "streamed" not in comp.note

  # Edit mode: visual participates in placement and its rest modules move to GPU.
  mm.hint(1024, 1024, magic_refs=True, magic_active=True)
  mm.ensure(comp)
  assert all(u.mode == "resident" and u.on("fake") for u in vis_units if u.kind == "rest")


def test_local_magic_emits_live_token_progress_and_decode_status(adapter, tmp_path, quiet, monkeypatch):
  """Local Magic Prompt emits quiet live token status updates and summary logs,
  and generate() emits quiet Decoding image status before VAE decode."""
  lm_head = nn.Linear(8, 16, bias=False)

  class FakeGen:
    def __init__(self):
      self.lm_head = lm_head

  class FakeMagic:
    seed = 0

    def __init__(self):
      self.model = FakeGen()

    def _generate(self, system_prompt, user_content):
      for _ in range(3):
        with torch.no_grad():
          lm_head(torch.zeros(1, 1, 8))
      return "ok"

    def expand(self, prompt, aspect_ratio="1:1", reference_images=None):
      self._generate("sys1", [])
      self._generate("sys2", [])
      return prompt

  fake = FakeMagic()
  orig_gen = fake._generate
  with monkeypatch.context() as mp:
    mp.setattr(adapter, "load", lambda repo, dev, mem="auto": object())
    mp.setattr(adapter, "_attach_local_magic", lambda pipe: fake)
    adapter.local_magic = None
    out = adapter.expand({"repo": REPO, "prompt": "a dog", "magic": {"mode": "local"}}, [], 1)
  assert out == "a dog"
  assert fake._generate == orig_gen, "_generate wrapper must be restored in finally"
  quiet_statuses = [f["message"] for e, f in quiet if e == "status" and f.get("quiet")]
  logs = [f["message"] for e, f in quiet if e == "log"]
  assert any("brief 1/2" in m and "tokens" in m for m in quiet_statuses)
  assert any("caption 2/2" in m and "tokens" in m for m in quiet_statuses)
  assert any("brief 1/2" in m and "3 tokens" in m for m in logs)
  assert any("caption 2/2" in m and "3 tokens" in m for m in logs)

  quiet.clear()
  adapter.local_magic = None
  req = {"repo": REPO, "device": "cpu", "prompt": "a dog", "width": 256, "height": 256,
         "count": 1, "seed": 4, "sampler": {"steps": 1}, "output_dir": str(tmp_path), "magic": {"mode": "off"}}
  adapter.generate(req)
  assert any(e == "status" and f.get("quiet") and f.get("message") == "Decoding image..." for e, f in quiet)


