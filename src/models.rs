//! The allowlist of models the app may download and run.
//!
//! Only models listed here can be picked in the app. Each entry says which
//! Hugging Face repos to download (with the user's own `hf` CLI), which Python
//! package runs it, and which features the UI should offer.

use crate::resolution::{Limits, Preset};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Ideogram 4.6 dev, run through the official `ideogram-4-6` package.
    Ideogram46,
}

impl Backend {
    /// The name the Python worker uses to pick its adapter.
    pub fn worker_name(self) -> &'static str {
        match self {
            Backend::Ideogram46 => "ideogram4.6",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Variant {
    pub key: &'static str,
    pub label: &'static str,
    pub repo: &'static str,
    pub download: &'static str,
    /// Approximate download size, for the progress bar.
    pub download_bytes: u64,
    /// Only runs on CUDA / ROCm GPUs (not Apple Silicon or CPU).
    pub gpu_only: bool,
    pub note: &'static str,
}

impl Variant {
    pub fn page_url(&self) -> String {
        format!("https://huggingface.co/{}", self.repo)
    }

    /// Whether this variant can run on the machine the app was built for.
    pub fn supported_here(&self) -> bool {
        !(self.gpu_only && cfg!(target_os = "macos"))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    pub preset: &'static str,
    pub steps: u32,
    pub mu: f32,
    pub std: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Features {
    pub text_to_image: bool,
    pub edit: bool,
    pub max_reference_images: usize,
    pub magic_prompt_local: bool,
    pub magic_prompt_server: bool,
    pub magic_prompt_hosted: &'static [&'static str],
    pub snapback: bool,
    pub color_palette: bool,
    pub caption_check: bool,
    pub hive_safety: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    pub license: &'static str,
    pub backend: Backend,
    pub variants: &'static [Variant],
    pub features: Features,
    pub sampler: Sampler,
    pub limits: Limits,
    pub presets: &'static [Preset],
    /// Files every variant's repo must hold before the model can load. An
    /// `.index.json` stands for itself and every shard it lists.
    pub required_files: &'static [&'static str],
    /// pip requirement for the model's inference code, pinned to a commit.
    pub python_requirements: &'static [&'static str],
}

impl ModelSpec {
    pub fn variant(&self, key: &str) -> &'static Variant {
        self.variants
            .iter()
            .find(|v| v.key == key)
            .unwrap_or(&self.variants[0])
    }
}

pub const IDEOGRAM_46_PRESETS: &[Preset] = &[
    Preset::new("Square", 1024, 1024),
    Preset::new("Landscape 3:2", 1536, 1024),
    Preset::new("Portrait 2:3", 1024, 1536),
    Preset::new("Widescreen ~16:9", 1920, 1088),
    Preset::new("Ultrawide ~21:9", 2048, 768),
    Preset::new("4K UHD 16:9", 3840, 2160),
    Preset::new("4K square", 4096, 4096),
    Preset::new("Phone wallpaper ~9:16", 1024, 1792),
    Preset::new("Social banner 4:1", 1600, 400),
];

/// Every model the app is allowed to use. Add new entries here.
pub const MODELS: &[ModelSpec] = &[ModelSpec {
    id: "ideogram-4.6-dev",
    name: "Ideogram 4.6 dev",
    summary: "9.3B image generation and precise editing model. Text-to-image, \
              editing with one or more reference images, magic prompt, snapback.",
    license: "Ideogram 4.6 Non-Commercial (gated: accept it on the model page)",
    backend: Backend::Ideogram46,
    variants: &[
        Variant {
            key: "bf16",
            label: "bf16 (full precision)",
            repo: "ideogram-ai/Ideogram-4.6-dev",
            download: "38 GB",
            download_bytes: 38_000_000_000,
            gpu_only: false,
            note: "Best quality. Runs on CUDA, ROCm, Apple Silicon and CPU. Needs lots of RAM (about 40 GB).",
        },
        Variant {
            key: "fp8",
            label: "fp8",
            repo: "ideogram-ai/Ideogram-4.6-dev-fp8",
            download: "21 GB",
            download_bytes: 21_000_000_000,
            gpu_only: false,
            note: "Fits on one 24 GB GPU; smaller GPUs work too, more slowly, as parts move between RAM and GPU. Runs on all hardware.",
        },
        Variant {
            key: "nf4",
            label: "nf4 (4-bit)",
            repo: "ideogram-ai/Ideogram-4.6-dev-nf4",
            download: "14 GB",
            download_bytes: 14_300_000_000,
            gpu_only: true,
            note: "Smallest, and the one for 8-16 GB GPUs. NVIDIA CUDA or AMD ROCm GPUs only (bitsandbytes).",
        },
    ],
    features: Features {
        text_to_image: true,
        edit: true,
        max_reference_images: 8,
        magic_prompt_local: true,
        magic_prompt_server: true,
        magic_prompt_hosted: &["claude-opus-v1", "gemini-flash-v1"],
        snapback: true,
        color_palette: true,
        caption_check: true,
        hive_safety: true,
    },
    sampler: Sampler {
        preset: "V4_6_TURBO_12",
        steps: 12,
        mu: 1.25,
        std: 2.25,
        alpha: 0.25,
    },
    limits: Limits::IDEOGRAM_46,
    presets: IDEOGRAM_46_PRESETS,
    // Every variant repo is self-contained: transformer, text encoder,
    // tokenizer, VAE and the magic-prompt LoRA are all in it.
    required_files: &[
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/tokenizer.json",
        "magic_prompt_lora/adapter_config.json",
        "magic_prompt_lora/adapter_model.safetensors",
        "magic_prompt_lora/lm_head.safetensors",
        "magic_prompt_lora/system_prompts.json",
    ],
    python_requirements: &[
        "ideogram-4-6 @ https://github.com/ideogram-oss/ideogram4.6/archive/8d4685de27e2ba222dee8c757842c923f4cbb67d.zip",
    ],
}];

pub fn by_id(id: &str) -> &'static ModelSpec {
    MODELS.iter().find(|m| m.id == id).unwrap_or(&MODELS[0])
}
