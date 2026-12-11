//! User preferences, saved as JSON in the app's portable data folder.
//! Never holds Hugging Face tokens or any other secret.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThemeChoice {
    System,
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Create,
    Edit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MagicMode {
    Off,
    Local,
    Server,
    Hosted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: ThemeChoice,
    pub model_id: String,
    pub variant: String,
    pub device: String,
    /// "auto" (move parts between RAM and GPU as needed), "gpu" (keep
    /// everything on the GPU) or "low" (least VRAM).
    pub gpu_memory: String,
    pub mode: Mode,
    pub prompt: String,
    pub magic: MagicMode,
    pub hosted_model: String,
    pub server_url: String,
    pub width: u32,
    pub height: u32,
    pub match_reference: bool,
    pub seed: u64,
    pub random_seed: bool,
    pub count: u32,
    pub snapback: bool,
    pub warn_on_caption_issues: bool,
    pub steps: u32,
    pub mu: f32,
    pub std: f32,
    pub alpha: f32,
    pub palette: Vec<[u8; 3]>,
    pub use_palette: bool,
    pub hf_cli_path: String,
    pub show_log: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::System,
            model_id: crate::models::MODELS[0].id.to_string(),
            variant: if cfg!(target_os = "macos") {
                "bf16".into()
            } else {
                "nf4".into()
            },
            device: "auto".into(),
            gpu_memory: "auto".into(),
            mode: Mode::Create,
            prompt: String::new(),
            magic: MagicMode::Local,
            hosted_model: "claude-opus-v1".into(),
            server_url: "http://localhost:8000/v1".into(),
            width: 1024,
            height: 1024,
            match_reference: true,
            seed: 0,
            random_seed: true,
            count: 1,
            snapback: true,
            warn_on_caption_issues: false,
            steps: 12,
            mu: 1.25,
            std: 2.25,
            alpha: 0.25,
            palette: vec![
                [0x1B, 0x1B, 0x2F],
                [0x1F, 0x40, 0x68],
                [0xE4, 0x3F, 0x5A],
                [0xF5, 0xF5, 0xF5],
            ],
            use_palette: false,
            hf_cli_path: String::new(),
            show_log: false,
        }
    }
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) {
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(tmp, path);
            }
        }
    }
}
