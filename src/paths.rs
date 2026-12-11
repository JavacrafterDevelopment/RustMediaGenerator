//! Where the app keeps its files.
//!
//! The app is portable: everything it writes lives in a `RustMediaGenerator-data`
//! folder next to the executable (next to the `.app` bundle on macOS). Model
//! weights are not stored there: they stay in the Hugging Face cache that the
//! user's own `hf` CLI manages.

use std::path::{Path, PathBuf};

pub const DATA_DIR_NAME: &str = "RustMediaGenerator-data";

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub exe_dir: PathBuf,
    pub data: PathBuf,
    /// True when the folder next to the app was not writable and a per-user
    /// folder is used instead (e.g. a quarantined macOS app run from Downloads).
    pub fallback: bool,
}

impl AppPaths {
    pub fn discover() -> Self {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        let portable_root = portable_root(&exe_dir);
        let preferred = portable_root.join(DATA_DIR_NAME);
        if ensure_writable(&preferred) {
            return Self {
                exe_dir,
                data: preferred,
                fallback: false,
            };
        }
        let fallback = user_fallback_dir();
        let _ = std::fs::create_dir_all(&fallback);
        Self {
            exe_dir,
            data: fallback,
            fallback: true,
        }
    }

    pub fn runtime(&self) -> PathBuf {
        self.data.join("runtime")
    }
    pub fn venv(&self) -> PathBuf {
        self.runtime().join("venv")
    }
    pub fn python_installs(&self) -> PathBuf {
        self.runtime().join("python")
    }
    pub fn uv_cache(&self) -> PathBuf {
        self.runtime().join("uv-cache")
    }
    pub fn worker_script(&self) -> PathBuf {
        self.runtime().join("worker.py")
    }
    pub fn outputs(&self) -> PathBuf {
        self.data.join("outputs")
    }
    pub fn settings_file(&self) -> PathBuf {
        self.data.join("settings.json")
    }

    pub fn venv_python(&self) -> PathBuf {
        if cfg!(windows) {
            self.venv().join("Scripts").join("python.exe")
        } else {
            self.venv().join("bin").join("python")
        }
    }

    /// The `uv` binary shipped next to the app, or one on PATH.
    pub fn uv(&self) -> Option<PathBuf> {
        let name = exe_name("uv");
        let mut candidates = vec![self.exe_dir.join(&name)];
        // Inside a macOS bundle: Contents/MacOS/<exe> -> Contents/Resources/uv
        if let Some(contents) = self.exe_dir.parent() {
            candidates.push(contents.join("Resources").join(&name));
        }
        candidates
            .into_iter()
            .find(|p| p.is_file())
            .or_else(|| find_executable("uv", &[]))
    }
}

/// On macOS, step out of `Foo.app/Contents/MacOS` so data sits next to the bundle.
fn portable_root(exe_dir: &Path) -> PathBuf {
    let mut dir = exe_dir.to_path_buf();
    if dir.ends_with("Contents/MacOS")
        && let Some(app) = dir.parent().and_then(Path::parent)
        && app.extension().is_some_and(|e| e == "app")
        && let Some(parent) = app.parent()
    {
        dir = parent.to_path_buf();
    }
    dir
}

fn ensure_writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(".write-test");
    let ok = std::fs::write(&probe, b"ok").is_ok();
    let _ = std::fs::remove_file(probe);
    ok
}

fn user_fallback_dir() -> PathBuf {
    let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/RustMediaGenerator")
    } else if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or(home)
            .join("RustMediaGenerator")
    } else {
        home.join(".local/share/RustMediaGenerator")
    }
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

pub fn exe_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// Find a program on PATH or in the usual install folders. Apps started from
/// Finder or Explorer often get a short PATH, so common locations of tools
/// installed with pip, pipx, uv, Homebrew or the Python installer are checked too.
pub fn find_executable(name: &str, extra_dirs: &[PathBuf]) -> Option<PathBuf> {
    let file = exe_name(name);
    let mut dirs: Vec<PathBuf> = extra_dirs.to_vec();
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    if let Some(home) = home_dir() {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join(".cargo/bin"));
        if cfg!(target_os = "macos")
            && let Ok(entries) = std::fs::read_dir(home.join("Library/Python"))
        {
            for e in entries.flatten() {
                dirs.push(e.path().join("bin"));
            }
        }
        if cfg!(windows) {
            for base in ["AppData/Roaming/Python", "AppData/Local/Programs/Python"] {
                if let Ok(entries) = std::fs::read_dir(home.join(base)) {
                    for e in entries.flatten() {
                        dirs.push(e.path().join("Scripts"));
                    }
                }
            }
            dirs.push(home.join("AppData/Local/Microsoft/WindowsApps"));
            dirs.push(home.join("miniconda3/Scripts"));
            dirs.push(home.join("anaconda3/Scripts"));
        } else {
            dirs.push(home.join("miniconda3/bin"));
            dirs.push(home.join("anaconda3/bin"));
            dirs.push(home.join("miniforge3/bin"));
        }
    }
    if cfg!(target_os = "macos") {
        dirs.push("/opt/homebrew/bin".into());
        dirs.push("/usr/local/bin".into());
    }
    dirs.into_iter()
        .map(|d| d.join(&file))
        .find(|p| p.is_file())
}
