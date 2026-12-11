//! The local inference engine: a private Python runtime set up with the bundled
//! `uv`, and a long-lived worker process that keeps the model loaded.

use std::io::Write;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::Sender;

use serde_json::Value;

use crate::models::ModelSpec;
use crate::paths::AppPaths;
use crate::procs::{command, spawn_line_reader};

pub const WORKER_SOURCE: &str = include_str!("../python/worker.py");
pub const PYTHON_VERSION: &str = "3.12";

/// Environment for every `uv` call, so Python, packages and caches stay inside
/// the app's own data folder.
pub fn uv_env(paths: &AppPaths, cmd: &mut Command) {
    cmd.env("UV_PYTHON_INSTALL_DIR", paths.python_installs())
        .env("UV_CACHE_DIR", paths.uv_cache())
        .env("UV_PYTHON_PREFERENCE", "only-managed")
        .env("UV_NO_PROGRESS", "1")
        .env("NO_COLOR", "1");
}

/// The steps that set up the runtime, as (description, program args) pairs.
pub fn install_steps(paths: &AppPaths, models: &[ModelSpec]) -> Vec<(String, Vec<String>)> {
    let venv = paths.venv().to_string_lossy().into_owned();
    let python = paths.venv_python().to_string_lossy().into_owned();
    let mut packages: Vec<String> = vec!["torch".into(), "torchvision".into()];
    for m in models {
        packages.extend(m.python_requirements.iter().map(|s| s.to_string()));
    }
    let mut pip = vec![
        "pip".to_string(),
        "install".into(),
        "--python".into(),
        python,
        // Picks the right PyTorch build for this machine (CUDA version, ROCm or CPU).
        "--torch-backend".into(),
        "auto".into(),
    ];
    pip.extend(packages);
    vec![
        (
            format!("Installing Python {PYTHON_VERSION} into the app folder"),
            vec!["python".into(), "install".into(), PYTHON_VERSION.into()],
        ),
        (
            "Creating the app's Python environment".into(),
            vec![
                "venv".into(),
                "--clear".into(),
                "--python".into(),
                PYTHON_VERSION.into(),
                venv,
            ],
        ),
        (
            "Installing PyTorch and the model code (several GB)".into(),
            pip,
        ),
    ]
}

pub fn runtime_installed(paths: &AppPaths) -> bool {
    paths.venv_python().is_file() && paths.runtime().join("installed.ok").is_file()
}

pub fn mark_installed(paths: &AppPaths) {
    let _ = std::fs::write(
        paths.runtime().join("installed.ok"),
        format!(
            "installed by RustMediaGenerator {}\n",
            env!("CARGO_PKG_VERSION")
        ),
    );
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    /// A JSON event from the worker's stdout.
    Json(Value),
    /// A line from the worker's stderr.
    Log(String),
}

pub struct Worker {
    child: Child,
    stdin: ChildStdin,
}

impl Worker {
    pub fn start(
        paths: &AppPaths,
        tx: Sender<WorkerEvent>,
        wake: impl Fn() + Send + Sync + Clone + 'static,
    ) -> anyhow::Result<Worker> {
        std::fs::create_dir_all(paths.runtime())?;
        std::fs::write(paths.worker_script(), WORKER_SOURCE)?;
        let mut cmd = command(paths.venv_python());
        cmd.arg("-u")
            .arg(paths.worker_script())
            .current_dir(paths.runtime())
            // Only read what `hf download` already put in the cache.
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            // No Hub kernels either: transformers would download them on load.
            .env("USE_HUB_KERNELS", "0")
            .env("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
            .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        {
            let (tx, wake) = (tx.clone(), wake.clone());
            spawn_line_reader(stdout, move |line| {
                let ev = match serde_json::from_str::<Value>(&line) {
                    Ok(v) if v.get("event").is_some() => WorkerEvent::Json(v),
                    _ => WorkerEvent::Log(line),
                };
                let _ = tx.send(ev);
                wake();
            });
        }
        {
            let wake2 = wake.clone();
            let tx2 = tx.clone();
            spawn_line_reader(stderr, move |line| {
                let clean = crate::procs::strip_ansi(&line);
                // tqdm emits many '\r'-delimited updates on one line; keep only the final state.
                let final_segment = clean
                    .rsplit('\r')
                    .find(|s| !s.trim().is_empty())
                    .unwrap_or(&clean);
                let _ = tx2.send(WorkerEvent::Log(final_segment.to_string()));
                wake2();
            });
        }
        Ok(Worker { child, stdin })
    }

    pub fn send(&mut self, request: &Value) -> anyhow::Result<()> {
        let line = serde_json::to_string(request)?;
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        Ok(())
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.send(&serde_json::json!({"cmd": "quit"}));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
