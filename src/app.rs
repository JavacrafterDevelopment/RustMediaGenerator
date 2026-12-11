//! The user interface.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, ScrollArea, Stroke,
    TextEdit, TextureHandle, TextureOptions, Vec2,
};
use serde_json::{Value, json};

use crate::engine::{self, Worker, WorkerEvent};
use crate::hf::{self, HfCli, Login, RepoState};
use crate::models::{self, ModelSpec, Variant};
use crate::paths::AppPaths;
use crate::procs::{self, ProcEvent, Running};
use crate::resolution as res;
use crate::settings::{MagicMode, Mode, Settings, ThemeChoice};
use crate::theme::{self, Palette};

const LOG_LINES: usize = 2000;
const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp"];

/// Results of checks that run on a background thread.
enum Bg {
    Hf(Option<HfCli>),
    Login(Login),
    /// Download state of every allowlisted repo.
    Cache(Result<Vec<(String, RepoState)>, String>),
}

/// Watches a repo's cache folder grow while `hf download` runs.
struct DownloadWatch {
    bytes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    total: u64,
}

impl Drop for DownloadWatch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TaskKind {
    Download(String),
    InstallEngine,
    InstallHfCli,
}

struct Task {
    kind: TaskKind,
    running: Running,
    last_line: String,
    /// The last lines of output, to explain a failure.
    tail: VecDeque<String>,
    cancelled: bool,
    started: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum JobKind {
    Generate,
    Enhance,
}

struct Job {
    id: u64,
    kind: JobKind,
    started: Instant,
}

struct RefImage {
    path: PathBuf,
    size: [u32; 2],
    thumb: TextureHandle,
}

struct OutImage {
    path: PathBuf,
    seed: Option<u64>,
    caption: Option<String>,
    prompt: Option<String>,
    size: [u32; 2],
    seconds: Option<f64>,
    thumb: TextureHandle,
}

#[derive(Default)]
struct Progress {
    step: u32,
    steps: u32,
    image: u32,
    images: u32,
}

pub struct App {
    paths: AppPaths,
    settings: Settings,
    dirty_settings: bool,
    last_saved: Instant,

    bg_tx: Sender<Bg>,
    bg_rx: Receiver<Bg>,
    hf: Option<HfCli>,
    hf_checked: bool,
    login: Login,
    cached: HashSet<String>,
    /// Repos with an interrupted download, and how many files they lack.
    incomplete: HashMap<String, usize>,
    cache_error: Option<String>,
    cache_checked: bool,
    download_watch: Option<DownloadWatch>,
    just_downloaded: Option<String>,

    proc_tx: Sender<ProcEvent>,
    proc_rx: Receiver<ProcEvent>,
    task: Option<Task>,
    install_queue: VecDeque<(String, Vec<String>)>,

    worker: Option<Worker>,
    worker_tx: Sender<WorkerEvent>,
    worker_rx: Receiver<WorkerEvent>,
    worker_info: Option<Value>,
    job: Option<Job>,
    progress: Progress,
    status: String,
    loaded_model: Option<String>,

    log: VecDeque<String>,
    error: Option<String>,

    references: Vec<RefImage>,
    gallery: Vec<OutImage>,
    selected: Option<usize>,
    viewer: Option<(PathBuf, TextureHandle)>,

    caption: String,
    use_caption: bool,
    width_text: String,
    height_text: String,
    size_note: Option<String>,

    // Keys for optional third-party services: kept in memory for this session only.
    openrouter_key: String,
    server_key: String,
    hive_text_key: String,
    hive_visual_key: String,

    show_setup: bool,
    next_id: u64,
    ctx: egui::Context,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, paths: AppPaths) -> Self {
        let ctx = cc.egui_ctx.clone();
        theme::install(&ctx);
        let mut settings = Settings::load(&paths.settings_file());
        let model = models::by_id(&settings.model_id);
        settings.model_id = model.id.to_string();
        if !model.variant(&settings.variant).supported_here() {
            settings.variant = model.variants[0].key.to_string();
        }
        let (w, h) = res::clamp_pair(settings.width as i64, settings.height as i64, &model.limits);
        settings.width = w;
        settings.height = h;
        theme::apply_choice(&ctx, settings.theme);

        let (bg_tx, bg_rx) = channel();
        let (proc_tx, proc_rx) = channel();
        let (worker_tx, worker_rx) = channel();
        let mut app = Self {
            width_text: w.to_string(),
            height_text: h.to_string(),
            paths,
            settings,
            dirty_settings: false,
            last_saved: Instant::now(),
            bg_tx,
            bg_rx,
            hf: None,
            hf_checked: false,
            login: Login::Unknown,
            cached: HashSet::new(),
            incomplete: HashMap::new(),
            cache_error: None,
            cache_checked: false,
            download_watch: None,
            just_downloaded: None,
            proc_tx,
            proc_rx,
            task: None,
            install_queue: VecDeque::new(),
            worker: None,
            worker_tx,
            worker_rx,
            worker_info: None,
            job: None,
            progress: Progress::default(),
            status: String::new(),
            loaded_model: None,
            log: VecDeque::new(),
            error: None,
            references: Vec::new(),
            gallery: Vec::new(),
            selected: None,
            viewer: None,
            caption: String::new(),
            use_caption: false,
            size_note: None,
            openrouter_key: String::new(),
            server_key: String::new(),
            hive_text_key: String::new(),
            hive_visual_key: String::new(),
            show_setup: false,
            next_id: 1,
            ctx,
        };
        app.log_line(format!("Data folder: {}", app.paths.data.display()));
        if app.paths.fallback {
            app.log_line(
                "The folder next to the app is read-only, so settings and outputs are kept in the \
                 folder above instead. On macOS, move the app out of Downloads (or remove the \
                 quarantine flag) to keep everything next to it."
                    .into(),
            );
        }
        app.load_existing_outputs();
        if !app.gallery.is_empty() {
            app.select(0);
        }
        app.refresh_hf();
        app
    }

    // ------------------------------------------------------------------ //
    // Helpers
    // ------------------------------------------------------------------ //

    fn model(&self) -> &'static ModelSpec {
        models::by_id(&self.settings.model_id)
    }

    fn variant(&self) -> &'static Variant {
        self.model().variant(&self.settings.variant)
    }

    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn wake(&self) -> impl Fn() + Send + Sync + Clone + 'static {
        let ctx = self.ctx.clone();
        move || ctx.request_repaint()
    }

    fn log_line(&mut self, line: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }

    fn set_error(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        self.log_line(format!("ERROR: {msg}"));
        self.error = Some(msg);
    }

    fn changed(&mut self) {
        self.dirty_settings = true;
    }

    fn engine_ready(&self) -> bool {
        engine::runtime_installed(&self.paths)
    }

    fn model_cached(&self) -> bool {
        self.cached.contains(self.variant().repo)
    }

    // ------------------------------------------------------------------ //
    // Hugging Face CLI
    // ------------------------------------------------------------------ //

    fn refresh_hf(&mut self) {
        let tx = self.bg_tx.clone();
        let wake = self.wake();
        let custom = self.settings.hf_cli_path.clone();
        self.hf_checked = false;
        std::thread::spawn(move || {
            let cli = HfCli::detect(Some(&custom));
            let _ = tx.send(Bg::Hf(cli.clone()));
            wake();
            let _ = tx.send(Bg::Cache(check_downloads(cli.as_ref())));
            wake();
            if let Some(cli) = cli {
                let _ = tx.send(Bg::Login(cli.whoami()));
                wake();
            }
        });
    }

    fn start_download(&mut self, repo: &str) {
        let Some(cli) = self.hf.clone() else {
            self.set_error(
                "The Hugging Face CLI was not found. Open Setup to install or locate it.",
            );
            return;
        };
        let args = cli.download_args(repo);
        let mut cmd = cli.cmd();
        cmd.args(&args);
        self.log_line(format!("$ {}", procs::display_command(&cli.path, &args)));
        self.spawn_task(TaskKind::Download(repo.to_string()), cmd);
        if !matches!(&self.task, Some(Task { kind: TaskKind::Download(r), .. }) if r == repo) {
            return;
        }
        let total = models::MODELS
            .iter()
            .flat_map(|m| m.variants.iter())
            .find(|v| v.repo == repo)
            .map_or(0, |v| v.download_bytes);
        let bytes = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        if let Some(hub) = hf::hub_cache_dir() {
            self.log_line(format!(
                "Saving to {} (your Hugging Face cache; resumes if interrupted).",
                hf::repo_folder(&hub, repo).display()
            ));
            let (b, st, wake) = (bytes.clone(), stop.clone(), self.wake());
            let folder = hf::repo_folder(&hub, repo);
            std::thread::spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    b.store(hf::folder_size(&folder), Ordering::Relaxed);
                    wake();
                    std::thread::sleep(Duration::from_millis(1000));
                }
            });
        }
        self.download_watch = Some(DownloadWatch { bytes, stop, total });
    }

    /// (bytes so far, expected total) of the running download.
    fn download_progress(&self) -> Option<(u64, u64)> {
        let w = self.download_watch.as_ref()?;
        let done = w.bytes.load(Ordering::Relaxed);
        (w.total > 0).then_some((done, w.total))
    }

    fn install_hf_cli(&mut self) {
        let Some(uv) = self.paths.uv() else {
            self.set_error(
                "uv was not found next to the app, so the CLI can't be installed from here.",
            );
            return;
        };
        let args: Vec<String> = ["tool", "install", "--upgrade", "huggingface_hub"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut cmd = procs::command(&uv);
        cmd.args(&args).env("NO_COLOR", "1");
        self.log_line(format!("$ {}", procs::display_command(&uv, &args)));
        self.spawn_task(TaskKind::InstallHfCli, cmd);
    }

    // ------------------------------------------------------------------ //
    // Engine install
    // ------------------------------------------------------------------ //

    fn install_engine(&mut self) {
        let Some(_) = self.paths.uv() else {
            self.set_error(
                "The bundled uv tool is missing. Keep the uv file next to the app (it ships in the \
                 release zip), or install uv from https://docs.astral.sh/uv/.",
            );
            return;
        };
        if let Some(mut w) = self.worker.take() {
            w.kill();
        }
        let _ = std::fs::remove_file(self.paths.runtime().join("installed.ok"));
        let _ = std::fs::create_dir_all(self.paths.runtime());
        self.install_queue = engine::install_steps(&self.paths, models::MODELS).into();
        self.next_install_step();
    }

    fn next_install_step(&mut self) {
        let Some((title, args)) = self.install_queue.pop_front() else {
            engine::mark_installed(&self.paths);
            self.log_line("Engine installed.".into());
            return;
        };
        let uv = self.paths.uv().expect("checked before");
        self.log_line(format!("== {title}"));
        self.log_line(format!("$ {}", procs::display_command(&uv, &args)));
        let mut cmd = procs::command(&uv);
        cmd.args(&args);
        engine::uv_env(&self.paths, &mut cmd);
        self.spawn_task(TaskKind::InstallEngine, cmd);
        if let Some(t) = self.task.as_mut() {
            t.last_line = title;
        }
    }

    fn spawn_task(&mut self, kind: TaskKind, cmd: std::process::Command) {
        if self.task.is_some() {
            self.set_error("Another download or install is still running.");
            return;
        }
        let id = self.id();
        match procs::spawn_streaming(id, cmd, self.proc_tx.clone(), self.wake()) {
            Ok(running) => {
                self.task = Some(Task {
                    kind,
                    running,
                    last_line: String::new(),
                    tail: VecDeque::new(),
                    cancelled: false,
                    started: Instant::now(),
                })
            }
            Err(e) => {
                self.install_queue.clear();
                self.set_error(format!("Could not start the command: {e}"));
            }
        }
    }

    fn cancel_task(&mut self) {
        if let Some(t) = self.task.as_mut() {
            t.cancelled = true;
            t.running.kill();
            self.install_queue.clear();
            self.log_line("Cancelled.".into());
        }
    }

    // ------------------------------------------------------------------ //
    // Worker
    // ------------------------------------------------------------------ //

    fn ensure_worker(&mut self) -> bool {
        if let Some(w) = self.worker.as_mut() {
            if w.is_alive() {
                return true;
            }
            self.worker = None;
        }
        if !self.engine_ready() {
            self.set_error("Install the engine first (Setup, step 3).");
            self.show_setup = true;
            return false;
        }
        match Worker::start(&self.paths, self.worker_tx.clone(), self.wake()) {
            Ok(w) => {
                self.worker = Some(w);
                self.worker_info = None;
                self.loaded_model = None;
                self.status = "Starting the engine...".into();
                true
            }
            Err(e) => {
                self.set_error(format!(
                    "Could not start the engine: {e}. Try reinstalling it in Setup."
                ));
                false
            }
        }
    }

    fn stop_worker(&mut self) {
        if let Some(mut w) = self.worker.take() {
            w.kill();
        }
        if self.job.take().is_some() {
            self.log_line("Stopped. The model will load again on the next run.".into());
        }
        self.loaded_model = None;
        self.status = "Stopped".into();
    }

    fn base_request(&self, cmd: &str, job: u64) -> Value {
        let m = self.model();
        let s = &self.settings;
        let magic_mode = match s.magic {
            MagicMode::Off => "off",
            MagicMode::Local => "local",
            MagicMode::Server => "server",
            MagicMode::Hosted => "hosted",
        };
        let references: Vec<String> = if s.mode == Mode::Edit {
            self.references
                .iter()
                .map(|r| r.path.to_string_lossy().into_owned())
                .collect()
        } else {
            Vec::new()
        };
        let palette: Vec<String> = if s.use_palette && s.mode == Mode::Create {
            s.palette
                .iter()
                .map(|c| format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2]))
                .collect()
        } else {
            Vec::new()
        };
        json!({
            "cmd": cmd,
            "job": job,
            "backend": m.backend.worker_name(),
            "model_name": m.name,
            "repo": self.variant().repo,
            "device": s.device,
            "memory": s.gpu_memory,
            "prompt": s.prompt,
            "references": references,
            "width": s.width,
            "height": s.height,
            "match_reference": s.match_reference,
            "palette": palette,
            "magic": {
                "mode": magic_mode,
                "hosted_model": s.hosted_model,
                "server_url": s.server_url,
                "server_key": self.server_key,
                "api_key": self.openrouter_key,
            },
            "hive": { "text": self.hive_text_key, "visual": self.hive_visual_key },
        })
    }

    fn validate_inputs(&mut self, need_prompt: bool) -> bool {
        self.error = None;
        let s = &self.settings;
        if need_prompt
            && s.prompt.trim().is_empty()
            && !(self.use_caption && !self.caption.trim().is_empty())
        {
            self.set_error("Write a prompt first.");
            return false;
        }
        if s.mode == Mode::Edit && self.references.is_empty() {
            self.set_error("Add at least one reference image to edit (or switch to Create).");
            return false;
        }
        if !self.variant().supported_here() {
            self.set_error("This variant does not run on this computer. Pick another one.");
            return false;
        }
        if (s.mode == Mode::Create || !s.match_reference)
            && !res::is_valid(s.width, s.height, &self.model().limits)
        {
            self.set_error("The output size is not supported by this model.");
            return false;
        }
        if s.mode == Mode::Edit {
            let l = self.model().limits;
            for (i, r) in self.references.iter().enumerate() {
                if let Some(p) = res::reference_problem(r.size[0], r.size[1], &l) {
                    self.set_error(format!("Reference image {} is {p}.", i + 1));
                    return false;
                }
            }
            let tokens: u64 = self
                .references
                .iter()
                .map(|r| res::reference_tokens(r.size[0], r.size[1], &l))
                .sum();
            if tokens > l.max_reference_tokens {
                self.set_error(format!(
                    "The reference images are too large together (~{tokens} of {} tokens). Remove one or use smaller images.",
                    l.max_reference_tokens
                ));
                return false;
            }
        }
        if self.cache_checked && self.cache_error.is_none() && !self.model_cached() {
            let v = self.variant();
            let what = if self.incomplete.contains_key(v.repo) {
                "is only partly downloaded"
            } else {
                "is not downloaded yet"
            };
            let others: Vec<&str> = self
                .model()
                .variants
                .iter()
                .filter(|o| o.supported_here() && self.cached.contains(o.repo))
                .map(|o| o.label)
                .collect();
            let hint = if others.is_empty() {
                "Download it in Setup (step 4).".to_string()
            } else {
                format!(
                    "Download it in Setup (step 4), or pick a variant you have: {}.",
                    others.join(", ")
                )
            };
            self.set_error(format!(
                "The {} variant ({}) {what}. {hint}",
                v.label, v.repo
            ));
            self.show_setup = true;
            return false;
        }
        true
    }

    /// After the download states change: report a finished download, and
    /// switch to a downloaded variant if the selected one is not downloaded.
    fn after_cache_check(&mut self) {
        let model = self.model();
        if let Some(repo) = self.just_downloaded.take() {
            if self.cached.contains(&repo) {
                self.log_line(format!("{repo}: all files are in place."));
            } else if let Some(n) = self.incomplete.get(&repo) {
                self.set_error(format!(
                    "The download of {repo} ended with {n} file(s) still missing. Click Resume download in Setup."
                ));
            }
            if self.cached.contains(&repo)
                && !self.model_cached()
                && let Some(v) = model.variants.iter().find(|v| v.repo == repo)
                && v.supported_here()
            {
                self.settings.variant = v.key.to_string();
                self.changed();
                self.log_line(format!(
                    "Selected the {} variant you just downloaded.",
                    v.label
                ));
            }
        }
        if !self.model_cached()
            && let Some(v) = model
                .variants
                .iter()
                .find(|v| v.supported_here() && self.cached.contains(v.repo))
        {
            self.log_line(format!(
                "Selected the {} variant: it is downloaded and {} is not.",
                v.label,
                self.variant().label
            ));
            self.settings.variant = v.key.to_string();
            self.changed();
        }
    }

    fn generate(&mut self) {
        if self.job.is_some() || !self.validate_inputs(true) || !self.ensure_worker() {
            return;
        }
        if self.settings.random_seed {
            self.settings.seed = random_seed();
        }
        let id = self.id();
        let mut req = self.base_request("generate", id);
        let s = &self.settings;
        req["seed"] = json!(s.seed);
        req["count"] = json!(s.count.max(1));
        req["snapback"] = json!(s.snapback);
        req["warn_on_caption_issues"] = json!(s.warn_on_caption_issues);
        req["sampler"] = json!({"steps": s.steps, "mu": s.mu, "std": s.std, "alpha": s.alpha});
        req["output_dir"] = json!(self.paths.outputs().to_string_lossy());
        if self.use_caption && !self.caption.trim().is_empty() {
            req["caption"] = json!(minify_json(&self.caption));
        }
        self.send_job(req, id, JobKind::Generate);
    }

    fn enhance(&mut self) {
        if self.job.is_some() || !self.validate_inputs(true) {
            return;
        }
        if self.settings.magic == MagicMode::Off {
            self.set_error("Pick a magic prompt option first.");
            return;
        }
        if !self.ensure_worker() {
            return;
        }
        let id = self.id();
        let mut req = self.base_request("enhance", id);
        req["seed"] = json!(if self.settings.random_seed {
            random_seed()
        } else {
            self.settings.seed
        });
        self.send_job(req, id, JobKind::Enhance);
    }

    fn send_job(&mut self, req: Value, id: u64, kind: JobKind) {
        let Some(w) = self.worker.as_mut() else {
            return;
        };
        match w.send(&req) {
            Ok(()) => {
                self.job = Some(Job {
                    id,
                    kind,
                    started: Instant::now(),
                });
                self.progress = Progress::default();
                self.status = match kind {
                    JobKind::Generate => "Starting...".into(),
                    JobKind::Enhance => "Enhancing prompt...".into(),
                };
                self.changed();
            }
            Err(e) => {
                self.worker = None;
                self.set_error(format!("The engine stopped unexpectedly ({e}). Try again."));
            }
        }
    }

    // ------------------------------------------------------------------ //
    // Events
    // ------------------------------------------------------------------ //

    fn poll(&mut self) {
        while let Ok(bg) = self.bg_rx.try_recv() {
            match bg {
                Bg::Hf(cli) => {
                    self.hf_checked = true;
                    if cli.is_none() {
                        self.login = Login::Unknown;
                        self.cache_checked = false;
                    }
                    self.hf = cli;
                }
                Bg::Login(l) => self.login = l,
                Bg::Cache(r) => {
                    self.cache_checked = true;
                    match r {
                        Ok(list) => {
                            self.cached.clear();
                            self.incomplete.clear();
                            for (repo, state) in list {
                                match state {
                                    RepoState::Complete => {
                                        self.cached.insert(repo);
                                    }
                                    RepoState::Incomplete(missing) => {
                                        self.incomplete.insert(repo, missing.len());
                                    }
                                    RepoState::Missing => {}
                                }
                            }
                            self.cache_error = None;
                            self.after_cache_check();
                        }
                        Err(e) => self.cache_error = Some(e),
                    }
                }
            }
        }

        while let Ok(ev) = self.proc_rx.try_recv() {
            match ev {
                ProcEvent::Out(id, line) | ProcEvent::Err(id, line) => {
                    if let Some(t) = self.task.as_mut().filter(|t| t.running.id == id) {
                        t.last_line = line.clone();
                        if !line.contains('%') {
                            if t.tail.len() >= 30 {
                                t.tail.pop_front();
                            }
                            t.tail.push_back(line.clone());
                        }
                    }
                    // tqdm progress lines arrive many times a second; keep the log readable.
                    let is_progress = line.contains('%') && line.contains('|');
                    if !is_progress {
                        self.log_line(line);
                    }
                }
                ProcEvent::Exit(id, ok, code) => {
                    let Some(task) = self.task.take_if(|t| t.running.id == id) else {
                        continue;
                    };
                    match (&task.kind, ok) {
                        (TaskKind::InstallEngine, true) => self.next_install_step(),
                        (TaskKind::InstallEngine, false) => {
                            self.install_queue.clear();
                            self.set_error(format!(
                                "Engine install failed ({}). See the log for details.",
                                exit_text(code)
                            ));
                        }
                        (TaskKind::Download(repo), true) => {
                            self.download_watch = None;
                            self.log_line(format!("Downloaded {repo}. Checking the files..."));
                            self.just_downloaded = Some(repo.clone());
                            self.refresh_hf();
                        }
                        (TaskKind::Download(repo), false) => {
                            self.download_watch = None;
                            if task.cancelled {
                                self.log_line(format!(
                                    "Download of {repo} stopped. Click Resume download to continue where it left off."
                                ));
                                self.refresh_hf();
                                continue;
                            }
                            let output: Vec<&str> = task.tail.iter().map(String::as_str).collect();
                            let hint = download_failure_hint(&output, &self.login);
                            self.set_error(format!(
                                "Download of {repo} failed ({}). {hint}",
                                exit_text(code)
                            ));
                            self.refresh_hf();
                        }
                        (TaskKind::InstallHfCli, true) => {
                            self.log_line("Hugging Face CLI installed.".into());
                            self.refresh_hf();
                        }
                        (TaskKind::InstallHfCli, false) => {
                            self.set_error("Installing the Hugging Face CLI failed. See the log.")
                        }
                    }
                }
            }
        }

        while let Ok(ev) = self.worker_rx.try_recv() {
            match ev {
                WorkerEvent::Log(line) => self.log_line(line),
                WorkerEvent::Json(v) => self.on_worker_event(v),
            }
        }

        if let Some(w) = self.worker.as_mut()
            && !w.is_alive()
        {
            self.worker = None;
            self.loaded_model = None;
            if self.job.take().is_some() {
                self.set_error(
                        "The engine stopped while working (it may have run out of memory). See the log.",
                    );
            }
            self.status = "Engine stopped".into();
        }
    }

    fn on_worker_event(&mut self, v: Value) {
        let event = v["event"].as_str().unwrap_or_default();
        let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        match event {
            "ready" => {
                let mut desc = format!("Engine ready: torch {}", text("torch"));
                if v["cuda"].as_bool() == Some(true) {
                    desc.push_str(&format!(", GPU: {}", v["gpus"]));
                } else if v["mps"].as_bool() == Some(true) {
                    desc.push_str(", Apple Silicon (MPS)");
                } else {
                    desc.push_str(", CPU only (this will be very slow)");
                }
                if let Some(e) = v["package_error"].as_str() {
                    desc.push_str(&format!(". Model code missing: {e}"));
                }
                self.log_line(desc);
                self.worker_info = Some(v);
            }
            "fatal" => {
                self.log_line(text("trace"));
                self.set_error(format!(
                    "{} Reinstall the engine in Setup.",
                    text("message")
                ));
                self.stop_worker();
            }
            "status" => {
                self.status = text("message");
                if !v["quiet"].as_bool().unwrap_or(false) {
                    self.log_line(self.status.clone());
                }
            }
            "log" => self.log_line(text("message")),
            "loaded" => self.loaded_model = Some(format!("{} on {}", text("repo"), text("device"))),
            "unloaded" => self.loaded_model = None,
            "progress" => {
                let n = |k: &str| v[k].as_u64().unwrap_or(0) as u32;
                self.progress = Progress {
                    step: n("step"),
                    steps: n("steps"),
                    image: n("image"),
                    images: n("images"),
                };
            }
            "enhanced" => {
                self.caption = pretty_json(&text("caption"));
                if self
                    .job
                    .as_ref()
                    .is_some_and(|j| j.kind == JobKind::Enhance)
                {
                    self.use_caption = true;
                }
            }
            "image" => {
                let path = PathBuf::from(text("path"));
                match self.load_output(&path) {
                    Ok(mut img) => {
                        img.seed = v["seed"].as_u64();
                        img.caption = v["caption"].as_str().map(str::to_string);
                        img.seconds = v["seconds"].as_f64();
                        if img.prompt.is_none() {
                            img.prompt = Some(self.settings.prompt.clone());
                        }
                        self.gallery.insert(0, img);
                        self.select(0);
                        self.log_line(format!("Saved {}", path.display()));
                    }
                    Err(e) => self.set_error(format!("Could not open the result: {e}")),
                }
            }
            "done" => {
                let id = v["job"].as_u64();
                if let Some(job) = self.job.take_if(|j| Some(j.id) == id) {
                    self.status = format!("Done in {:.0}s", job.started.elapsed().as_secs_f32());
                }
            }
            "error" => {
                let id = v["job"].as_u64();
                if self.job.as_ref().is_some_and(|j| Some(j.id) == id) {
                    self.job = None;
                }
                self.status = "Failed".into();
                self.set_error(text("message"));
            }
            _ => self.log_line(v.to_string()),
        }
    }

    // ------------------------------------------------------------------ //
    // Images
    // ------------------------------------------------------------------ //

    fn texture(&self, name: &str, img: &image::DynamicImage, max: u32) -> TextureHandle {
        let img = if img.width() > max || img.height() > max {
            img.resize(max, max, image::imageops::FilterType::Triangle)
        } else {
            img.clone()
        };
        let rgba = img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        self.ctx.load_texture(name, color, TextureOptions::LINEAR)
    }

    fn load_output(&self, path: &Path) -> anyhow::Result<OutImage> {
        let img = image::open(path)?;
        let thumb = self.texture(&format!("thumb:{}", path.display()), &img, 192);
        let mut out = OutImage {
            path: path.to_path_buf(),
            seed: None,
            caption: None,
            prompt: None,
            size: [img.width(), img.height()],
            seconds: None,
            thumb,
        };
        if let Ok(meta) = std::fs::read_to_string(path.with_extension("json"))
            && let Ok(v) = serde_json::from_str::<Value>(&meta)
        {
            out.seed = v["seed"].as_u64();
            out.caption = v["caption"].as_str().map(str::to_string);
            out.prompt = v["prompt"].as_str().map(str::to_string);
            out.seconds = v["seconds"].as_f64();
        }
        Ok(out)
    }

    fn load_existing_outputs(&mut self) {
        let Ok(entries) = std::fs::read_dir(self.paths.outputs()) else {
            return;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")))
            .collect();
        files.sort();
        files.reverse();
        for p in files.into_iter().take(60) {
            if let Ok(img) = self.load_output(&p) {
                self.gallery.push(img);
            }
        }
    }

    fn select(&mut self, index: usize) {
        self.selected = Some(index);
        self.viewer = None;
        if let Some(item) = self.gallery.get(index) {
            let path = item.path.clone();
            match image::open(&path) {
                Ok(img) => {
                    let tex = self.texture(&format!("view:{}", path.display()), &img, 4096);
                    self.viewer = Some((path, tex));
                }
                Err(e) => self.set_error(format!("Could not open {}: {e}", path.display())),
            }
        }
    }

    fn add_reference(&mut self, path: PathBuf) {
        if self.references.len() >= self.model().features.max_reference_images {
            self.set_error(format!(
                "Up to {} reference images are supported.",
                self.model().features.max_reference_images
            ));
            return;
        }
        match image::open(&path) {
            Ok(img) => {
                let thumb = self.texture(&format!("ref:{}", path.display()), &img, 160);
                self.references.push(RefImage {
                    size: [img.width(), img.height()],
                    path,
                    thumb,
                });
                if self.settings.mode != Mode::Edit {
                    self.settings.mode = Mode::Edit;
                    self.changed();
                }
            }
            Err(e) => self.set_error(format!("Could not open {}: {e}", path.display())),
        }
    }

    fn handle_drops(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in dropped {
            if is_image(&p) {
                self.add_reference(p);
            }
        }
    }

    // ------------------------------------------------------------------ //
    // UI
    // ------------------------------------------------------------------ //

    fn top_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.label(RichText::new("🎨").color(p.accent).size(20.0));
            ui.label(RichText::new("RustMediaGenerator").strong().size(17.0));
            ui.add_space(16.0);

            let model = self.model();
            egui::ComboBox::from_id_salt("model")
                .selected_text(model.name)
                .width(170.0)
                .show_ui(ui, |ui| {
                    for m in models::MODELS {
                        if ui
                            .selectable_label(m.id == model.id, m.name)
                            .on_hover_text(m.summary)
                            .clicked()
                        {
                            self.settings.model_id = m.id.to_string();
                            self.settings.variant = m.variants[0].key.to_string();
                            self.dirty_settings = true;
                        }
                    }
                });
            let variant = self.variant();
            egui::ComboBox::from_id_salt("variant")
                .selected_text(variant.label)
                .width(150.0)
                .show_ui(ui, |ui| {
                    for v in self.model().variants {
                        let label = format!("{}  ·  {}", v.label, v.download);
                        let resp = ui
                            .add_enabled(
                                v.supported_here(),
                                egui::Button::selectable(v.key == variant.key, label),
                            )
                            .on_hover_text(v.note)
                            .on_disabled_hover_text(format!(
                                "{} Not available on this computer.",
                                v.note
                            ));
                        if resp.clicked() {
                            self.settings.variant = v.key.to_string();
                            self.dirty_settings = true;
                        }
                    }
                })
                .response
                .on_hover_text("Precision / quantization of the weights");

            ui.add_space(8.0);
            self.status_pills(ui, p);

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(egui::Button::new("⚙  Setup").selected(self.show_setup))
                    .clicked()
                {
                    self.show_setup = !self.show_setup;
                }
                ui.add_space(6.0);
                let mut theme = self.settings.theme;
                for (choice, icon, tip) in [
                    (ThemeChoice::Dark, "🌙", "Dark"),
                    (ThemeChoice::Light, "☀", "Light"),
                    (ThemeChoice::System, "🖥", "Follow system"),
                ] {
                    if ui
                        .selectable_label(theme == choice, icon)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        theme = choice;
                    }
                }
                if theme != self.settings.theme {
                    self.settings.theme = theme;
                    theme::apply_choice(ui.ctx(), theme);
                    self.changed();
                }
            });
        });
    }

    fn status_pills(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let (hf_ok, hf_text) = match (&self.hf, self.hf_checked) {
            (Some(cli), _) => (Some(true), format!("hf {}", cli.version)),
            (None, true) => (Some(false), "hf CLI missing".into()),
            (None, false) => (None, "checking hf...".into()),
        };
        let (login_ok, login_text) = match &self.login {
            Login::LoggedIn(u) => (Some(true), format!("signed in: {u}")),
            Login::LoggedOut => (Some(false), "not signed in".into()),
            Login::Unknown => (None, "sign-in unknown".into()),
            Login::Error(_) => (Some(false), "sign-in check failed".into()),
        };
        let engine_ok = self.engine_ready();
        let cached = self.model_cached();
        let mut open_setup = false;
        for (ok, text, tip) in [
            (hf_ok, hf_text, "Hugging Face CLI on this computer"),
            (
                login_ok,
                login_text,
                "The app does not sign in for you: run `hf auth login` in a terminal",
            ),
            (
                Some(engine_ok),
                if engine_ok {
                    "engine ready".into()
                } else {
                    "engine not installed".into()
                },
                "Local Python runtime for the model",
            ),
            (
                if self.cache_checked {
                    Some(cached)
                } else {
                    None
                },
                if cached {
                    "model downloaded".into()
                } else {
                    "model not downloaded".into()
                },
                "Weights in your Hugging Face cache",
            ),
        ] {
            if pill(ui, p, ok, &text).on_hover_text(tip).clicked() {
                open_setup = true;
            }
        }
        if open_setup {
            self.show_setup = true;
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let model = self.model();
        // Mode switch
        ui.horizontal(|ui| {
            let full = ui.available_width();
            for (mode, label) in [(Mode::Create, "✨  Create"), (Mode::Edit, "✏  Edit")] {
                let selected = self.settings.mode == mode;
                let enabled = match mode {
                    Mode::Create => model.features.text_to_image,
                    Mode::Edit => model.features.edit,
                };
                let text = if selected {
                    RichText::new(label).strong().color(p.accent_text)
                } else {
                    RichText::new(label)
                };
                let mut b = egui::Button::new(text).min_size(Vec2::new(full / 2.0 - 6.0, 34.0));
                if selected {
                    b = b.fill(p.accent);
                }
                if ui.add_enabled(enabled, b).clicked() {
                    self.settings.mode = mode;
                    self.changed();
                }
            }
        });
        ui.add_space(4.0);

        // Prompt
        card(ui, p, "Prompt", |ui| {
            let hint = match self.settings.mode {
                Mode::Create => {
                    "Describe the image. Plain text works; JSON captions give the most control."
                }
                Mode::Edit => {
                    "Describe one change, e.g. \"change the coat to deep green, keep everything else the same\". Refer to images as image 1, image 2..."
                }
            };
            let r = ui.add(
                TextEdit::multiline(&mut self.settings.prompt)
                    .hint_text(hint)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            if r.changed() {
                self.changed();
            }
        });

        if self.settings.mode == Mode::Edit {
            self.references_card(ui, p);
        }
        self.magic_card(ui, p);
        self.size_card(ui, p);
        if self.settings.mode == Mode::Create && model.features.color_palette {
            self.palette_card(ui, p);
        }
        self.seed_card(ui, p);
        self.advanced_card(ui, p);
    }

    fn references_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let l = self.model().limits;
        let max = self.model().features.max_reference_images;
        card(ui, p, "Reference images", |ui| {
            ui.label(
                RichText::new("The first image is the one being edited. Add more to combine a subject, product or style. Drag files onto the window to add them.")
                    .small()
                    .color(p.muted),
            );
            let mut action: Option<(usize, i32)> = None;
            for (i, r) in self.references.iter().enumerate() {
                Frame::new()
                    .fill(p.bg)
                    .corner_radius(8)
                    .inner_margin(6)
                    .stroke(Stroke::new(1.0, p.border))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Image::from_texture(&r.thumb)
                                    .fit_to_exact_size(Vec2::splat(52.0))
                                    .corner_radius(6),
                            );
                            ui.vertical(|ui| {
                                ui.label(RichText::new(format!("image {}", i + 1)).strong());
                                let name = r
                                    .path
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_default();
                                ui.label(
                                    RichText::new(format!("{name} · {}x{}", r.size[0], r.size[1]))
                                        .small()
                                        .color(p.muted),
                                );
                                if let Some(problem) =
                                    res::reference_problem(r.size[0], r.size[1], &l)
                                {
                                    ui.label(
                                        RichText::new(format!("⚠ {problem}")).small().color(p.bad),
                                    );
                                }
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("✖").on_hover_text("Remove").clicked() {
                                    action = Some((i, 0));
                                }
                                if ui
                                    .add_enabled(
                                        i + 1 < self.references.len(),
                                        egui::Button::new("⬇").small(),
                                    )
                                    .clicked()
                                {
                                    action = Some((i, 1));
                                }
                                if ui
                                    .add_enabled(i > 0, egui::Button::new("⬆").small())
                                    .clicked()
                                {
                                    action = Some((i, -1));
                                }
                            });
                        });
                    });
            }
            match action {
                Some((i, 0)) => {
                    self.references.remove(i);
                }
                Some((i, d)) => {
                    let j = (i as i32 + d) as usize;
                    self.references.swap(i, j);
                }
                None => {}
            }
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        self.references.len() < max,
                        egui::Button::new("➕ Add images…"),
                    )
                    .clicked()
                    && let Some(files) = rfd::FileDialog::new()
                        .add_filter("Images", IMAGE_EXTS)
                        .set_title("Choose reference images")
                        .pick_files()
                {
                    for f in files {
                        self.add_reference(f);
                    }
                }
                if !self.references.is_empty() && ui.button("Clear").clicked() {
                    self.references.clear();
                }
            });
            if !self.references.is_empty() {
                let tokens: u64 = self
                    .references
                    .iter()
                    .map(|r| res::reference_tokens(r.size[0], r.size[1], &l))
                    .sum();
                let color = if tokens > l.max_reference_tokens {
                    p.bad
                } else {
                    p.muted
                };
                ui.label(
                    RichText::new(format!(
                        "Reference budget: ~{tokens} / {} tokens",
                        l.max_reference_tokens
                    ))
                    .small()
                    .color(color),
                );
            }
        });
    }

    fn magic_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let f = self.model().features;
        card(ui, p, "Magic prompt (prompt enhancer)", |ui| {
            ui.label(
                RichText::new("Rewrites your prompt into the structured JSON caption the model understands best.")
                    .small()
                    .color(p.muted),
            );
            let label = |m: MagicMode| match m {
                MagicMode::Off => "Off: use my prompt as written",
                MagicMode::Local => "Local (qwen3-vl-lora, no key, private)",
                MagicMode::Server => "Server (vLLM / OpenAI-compatible URL)",
                MagicMode::Hosted => "Hosted via OpenRouter (needs key)",
            };
            let mut magic = self.settings.magic;
            egui::ComboBox::from_id_salt("magic")
                .selected_text(label(magic))
                .width(ui.available_width() - 8.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut magic, MagicMode::Off, label(MagicMode::Off));
                    if f.magic_prompt_local {
                        ui.selectable_value(&mut magic, MagicMode::Local, label(MagicMode::Local));
                    }
                    if f.magic_prompt_server {
                        ui.selectable_value(
                            &mut magic,
                            MagicMode::Server,
                            label(MagicMode::Server),
                        );
                    }
                    if !f.magic_prompt_hosted.is_empty() {
                        ui.selectable_value(
                            &mut magic,
                            MagicMode::Hosted,
                            label(MagicMode::Hosted),
                        );
                    }
                });
            if magic != self.settings.magic {
                self.settings.magic = magic;
                self.changed();
            }
            match magic {
                MagicMode::Local => {
                    ui.label(RichText::new("Runs on the model's own text encoder. Slower, but needs no extra memory and nothing leaves this computer.").small().color(p.muted));
                }
                MagicMode::Server => {
                    ui.horizontal(|ui| {
                        ui.label("URL");
                        if ui
                            .add(
                                TextEdit::singleline(&mut self.settings.server_url)
                                    .desired_width(f32::INFINITY),
                            )
                            .changed()
                        {
                            self.dirty_settings = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Key");
                        ui.add(
                            TextEdit::singleline(&mut self.server_key)
                                .password(true)
                                .hint_text("optional, this session only")
                                .desired_width(f32::INFINITY),
                        );
                    });
                    ui.label(RichText::new("Serve Qwen3-VL-8B-Instruct with the magic_prompt_lora adapter (see the model's prompting guide). Your prompt and images are sent to that server.").small().color(p.muted));
                }
                MagicMode::Hosted => {
                    ui.horizontal(|ui| {
                        ui.label("Model");
                        let mut hosted = self.settings.hosted_model.clone();
                        egui::ComboBox::from_id_salt("hosted")
                            .selected_text(&hosted)
                            .show_ui(ui, |ui| {
                                for h in f.magic_prompt_hosted {
                                    ui.selectable_value(&mut hosted, h.to_string(), *h);
                                }
                            });
                        if hosted != self.settings.hosted_model {
                            self.settings.hosted_model = hosted;
                            self.dirty_settings = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Key");
                        ui.add(
                            TextEdit::singleline(&mut self.openrouter_key)
                                .password(true)
                                .hint_text("OpenRouter key, this session only")
                                .desired_width(f32::INFINITY),
                        );
                    });
                    ui.label(RichText::new("Your prompt and reference images are sent to OpenRouter and the model provider. The key is never saved.").small().color(p.warn));
                }
                MagicMode::Off => {}
            }
            ui.horizontal(|ui| {
                let busy = self.job.is_some();
                if ui
                    .add_enabled(!busy && magic != MagicMode::Off, egui::Button::new("✨ Enhance now"))
                    .on_hover_text("Expand the prompt and show the caption so you can review or edit it before generating")
                    .clicked()
                {
                    self.enhance();
                }
                if !self.caption.is_empty() && ui.button("Clear caption").clicked() {
                    self.caption.clear();
                    self.use_caption = false;
                }
            });
            if !self.caption.is_empty() || self.use_caption {
                ui.checkbox(
                    &mut self.use_caption,
                    "Generate from this caption (skips the magic prompt)",
                );
                ScrollArea::vertical()
                    .id_salt("caption")
                    .max_height(200.0)
                    .show(ui, |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.caption)
                                .code_editor()
                                .desired_rows(6)
                                .desired_width(f32::INFINITY),
                        );
                    });
            }
        });
    }

    fn size_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let model = self.model();
        let l = model.limits;
        card(ui, p, "Output size", |ui| {
            if self.settings.mode == Mode::Edit {
                if ui
                    .checkbox(&mut self.settings.match_reference, "Same size as image 1")
                    .on_hover_text(
                        "The edit comes back at exactly the first reference image's size",
                    )
                    .changed()
                {
                    self.dirty_settings = true;
                }
                if self.settings.match_reference {
                    if let Some(r) = self.references.first() {
                        ui.label(RichText::new(format!("{} x {}", r.size[0], r.size[1])).strong());
                    } else {
                        ui.label(RichText::new("Add a reference image").color(p.muted));
                    }
                    return;
                }
            }
            let current = model
                .presets
                .iter()
                .find(|pr| pr.width == self.settings.width && pr.height == self.settings.height);
            let mut picked: Option<(u32, u32)> = None;
            egui::ComboBox::from_id_salt("preset")
                .selected_text(current.map(|c| c.name).unwrap_or("Custom"))
                .width(ui.available_width() - 8.0)
                .show_ui(ui, |ui| {
                    for pr in model.presets {
                        let text = format!("{}  ·  {} x {}", pr.name, pr.width, pr.height);
                        if ui.selectable_label(Some(pr) == current, text).clicked() {
                            picked = Some((pr.width, pr.height));
                        }
                    }
                });
            ui.horizontal(|ui| {
                ui.label("W");
                let rw = ui.add(TextEdit::singleline(&mut self.width_text).desired_width(64.0));
                if ui
                    .button("↔")
                    .on_hover_text("Swap width and height")
                    .clicked()
                {
                    picked = Some((self.settings.height, self.settings.width));
                }
                ui.label("H");
                let rh = ui.add(TextEdit::singleline(&mut self.height_text).desired_width(64.0));
                ui.label(
                    RichText::new(res::aspect_label(self.settings.width, self.settings.height))
                        .color(p.muted),
                );
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                if rw.lost_focus() || (rw.has_focus() && enter) {
                    self.commit_side(true);
                }
                if rh.lost_focus() || (rh.has_focus() && enter) {
                    self.commit_side(false);
                }
            });
            if let Some((w, h)) = picked {
                let (w, h) = res::clamp_pair(w as i64, h as i64, &l);
                self.set_size(w, h, None);
            }
            let (wlo, whi) = res::range_for(self.settings.height, &l);
            let (hlo, hhi) = res::range_for(self.settings.width, &l);
            ui.label(
                RichText::new(format!(
                    "Width {wlo}–{whi}, height {hlo}–{hhi} · multiples of {} · up to {} MP · up to {}:1",
                    l.multiple,
                    l.max_area / 1_000_000,
                    l.max_ratio
                ))
                .small()
                .color(p.muted),
            );
            if let Some(note) = &self.size_note {
                ui.label(RichText::new(note).small().color(p.warn));
            }
        });
    }

    /// Clamp what was typed into one field to the model's limits.
    fn commit_side(&mut self, width: bool) {
        let l = self.model().limits;
        let (text, current, other) = if width {
            (&self.width_text, self.settings.width, self.settings.height)
        } else {
            (&self.height_text, self.settings.height, self.settings.width)
        };
        let typed = res::parse_typed(text).unwrap_or(current as i64);
        let value = res::clamp_side(typed, other, &l);
        let note = (typed != value as i64)
            .then(|| format!("{typed} isn't supported here, so it was set to {value}."));
        if width {
            self.set_size(value, other, note);
        } else {
            self.set_size(other, value, note);
        }
    }

    fn set_size(&mut self, w: u32, h: u32, note: Option<String>) {
        self.settings.width = w;
        self.settings.height = h;
        self.width_text = w.to_string();
        self.height_text = h.to_string();
        self.size_note = note;
        self.changed();
    }

    fn palette_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        card(ui, p, "Color palette", |ui| {
            if ui
                .checkbox(&mut self.settings.use_palette, "Steer the image's colors")
                .on_hover_text("Adds color_palette to the caption's style description (needs a JSON caption: keep magic prompt on, or write JSON)")
                .changed()
            {
                self.dirty_settings = true;
            }
            if !self.settings.use_palette {
                return;
            }
            let mut remove = None;
            ui.horizontal_wrapped(|ui| {
                for (i, c) in self.settings.palette.iter_mut().enumerate() {
                    let r = egui::color_picker::color_edit_button_srgb(ui, c);
                    if r.changed() {
                        self.dirty_settings = true;
                    }
                    r.context_menu(|ui| {
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if self.settings.palette.len() < 16 && ui.small_button("➕").clicked() {
                    self.settings.palette.push([0x88, 0x88, 0x88]);
                    self.dirty_settings = true;
                }
                if !self.settings.palette.is_empty()
                    && ui
                        .small_button("−")
                        .on_hover_text("Remove the last color")
                        .clicked()
                {
                    self.settings.palette.pop();
                    self.dirty_settings = true;
                }
            });
            if let Some(i) = remove {
                self.settings.palette.remove(i);
                self.dirty_settings = true;
            }
            ui.label(
                RichText::new("Up to 16 colors. Right-click a color to remove it.")
                    .small()
                    .color(p.muted),
            );
        });
    }

    fn seed_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        card(ui, p, "Seed and count", |ui| {
            ui.horizontal(|ui| {
                ui.label("Seed");
                let r = ui.add_enabled(
                    !self.settings.random_seed,
                    egui::DragValue::new(&mut self.settings.seed).range(0..=u32::MAX as u64),
                );
                if r.changed() {
                    self.dirty_settings = true;
                }
                if ui.button("🎲").on_hover_text("New random seed").clicked() {
                    self.settings.seed = random_seed();
                    self.dirty_settings = true;
                }
                if ui
                    .checkbox(&mut self.settings.random_seed, "Random")
                    .changed()
                {
                    self.dirty_settings = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Images");
                if ui
                    .add(egui::DragValue::new(&mut self.settings.count).range(1..=16))
                    .changed()
                {
                    self.dirty_settings = true;
                }
                ui.label(
                    RichText::new("one per seed, counting up")
                        .small()
                        .color(p.muted),
                );
            });
        });
    }

    fn advanced_card(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let model = self.model();
        egui::CollapsingHeader::new(RichText::new("Advanced").strong())
            .id_salt("advanced")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Device");
                    let mut dev = self.settings.device.clone();
                    egui::ComboBox::from_id_salt("device").selected_text(&dev).show_ui(ui, |ui| {
                        for d in ["auto", "cuda", "mps", "cpu"] {
                            ui.selectable_value(&mut dev, d.to_string(), d);
                        }
                    });
                    if dev != self.settings.device {
                        self.settings.device = dev;
                        self.dirty_settings = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("GPU memory");
                    let mut mem = self.settings.gpu_memory.clone();
                    let label = |m: &str| match m {
                        "gpu" => "Keep all on GPU",
                        "low" => "Lowest VRAM",
                        _ => "Auto",
                    };
                    egui::ComboBox::from_id_salt("gpu_memory")
                        .selected_text(label(&mem))
                        .show_ui(ui, |ui| {
                            for (m, tip) in [
                                ("auto", "Moves the text encoder, image model and VAE between RAM and the GPU when they don't all fit, and streams layers that don't fit at all. Runs nf4 on 8 GB GPUs."),
                                ("gpu", "Loads everything onto the GPU and keeps it there. Fastest, but needs enough VRAM for the whole model (about 12 GB for nf4, plus room to work)."),
                                ("low", "Keeps one part on the GPU at a time and streams its layers. Slowest; for GPUs with little free memory."),
                            ] {
                                ui.selectable_value(&mut mem, m.to_string(), label(m)).on_hover_text(tip);
                            }
                        })
                        .response
                        .on_hover_text("How the model uses VRAM on NVIDIA/AMD GPUs. Changing it reloads the model.");
                    if mem != self.settings.gpu_memory {
                        self.settings.gpu_memory = mem;
                        self.dirty_settings = true;
                    }
                });
                if model.features.snapback
                    && ui
                        .checkbox(&mut self.settings.snapback, "Snapback (keep unedited pixels exact)")
                        .on_hover_text("Restores pixels the edit didn't change from image 1, so they don't drift over repeated edits. Turn off for subtle whole-image restyles.")
                        .changed()
                {
                    self.dirty_settings = true;
                }
                if model.features.caption_check
                    && ui
                        .checkbox(&mut self.settings.warn_on_caption_issues, "Only warn when a JSON caption fails the schema check")
                        .changed()
                {
                    self.dirty_settings = true;
                }
                ui.separator();
                ui.label(RichText::new(format!("Sampler: {} (no guidance)", model.sampler.preset)).strong());
                egui::Grid::new("sampler").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    let mut changed = false;
                    ui.label("Steps");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.steps).range(1..=100)).changed();
                    ui.end_row();
                    ui.label("mu");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.mu).speed(0.01).range(-5.0..=5.0)).changed();
                    ui.end_row();
                    ui.label("std");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.std).speed(0.01).range(0.01..=10.0)).changed();
                    ui.end_row();
                    ui.label("alpha");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.alpha).speed(0.01).range(0.0..=2.0)).changed();
                    ui.end_row();
                    if changed {
                        self.dirty_settings = true;
                    }
                });
                if ui.small_button("Reset to preset").clicked() {
                    let s = model.sampler;
                    self.settings.steps = s.steps;
                    self.settings.mu = s.mu;
                    self.settings.std = s.std;
                    self.settings.alpha = s.alpha;
                    self.dirty_settings = true;
                }
                if model.features.hive_safety {
                    ui.separator();
                    ui.label(RichText::new("Safety screening (Hive)").strong());
                    ui.label(RichText::new("Optional. Screens prompts and images with Hive. Keys are kept for this session only; HIVE_TEXT_MODERATION_KEY / HIVE_VISUAL_MODERATION_KEY also work.").small().color(p.muted));
                    ui.add(TextEdit::singleline(&mut self.hive_text_key).password(true).hint_text("Text moderation key"));
                    ui.add(TextEdit::singleline(&mut self.hive_visual_key).password(true).hint_text("Visual moderation key"));
                }
                ui.separator();
                let can_unload = self.job.is_none() && self.loaded_model.is_some();
                if ui
                    .add_enabled(can_unload, egui::Button::new("Unload model (free memory)"))
                    .clicked()
                    && let Some(w) = self.worker.as_mut()
                {
                    let _ = w.send(&json!({"cmd": "unload"}));
                }
            });
    }

    fn generate_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let busy = self.job.is_some();
        ui.add_space(6.0);
        if busy {
            let b = egui::Button::new(RichText::new("⏹  Stop").strong().size(16.0))
                .min_size(Vec2::new(ui.available_width(), 42.0));
            if ui
                .add(b)
                .on_hover_text("Stops the engine; the model loads again next time")
                .clicked()
            {
                self.stop_worker();
            }
        } else {
            let label = match self.settings.mode {
                Mode::Create => "Generate",
                Mode::Edit => "Apply edit",
            };
            let b = egui::Button::new(
                RichText::new(label)
                    .strong()
                    .size(16.0)
                    .color(p.accent_text),
            )
            .fill(p.accent)
            .min_size(Vec2::new(ui.available_width(), 42.0));
            let shortcut = ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
            if ui.add(b).on_hover_text("Ctrl/Cmd + Enter").clicked() || shortcut {
                self.generate();
            }
        }
        ui.add_space(4.0);
    }

    fn viewer(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let Some(index) = self.selected.filter(|i| *i < self.gallery.len()) else {
            self.empty_state(ui, p);
            return;
        };
        let mut action = None;
        ui.horizontal(|ui| {
            let item = &self.gallery[index];
            let mut info = format!("{} x {}", item.size[0], item.size[1]);
            if let Some(seed) = item.seed {
                info.push_str(&format!("  ·  seed {seed}"));
            }
            if let Some(s) = item.seconds {
                info.push_str(&format!("  ·  {s:.0}s"));
            }
            ui.label(RichText::new(info).color(p.muted));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("📂 Show in folder").clicked() {
                    action = Some("folder");
                }
                if ui.button("💾 Save as…").clicked() {
                    action = Some("save");
                }
                if item.caption.is_some() && ui.button("Copy caption").clicked() {
                    action = Some("caption");
                }
                if item.prompt.is_some()
                    && ui
                        .button("Reuse prompt")
                        .on_hover_text("Puts this image's prompt and seed back into the form")
                        .clicked()
                {
                    action = Some("reuse");
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("✏ Edit this image").color(p.accent_text))
                            .fill(p.accent),
                    )
                    .on_hover_text("Use the result as image 1 for the next edit")
                    .clicked()
                {
                    action = Some("edit");
                }
            });
        });
        let item_path = self.gallery[index].path.clone();
        match action {
            Some("folder") => {
                let _ = open::that_detached(item_path.parent().unwrap_or(&self.paths.outputs()));
            }
            Some("save") => {
                if let Some(dest) = rfd::FileDialog::new()
                    .set_file_name(item_path.file_name().unwrap_or_default().to_string_lossy())
                    .add_filter("PNG", &["png"])
                    .save_file()
                    && let Err(e) = std::fs::copy(&item_path, &dest)
                {
                    self.set_error(format!("Could not save: {e}"));
                }
            }
            Some("caption") => {
                if let Some(c) = &self.gallery[index].caption {
                    ui.ctx().copy_text(pretty_json(c));
                }
            }
            Some("reuse") => {
                let item = &self.gallery[index];
                if let Some(pr) = &item.prompt {
                    self.settings.prompt = pr.clone();
                }
                if let Some(seed) = item.seed {
                    self.settings.seed = seed;
                    self.settings.random_seed = false;
                }
                self.changed();
            }
            Some("edit") => {
                self.references.clear();
                self.add_reference(item_path.clone());
                self.settings.mode = Mode::Edit;
                self.settings.match_reference = true;
                self.settings.prompt.clear();
                self.caption.clear();
                self.use_caption = false;
                self.changed();
            }
            _ => {}
        }
        if let Some((_, tex)) = &self.viewer {
            let avail = ui.available_size();
            let size = tex.resolution_vec2();
            let scale = (avail.x / size.x).min(avail.y / size.y).min(1.0);
            ui.centered_and_justified(|ui| {
                ui.add(
                    egui::Image::from_texture(tex)
                        .fit_to_exact_size(size * scale)
                        .corner_radius(10),
                );
            });
        }
    }

    fn empty_state(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.18);
            ui.label(RichText::new("🎨").size(48.0).color(p.accent));
            ui.label(RichText::new("Create or edit images on your own computer").size(22.0).strong());
            ui.add_space(4.0);
            ui.label(RichText::new("Write a prompt on the left and press Generate, or drop an image here to edit it.").color(p.muted));
            ui.add_space(18.0);
            let steps = [
                (self.hf.is_some(), "Hugging Face CLI found"),
                (matches!(self.login, Login::LoggedIn(_)), "Signed in with `hf auth login` (you do this in a terminal)"),
                (self.engine_ready(), "Engine installed"),
                (self.model_cached(), "Model downloaded"),
            ];
            if steps.iter().any(|(ok, _)| !ok) {
                Frame::new().fill(p.card).corner_radius(12).inner_margin(16).stroke(Stroke::new(1.0, p.border)).show(ui, |ui| {
                    ui.set_max_width(420.0);
                    ui.label(RichText::new("Getting started").strong());
                    for (ok, text) in steps {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(if ok { "✔" } else { "○" }).color(if ok { p.ok } else { p.muted }));
                            ui.label(text);
                        });
                    }
                    if ui.button("Open setup").clicked() {
                        self.show_setup = true;
                    }
                });
            }
        });
    }

    fn gallery_strip(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let mut clicked = None;
        ScrollArea::horizontal().id_salt("gallery").show(ui, |ui| {
            ui.horizontal(|ui| {
                for (i, item) in self.gallery.iter().enumerate() {
                    let selected = self.selected == Some(i);
                    let stroke = if selected {
                        Stroke::new(2.0, p.accent)
                    } else {
                        Stroke::new(1.0, p.border)
                    };
                    let r = Frame::new()
                        .stroke(stroke)
                        .corner_radius(8)
                        .inner_margin(2)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Image::from_texture(&item.thumb)
                                    .fit_to_exact_size(Vec2::splat(76.0))
                                    .corner_radius(6)
                                    .sense(egui::Sense::click()),
                            )
                        });
                    let resp = r
                        .inner
                        .on_hover_text(item.prompt.clone().unwrap_or_default());
                    if resp.clicked() {
                        clicked = Some(i);
                    }
                }
            });
        });
        if let Some(i) = clicked {
            self.select(i);
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            if let Some(job) = &self.job {
                ui.spinner();
                let pr = &self.progress;
                if pr.steps > 0 {
                    let frac = pr.step as f32 / pr.steps as f32;
                    let text = if pr.images > 1 {
                        format!(
                            "image {}/{} · step {}/{}",
                            pr.image, pr.images, pr.step, pr.steps
                        )
                    } else {
                        format!("step {}/{}", pr.step, pr.steps)
                    };
                    ui.add(egui::ProgressBar::new(frac).text(text).desired_width(260.0));
                }
                ui.label(RichText::new(&self.status).color(p.muted));
                ui.label(
                    RichText::new(format!("{:.0}s", job.started.elapsed().as_secs_f32()))
                        .color(p.muted),
                );
            } else if let Some(task) = &self.task {
                ui.spinner();
                let what = match &task.kind {
                    TaskKind::Download(r) => format!("Downloading {r}"),
                    TaskKind::InstallEngine => "Installing engine".into(),
                    TaskKind::InstallHfCli => "Installing Hugging Face CLI".into(),
                };
                ui.label(RichText::new(what).strong());
                if let Some((done, total)) = self.download_progress() {
                    let frac = (done as f32 / total as f32).min(0.99);
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("{} of ~{}", gb(done), gb(total)))
                            .desired_width(220.0),
                    );
                } else {
                    ui.label(
                        RichText::new(truncate(&task.last_line, 110))
                            .color(p.muted)
                            .monospace(),
                    );
                }
            } else if let Some(err) = &self.error {
                ui.label(RichText::new(format!("⚠ {}", truncate(err, 160))).color(p.bad));
                if ui.small_button("✖").clicked() {
                    self.error = None;
                }
            } else {
                let mut s = self.status.clone();
                if let Some(m) = &self.loaded_model {
                    s = if s.is_empty() {
                        format!("Loaded: {m}")
                    } else {
                        format!("{s} · loaded: {m}")
                    };
                }
                ui.label(
                    RichText::new(if s.is_empty() { "Ready".into() } else { s }).color(p.muted),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.selectable_label(self.settings.show_log, "Log").clicked() {
                    self.settings.show_log = !self.settings.show_log;
                    self.dirty_settings = true;
                }
            });
        });
    }

    fn log_view(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Log").strong());
            if ui.small_button("Copy").clicked() {
                let text: Vec<&str> = self.log.iter().map(String::as_str).collect();
                ui.ctx().copy_text(text.join("\n"));
            }
            if ui.small_button("Clear").clicked() {
                self.log.clear();
            }
        });
        ScrollArea::vertical()
            .id_salt("log")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for line in &self.log {
                    let color = if line.starts_with("ERROR") || line.contains("Traceback") {
                        p.bad
                    } else if line.starts_with("WARNING") || line.starts_with("Note") {
                        p.warn
                    } else {
                        p.muted
                    };
                    ui.label(RichText::new(line).monospace().color(color));
                }
            });
    }

    fn setup_window(&mut self, ctx: &egui::Context, p: &Palette) {
        let mut open = self.show_setup;
        egui::Window::new("Setup")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(620.0)
            .default_height(600.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ScrollArea::vertical().show(ui, |ui| self.setup_contents(ui, p));
            });
        self.show_setup = open;
    }

    fn setup_contents(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let variant = self.variant();
        let model = self.model();
        let busy = self.task.is_some();

        step_header(ui, p, 1, "Hugging Face CLI", self.hf.is_some());
        match &self.hf {
            Some(cli) => {
                ui.label(format!(
                    "Found {} (version {})",
                    cli.path.display(),
                    cli.version
                ));
            }
            None if !self.hf_checked => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Looking for hf...");
                });
            }
            None => {
                ui.label("The app uses your own Hugging Face CLI to download models. Install it with one of:");
                code_line(ui, "pip install -U huggingface_hub");
                code_line(ui, "uv tool install huggingface_hub");
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !busy && self.paths.uv().is_some(),
                            egui::Button::new("Install it for me (uv tool install)"),
                        )
                        .clicked()
                    {
                        self.install_hf_cli();
                    }
                    ui.hyperlink_to(
                        "CLI docs",
                        "https://huggingface.co/docs/huggingface_hub/guides/cli",
                    );
                });
            }
        }
        ui.horizontal(|ui| {
            ui.label("Custom path");
            if ui
                .add(
                    TextEdit::singleline(&mut self.settings.hf_cli_path)
                        .hint_text("optional: full path to hf")
                        .desired_width(300.0),
                )
                .changed()
            {
                self.dirty_settings = true;
            }
            if ui.button("Check again").clicked() {
                self.refresh_hf();
            }
        });
        ui.add_space(10.0);

        let logged_in = matches!(self.login, Login::LoggedIn(_));
        step_header(ui, p, 2, "Sign in and accept the license", logged_in);
        match &self.login {
            Login::LoggedIn(user) => {
                ui.label(format!("The CLI is signed in as {user}."));
            }
            Login::Error(e) => {
                ui.label(RichText::new(format!("Could not check the sign-in: {e}")).color(p.warn));
            }
            _ => {
                ui.label("The model is gated. Sign in yourself, in a terminal. The app never asks for, reads or stores your token:");
                code_line(ui, "hf auth login");
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Accept the license with the same account:");
            for v in model.variants {
                ui.hyperlink_to(v.repo, v.page_url());
            }
        });
        ui.horizontal(|ui| {
            ui.hyperlink_to(
                "Create an access token",
                "https://huggingface.co/settings/tokens",
            );
            if ui.button("Check sign-in again").clicked() {
                self.refresh_hf();
            }
        });
        ui.label(RichText::new(model.license).small().color(p.muted));
        ui.add_space(10.0);

        step_header(
            ui,
            p,
            3,
            "Engine (local Python runtime)",
            self.engine_ready(),
        );
        ui.label(
            RichText::new(
                "Installs a private Python, PyTorch (the right build for your GPU) and the model's \
                 official inference code into the app's data folder, using the bundled uv. \
                 Several GB; nothing is installed system-wide.",
            )
            .small()
            .color(p.muted),
        );
        ui.horizontal(|ui| {
            let label = if self.engine_ready() {
                "Reinstall engine"
            } else {
                "Install engine"
            };
            if ui
                .add_enabled(!busy && self.job.is_none(), egui::Button::new(label))
                .clicked()
            {
                self.install_engine();
            }
            if ui.button("Open data folder").clicked() {
                let _ = open::that_detached(&self.paths.data);
            }
        });
        if self.paths.uv().is_none() {
            ui.label(RichText::new("uv was not found next to the app or on PATH.").color(p.bad));
        }
        if let Some(info) = &self.worker_info {
            ui.label(
                RichText::new(format!("torch {}", info["torch"].as_str().unwrap_or("?")))
                    .small()
                    .color(p.muted),
            );
        }
        ui.add_space(10.0);

        step_header(ui, p, 4, "Download the model", self.model_cached());
        ui.label(
            RichText::new("Runs `hf download <repo>`. Files go to your Hugging Face cache, managed by the CLI, not the app. Each variant is complete on its own (image model, text encoder, VAE and magic-prompt LoRA); you only need one.")
                .small()
                .color(p.muted),
        );
        if cfg!(windows) {
            ui.label(
                RichText::new("Without Windows Developer Mode the cache stores plain files instead of symlinks. That works fine.")
                    .small()
                    .color(p.muted),
            );
        }
        for v in model.variants {
            ui.horizontal(|ui| {
                let cached = self.cached.contains(v.repo);
                let partial = self.incomplete.get(v.repo).copied();
                ui.label(
                    RichText::new(if cached { "✔" } else if partial.is_some() { "◐" } else { "○" })
                        .color(if cached { p.ok } else if partial.is_some() { p.warn } else { p.muted }),
                );
                let mut t = RichText::new(format!("{}  ·  {}", v.label, v.download));
                if v.key == variant.key {
                    t = t.strong();
                }
                ui.label(t);
                if !v.supported_here() {
                    ui.label(RichText::new("not for this computer").small().color(p.muted));
                    return;
                }
                let downloading = matches!(&self.task, Some(Task { kind: TaskKind::Download(r), .. }) if r == v.repo);
                if downloading {
                    if ui.button("Cancel").clicked() {
                        self.cancel_task();
                    }
                } else {
                    let label = if cached {
                        "Check for updates"
                    } else if partial.is_some() {
                        "Resume download"
                    } else {
                        "Download"
                    };
                    let resp = ui.add_enabled(!busy && self.hf.is_some(), egui::Button::new(label));
                    let resp = match partial {
                        Some(n) => resp.on_hover_text(format!("{n} file(s) still missing")),
                        None => resp,
                    };
                    if resp.clicked() {
                        self.start_download(v.repo);
                    }
                    if cached && v.key != variant.key && ui.small_button("Use").clicked() {
                        self.settings.variant = v.key.to_string();
                        self.changed();
                    }
                }
            });
        }
        if let Some(e) = &self.cache_error {
            ui.label(
                RichText::new(format!("Could not read the cache list: {e}"))
                    .small()
                    .color(p.warn),
            );
        }
        let progress = self.download_progress();
        if let Some(task) = &self.task {
            let elapsed = task.started.elapsed().as_secs_f32();
            let line = truncate(&task.last_line, 90);
            let mut cancel = false;
            ui.add_space(6.0);
            Frame::new()
                .fill(p.card)
                .corner_radius(8)
                .inner_margin(8)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!("{elapsed:.0}s"));
                        ui.label(RichText::new(line).monospace());
                    });
                    if let Some((done, total)) = progress {
                        let frac = (done as f32 / total as f32).min(0.99);
                        ui.add(egui::ProgressBar::new(frac).text(format!(
                            "{} of ~{} in the cache folder",
                            gb(done),
                            gb(total)
                        )));
                    }
                    cancel = ui.button("Cancel").clicked();
                });
            if cancel {
                self.cancel_task();
            }
        }
    }
}

/// Which allowlisted repos are fully downloaded: read from the Hugging Face
/// cache folder, or from the CLI's cache listing when the folder is unknown.
fn check_downloads(cli: Option<&HfCli>) -> Result<Vec<(String, RepoState)>, String> {
    let all: Vec<(&'static str, &'static [&'static str])> = models::MODELS
        .iter()
        .flat_map(|m| m.variants.iter().map(move |v| (v.repo, m.required_files)))
        .collect();
    if let Some(hub) = hf::hub_cache_dir() {
        return Ok(all
            .iter()
            .map(|(repo, required)| (repo.to_string(), hf::repo_state(&hub, repo, required)))
            .collect());
    }
    let Some(cli) = cli else {
        return Err("the Hugging Face cache folder could not be located".into());
    };
    let repos: Vec<&str> = all.iter().map(|(r, _)| *r).collect();
    let listed = cli.cached_repos(&repos)?;
    Ok(all
        .iter()
        .map(|(repo, _)| {
            let state = if listed.iter().any(|l| l == repo) {
                RepoState::Complete
            } else {
                RepoState::Missing
            };
            (repo.to_string(), state)
        })
        .collect())
}

/// Explain a failed `hf download` from the end of its output.
fn download_failure_hint(output: &[&str], login: &Login) -> &'static str {
    let text = output.join("\n").to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| text.contains(w));
    if has(&["no space left", "not enough space", "disk full", "errno 28"]) {
        "The disk is full: free some space (the files stay where they are, so the download resumes)."
    } else if has(&["gated", "403", "awaiting a review", "access to model"]) {
        "This model is gated: open its page on Hugging Face, accept the license with the account you signed in with, then try again."
    } else if has(&[
        "401",
        "invalid user token",
        "not logged in",
        "invalid credentials",
    ]) || !matches!(login, Login::LoggedIn(_))
    {
        "Sign in first: run `hf auth login` in a terminal, after accepting the license on the model page."
    } else if has(&[
        "timed out",
        "timeout",
        "connection",
        "network",
        "resolve host",
        "ssl",
    ]) {
        "The connection failed. Check your internet connection and click Resume download; it continues where it stopped."
    } else {
        "See the log for details. Click Resume download to try again; finished files are kept."
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        self.handle_drops(ctx);
        if self.job.is_some() || self.task.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        if self.dirty_settings && self.last_saved.elapsed().as_secs_f32() > 1.0 {
            self.settings.save(&self.paths.settings_file());
            self.dirty_settings = false;
            self.last_saved = Instant::now();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let p = theme::palette(ctx.global_style().visuals.dark_mode);

        egui::Panel::top("top")
            .frame(
                Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(10, 8))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| self.top_bar(ui, &p));

        egui::Panel::bottom("status")
            .frame(
                Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(12, 6))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| self.status_bar(ui, &p));

        if self.settings.show_log {
            egui::Panel::bottom("log")
                .resizable(true)
                .default_size(180.0)
                .frame(
                    Frame::new()
                        .fill(p.panel)
                        .inner_margin(10)
                        .stroke(Stroke::new(1.0, p.border)),
                )
                .show(ui, |ui| self.log_view(ui, &p));
        }

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(380.0)
            .min_size(320.0)
            .frame(
                Frame::new()
                    .fill(p.panel)
                    .inner_margin(12)
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                egui::Panel::bottom("generate")
                    .frame(Frame::new().fill(p.panel))
                    .show(ui, |ui| self.generate_bar(ui, &p));
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.controls(ui, &p);
                        });
                });
            });

        if !self.gallery.is_empty() {
            egui::Panel::bottom("gallery")
                .frame(
                    Frame::new()
                        .fill(p.bg)
                        .inner_margin(Margin::symmetric(12, 8)),
                )
                .show(ui, |ui| self.gallery_strip(ui, &p));
        }

        egui::CentralPanel::default()
            .frame(Frame::new().fill(p.bg).inner_margin(16))
            .show(ui, |ui| self.viewer(ui, &p));

        if self.show_setup {
            self.setup_window(&ctx, &p);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.settings.save(&self.paths.settings_file());
        if let Some(mut w) = self.worker.take() {
            w.kill();
        }
        if let Some(t) = &self.task {
            t.running.kill();
        }
    }
}

// ---------------------------------------------------------------------- //
// Small widgets
// ---------------------------------------------------------------------- //

fn card(ui: &mut egui::Ui, p: &Palette, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).strong());
            add(ui);
        });
    ui.add_space(6.0);
}

fn pill(ui: &mut egui::Ui, p: &Palette, ok: Option<bool>, text: &str) -> egui::Response {
    let color = match ok {
        Some(true) => p.ok,
        Some(false) => p.warn,
        None => p.muted,
    };
    let dot = match ok {
        Some(true) => "✔",
        Some(false) => "⚠",
        None => "○",
    };
    let b = egui::Button::new(RichText::new(format!("{dot} {text}")).small().color(p.text))
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(255));
    ui.add(b)
}

fn step_header(ui: &mut egui::Ui, p: &Palette, n: u32, title: &str, done: bool) {
    ui.horizontal(|ui| {
        let (sym, color) = if done {
            ("✔", p.ok)
        } else {
            ("○", p.accent)
        };
        ui.label(RichText::new(format!("{sym} {n}.")).color(color).strong());
        ui.label(RichText::new(title).strong().size(15.0));
    });
}

fn code_line(ui: &mut egui::Ui, text: &str) {
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(
            RichText::new(text)
                .monospace()
                .background_color(Color32::from_black_alpha(18)),
        ));
        if ui.small_button("Copy").clicked() {
            ui.ctx().copy_text(text.to_string());
        }
    });
}

fn exit_text(code: Option<i32>) -> String {
    match code {
        Some(c) => format!("exit code {c}"),
        None => "stopped".into(),
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let t: String = s.chars().take(n).collect();
        format!("{t}…")
    }
}

fn pretty_json(s: &str) -> String {
    serde_json::from_str::<Value>(s)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| s.to_string())
}

/// Captions are sent to the model as single-line JSON, keeping key order.
fn minify_json(s: &str) -> String {
    serde_json::from_str::<Value>(s)
        .ok()
        .and_then(|v| serde_json::to_string(&v).ok())
        .unwrap_or_else(|| s.trim().to_string())
}

fn is_image(p: &Path) -> bool {
    p.extension()
        .map(|e| IMAGE_EXTS.iter().any(|x| e.eq_ignore_ascii_case(x)))
        .unwrap_or(false)
}

fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    );
    h.finish() % (u32::MAX as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_hints() {
        let ok = Login::LoggedIn("a".into());
        assert!(
            download_failure_hint(&["GatedRepoError: 403 Client Error"], &ok).contains("gated")
        );
        assert!(
            download_failure_hint(&["OSError: [Errno 28] No space left on device"], &ok)
                .contains("disk")
        );
        assert!(download_failure_hint(&["something"], &Login::LoggedOut).contains("hf auth login"));
        assert!(download_failure_hint(&["ReadTimeout: timed out"], &ok).contains("connection"));
    }
}
