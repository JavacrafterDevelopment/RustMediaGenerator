//! Thin wrapper around the user's own Hugging Face CLI.
//!
//! The app never reads, stores or passes a Hugging Face token. It only runs
//! `hf` (or the older `huggingface-cli`) the way a user would in a terminal;
//! the CLI uses whatever login the user set up with `hf auth login`.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::paths::{find_executable, home_dir};
use crate::procs::{command, run_capture};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// The current `hf` CLI.
    Hf,
    /// The legacy `huggingface-cli`.
    Legacy,
}

#[derive(Debug, Clone)]
pub struct HfCli {
    pub path: PathBuf,
    pub flavor: Flavor,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Login {
    Unknown,
    LoggedIn(String),
    LoggedOut,
    Error(String),
}

impl HfCli {
    /// Find the CLI. `custom` is a path the user typed in the app's settings.
    pub fn detect(custom: Option<&str>) -> Option<HfCli> {
        let mut candidates: Vec<(PathBuf, Flavor)> = Vec::new();
        if let Some(c) = custom.map(str::trim).filter(|c| !c.is_empty()) {
            let p = PathBuf::from(c);
            let is_legacy = p
                .file_name()
                .is_some_and(|n| n.to_string_lossy().contains("huggingface-cli"));
            candidates.push((
                p,
                if is_legacy {
                    Flavor::Legacy
                } else {
                    Flavor::Hf
                },
            ));
        }
        if let Some(p) = find_executable("hf", &[]) {
            candidates.push((p, Flavor::Hf));
        }
        if let Some(p) = find_executable("huggingface-cli", &[]) {
            candidates.push((p, Flavor::Legacy));
        }
        for (path, flavor) in candidates {
            if let Some(version) = probe_version(&path, flavor) {
                return Some(HfCli {
                    path,
                    flavor,
                    version,
                });
            }
        }
        None
    }

    pub fn cmd(&self) -> Command {
        let mut c = command(&self.path);
        // Plain output: no colors or interactive widgets.
        c.env("NO_COLOR", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            // Windows without Developer Mode cannot make symlinks; the cache then
            // stores plain files, which works fine. Skip the alarming warning.
            .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1");
        c
    }

    pub fn whoami_args(&self) -> Vec<String> {
        match self.flavor {
            Flavor::Hf => vec!["auth".into(), "whoami".into()],
            Flavor::Legacy => vec!["whoami".into()],
        }
    }

    pub fn whoami(&self) -> Login {
        let mut c = self.cmd();
        c.args(self.whoami_args());
        match run_capture(c) {
            Ok((ok, out, err)) => parse_whoami(ok, &out, &err),
            Err(e) => Login::Error(e.to_string()),
        }
    }

    /// Arguments for downloading a whole repo into the standard HF cache.
    pub fn download_args(&self, repo: &str) -> Vec<String> {
        vec!["download".into(), repo.into()]
    }

    /// Arguments for listing what is in the user's HF cache.
    pub fn cache_list_args(&self) -> Vec<String> {
        match self.flavor {
            Flavor::Hf => vec!["cache".into(), "ls".into(), "--json".into()],
            Flavor::Legacy => vec!["scan-cache".into()],
        }
    }

    /// Repo ids (from `repos`) that the CLI reports as present in its cache.
    pub fn cached_repos(&self, repos: &[&str]) -> Result<Vec<String>, String> {
        let mut c = self.cmd();
        c.args(self.cache_list_args());
        let (ok, out, err) = run_capture(c).map_err(|e| e.to_string())?;
        if !ok {
            let err = crate::procs::strip_ansi(err.trim());
            // A fresh machine has no cache folder yet: nothing is downloaded.
            if err.to_lowercase().contains("not found") {
                return Ok(Vec::new());
            }
            return Err(err);
        }
        Ok(repos
            .iter()
            .filter(|r| cache_listing_has(&out, r))
            .map(|r| r.to_string())
            .collect())
    }
}

/// Where `huggingface_hub` keeps downloaded repos, resolved the way it does:
/// `HF_HUB_CACHE`, then `HF_HOME/hub`, then `XDG_CACHE_HOME/huggingface/hub`,
/// then `~/.cache/huggingface/hub` (also on Windows).
pub fn hub_cache_dir() -> Option<PathBuf> {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    var("HF_HUB_CACHE")
        .or_else(|| var("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("huggingface").join("hub")))
        .or_else(|| home_dir().map(|h| h.join(".cache").join("huggingface").join("hub")))
}

/// The cache folder of one model repo (`models--owner--name`).
pub fn repo_folder(hub: &Path, repo: &str) -> PathBuf {
    hub.join(format!("models--{}", repo.replace('/', "--")))
}

/// The snapshot folder the `main` ref points to.
pub fn snapshot_dir(hub: &Path, repo: &str) -> Option<PathBuf> {
    let folder = repo_folder(hub, repo);
    if let Ok(hash) = std::fs::read_to_string(folder.join("refs").join("main")) {
        let dir = folder.join("snapshots").join(hash.trim());
        if dir.is_dir() {
            return Some(dir);
        }
    }
    // Downloaded at a pinned revision: use the only snapshot there is.
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(folder.join("snapshots"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    (dirs.len() == 1).then(|| dirs.remove(0))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepoState {
    Missing,
    /// Some files are there but not all: an interrupted download.
    Incomplete(Vec<String>),
    Complete,
}

/// Files a weights component needs: the shards an index lists, or the single
/// file that stands in for the index when there is none.
fn component_files(root: &Path, name: &str) -> Vec<String> {
    let Some(stem) = name.strip_suffix(".index.json") else {
        return vec![name.to_string()];
    };
    let Ok(text) = std::fs::read_to_string(root.join(name)) else {
        return vec![stem.to_string()];
    };
    let folder = name.rsplit_once('/').map(|(f, _)| f);
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return vec![format!("{name} (invalid)")];
    };
    let Some(map) = v["weight_map"].as_object().filter(|m| !m.is_empty()) else {
        return vec![format!("{name} (invalid)")];
    };
    let mut files = vec![name.to_string()];
    let mut shards: Vec<&str> = map.values().filter_map(|s| s.as_str()).collect();
    shards.sort_unstable();
    shards.dedup();
    files.extend(shards.into_iter().map(|s| match folder {
        Some(f) => format!("{f}/{s}"),
        None => s.to_string(),
    }));
    files
}

/// Whether every file in `required` (index files expanded to their shards)
/// is in the repo's snapshot.
pub fn repo_state(hub: &Path, repo: &str, required: &[&str]) -> RepoState {
    let Some(root) = snapshot_dir(hub, repo) else {
        return RepoState::Missing;
    };
    let missing: Vec<String> = required
        .iter()
        .flat_map(|name| component_files(&root, name))
        .filter(|f| !root.join(f).is_file())
        .collect();
    if missing.is_empty() {
        RepoState::Complete
    } else {
        RepoState::Incomplete(missing)
    }
}

/// Bytes under a folder (a download in progress included).
pub fn folder_size(path: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            // symlink_metadata: snapshot links point into blobs, count blobs once.
            let Ok(meta) = e.path().symlink_metadata() else {
                continue;
            };
            if meta.is_dir() {
                stack.push(e.path());
            } else if meta.is_file() {
                total += meta.len();
            }
        }
    }
    total
}

fn probe_version(path: &PathBuf, flavor: Flavor) -> Option<String> {
    let attempts: &[&[&str]] = match flavor {
        Flavor::Hf => &[&["version"], &["--version"]],
        Flavor::Legacy => &[&["version"], &["env"]],
    };
    for args in attempts {
        let mut c = command(path);
        c.args(*args).env("NO_COLOR", "1");
        if let Ok((true, out, _)) = run_capture(c) {
            return Some(parse_version(&out));
        }
    }
    None
}

/// Pull the version number out of `hf version` / `--version` output.
pub fn parse_version(out: &str) -> String {
    let lines: Vec<String> = out.lines().map(crate::procs::strip_ansi).collect();
    let line = lines
        .iter()
        .find(|l| l.to_lowercase().contains("version:"))
        .or_else(|| lines.iter().find(|l| l.chars().any(|c| c.is_ascii_digit())))
        .cloned()
        .unwrap_or_default();
    let v = clean_version(&line);
    // "huggingface_hub version 0.30.0" -> "0.30.0"
    v.split_whitespace()
        .find(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .unwrap_or(&v)
        .to_string()
}

fn clean_version(line: &str) -> String {
    let t = line.trim().trim_start_matches(['✓', '-', '*', ' ']);
    match t.rsplit_once(':') {
        Some((_, v)) => v.trim().to_string(),
        None => t.to_string(),
    }
}

/// Interpret `hf auth whoami` output.
pub fn parse_whoami(ok: bool, out: &str, err: &str) -> Login {
    let out = crate::procs::strip_ansi(out);
    let err = crate::procs::strip_ansi(err);
    let combined = format!("{out}\n{err}").to_lowercase();
    if !ok || combined.contains("not logged in") {
        if combined.contains("not logged in") || combined.contains("login") {
            return Login::LoggedOut;
        }
        return Login::Error(err.trim().to_string());
    }
    for line in out.lines() {
        let l = line.trim().trim_start_matches(['✓', ' ']);
        if let Some(rest) = l.strip_prefix("user:") {
            return Login::LoggedIn(rest.trim().to_string());
        }
        if let Some(rest) = l.strip_prefix("Logged in as") {
            return Login::LoggedIn(rest.trim().to_string());
        }
    }
    match out.lines().map(str::trim).find(|l| !l.is_empty()) {
        Some(first) => Login::LoggedIn(first.trim_start_matches(['✓', ' ']).to_string()),
        None => Login::LoggedOut,
    }
}

/// Whether a cache listing (JSON or table) mentions this repo.
pub fn cache_listing_has(listing: &str, repo: &str) -> bool {
    let cache_folder = format!("models--{}", repo.replace('/', "--"));
    listing.lines().any(|line| {
        let words = line.split(|c: char| c.is_whitespace() || c == '"' || c == ',');
        words
            .into_iter()
            .any(|w| w == repo || w == format!("model/{repo}") || w.ends_with(&cache_folder))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whoami_parsing() {
        assert_eq!(
            parse_whoami(
                false,
                "",
                "Error: Not logged in. Run `hf auth login` first."
            ),
            Login::LoggedOut
        );
        assert_eq!(
            parse_whoami(true, "✓ Logged in\n  user: alice\n  orgs: x\n", ""),
            Login::LoggedIn("alice".into())
        );
        assert_eq!(
            parse_whoami(true, "bob\norgs: a\n", ""),
            Login::LoggedIn("bob".into())
        );
    }

    #[test]
    fn version_parsing() {
        assert_eq!(
            parse_version("\u{1b}[32m✓ hf version\u{1b}[0m\n  version: 2.7.0\n"),
            "2.7.0"
        );
        assert_eq!(parse_version("huggingface_hub version 0.30.2\n"), "0.30.2");
        assert_eq!(parse_version("1.2.3\n"), "1.2.3");
    }

    #[test]
    fn repo_state_checks_shards() {
        let hub = std::env::temp_dir().join(format!("rmg-hub-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&hub);
        let repo = "org/model";
        let required = &[
            "transformer/model.safetensors.index.json",
            "vae/vae.safetensors",
        ];
        assert_eq!(repo_state(&hub, repo, required), RepoState::Missing);
        let folder = repo_folder(&hub, repo);
        let snap = folder.join("snapshots").join("abc");
        std::fs::create_dir_all(snap.join("transformer")).unwrap();
        std::fs::create_dir_all(snap.join("vae")).unwrap();
        std::fs::create_dir_all(folder.join("refs")).unwrap();
        std::fs::write(folder.join("refs").join("main"), "abc\n").unwrap();
        std::fs::write(
            snap.join("transformer/model.safetensors.index.json"),
            r#"{"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors", "c": "m-1.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(snap.join("transformer/m-1.safetensors"), b"x").unwrap();
        std::fs::write(snap.join("vae/vae.safetensors"), b"x").unwrap();
        assert_eq!(
            repo_state(&hub, repo, required),
            RepoState::Incomplete(vec!["transformer/m-2.safetensors".into()])
        );
        std::fs::write(snap.join("transformer/m-2.safetensors"), b"xy").unwrap();
        assert_eq!(repo_state(&hub, repo, required), RepoState::Complete);
        assert!(folder_size(&folder) >= 4);

        // Truncated or empty index JSON must never be treated as Complete.
        std::fs::write(
            snap.join("transformer/model.safetensors.index.json"),
            b"{bad",
        )
        .unwrap();
        assert!(matches!(
            repo_state(&hub, repo, required),
            RepoState::Incomplete(_)
        ));
        std::fs::write(
            snap.join("transformer/model.safetensors.index.json"),
            r#"{"weight_map": {}}"#,
        )
        .unwrap();
        assert!(matches!(
            repo_state(&hub, repo, required),
            RepoState::Incomplete(_)
        ));
        let _ = std::fs::remove_dir_all(&hub);
    }

    #[test]
    fn cache_listing() {
        let json = r#"[{"id":"model/ideogram-ai/Ideogram-4.6-dev","size":1}]"#;
        assert!(cache_listing_has(json, "ideogram-ai/Ideogram-4.6-dev"));
        assert!(!cache_listing_has(json, "ideogram-ai/Ideogram-4.6-dev-nf4"));
        let table = "REPO ID                        REPO TYPE SIZE\nideogram-ai/Ideogram-4.6-dev-nf4 model 14G\n";
        assert!(cache_listing_has(table, "ideogram-ai/Ideogram-4.6-dev-nf4"));
        assert!(!cache_listing_has(table, "ideogram-ai/Ideogram-4.6-dev"));
    }
}
