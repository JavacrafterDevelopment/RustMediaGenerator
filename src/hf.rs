//! Thin wrapper around the user's own Hugging Face CLI.
//!
//! The app never reads, stores or passes a Hugging Face token. It only runs
//! `hf` (or the older `huggingface-cli`) the way a user would in a terminal;
//! the CLI uses whatever login the user set up with `hf auth login`.

use std::path::PathBuf;
use std::process::Command;

use crate::paths::find_executable;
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
        c.env("NO_COLOR", "1").env("HF_HUB_DISABLE_TELEMETRY", "1");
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
    fn cache_listing() {
        let json = r#"[{"id":"model/ideogram-ai/Ideogram-4.6-dev","size":1}]"#;
        assert!(cache_listing_has(json, "ideogram-ai/Ideogram-4.6-dev"));
        assert!(!cache_listing_has(json, "ideogram-ai/Ideogram-4.6-dev-nf4"));
        let table = "REPO ID                        REPO TYPE SIZE\nideogram-ai/Ideogram-4.6-dev-nf4 model 14G\n";
        assert!(cache_listing_has(table, "ideogram-ai/Ideogram-4.6-dev-nf4"));
        assert!(!cache_listing_has(table, "ideogram-ai/Ideogram-4.6-dev"));
    }
}
