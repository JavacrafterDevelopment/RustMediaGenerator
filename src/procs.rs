//! Running external programs (the `hf` CLI, `uv`, the Python worker) and
//! streaming their output back to the UI without blocking it.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
pub enum ProcEvent {
    /// A line from stdout.
    Out(u64, String),
    /// A line (or carriage-return progress update) from stderr.
    Err(u64, String),
    /// The process ended; `true` if it succeeded.
    Exit(u64, bool, Option<i32>),
}

/// Build a command that never opens a console window on Windows.
pub fn command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Run a command to completion and return (success, stdout, stderr).
pub fn run_capture(mut cmd: Command) -> std::io::Result<(bool, String, String)> {
    cmd.stdin(Stdio::null());
    let out = cmd.output()?;
    Ok((
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

/// A running background process whose output is forwarded as `ProcEvent`s.
#[derive(Clone)]
pub struct Running {
    pub id: u64,
    child: Arc<Mutex<Option<Child>>>,
}

impl Running {
    pub fn kill(&self) {
        if let Some(child) = self.child.lock().unwrap().as_mut() {
            let _ = child.kill();
        }
    }
}

/// Split a stream on both '\n' and '\r' so progress bars show up live.
fn pump(mut reader: impl Read, mut on_line: impl FnMut(String)) {
    let mut buf = [0u8; 4096];
    let mut line: Vec<u8> = Vec::new();
    loop {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                for &b in &buf[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !line.is_empty() {
                            on_line(strip_ansi(&String::from_utf8_lossy(&line)));
                            line.clear();
                        }
                    } else {
                        line.push(b);
                    }
                }
            }
        }
    }
    if !line.is_empty() {
        on_line(strip_ansi(&String::from_utf8_lossy(&line)));
    }
}

/// Remove terminal color codes.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c2 in chars.by_ref() {
                    if c2.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Spawn `cmd` and stream its output to `tx`. `wake` is called after each event
/// so the UI can repaint.
pub fn spawn_streaming(
    id: u64,
    mut cmd: Command,
    tx: Sender<ProcEvent>,
    wake: impl Fn() + Send + Sync + Clone + 'static,
) -> std::io::Result<Running> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let child = Arc::new(Mutex::new(Some(child)));

    let mut readers = Vec::new();
    if let Some(out) = stdout {
        let (tx, wake) = (tx.clone(), wake.clone());
        readers.push(std::thread::spawn(move || {
            pump(out, |l| {
                let _ = tx.send(ProcEvent::Out(id, l));
                wake();
            })
        }));
    }
    if let Some(err) = stderr {
        let (tx, wake) = (tx.clone(), wake.clone());
        readers.push(std::thread::spawn(move || {
            pump(err, |l| {
                let _ = tx.send(ProcEvent::Err(id, l));
                wake();
            })
        }));
    }
    let waiter = child.clone();
    std::thread::spawn(move || {
        for r in readers {
            let _ = r.join();
        }
        let status = loop {
            let mut guard = waiter.lock().unwrap();
            match guard.as_mut().map(|c| c.try_wait()) {
                Some(Ok(Some(status))) => {
                    guard.take();
                    break Some(status);
                }
                Some(Ok(None)) => {}
                _ => break None,
            }
            drop(guard);
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        let ok = status.map(|s| s.success()).unwrap_or(false);
        let _ = tx.send(ProcEvent::Exit(id, ok, status.and_then(|s| s.code())));
        wake();
    });
    Ok(Running { id, child })
}

/// Show a command line the way a user could type it (for the log).
pub fn display_command(program: &Path, args: &[String]) -> String {
    let mut parts = vec![quote(&program.to_string_lossy())];
    parts.extend(args.iter().map(|a| quote(a)));
    parts.join(" ")
}

fn quote(s: &str) -> String {
    if s.contains(' ') || s.is_empty() {
        format!("\"{s}\"")
    } else {
        s.to_string()
    }
}

/// Lines from a child's stdout, for the long-lived worker.
pub fn spawn_line_reader(
    reader: impl Read + Send + 'static,
    mut on_line: impl FnMut(String) + Send + 'static,
) {
    std::thread::spawn(move || {
        let reader = BufReader::new(reader);
        for line in reader.lines() {
            match line {
                Ok(l) => on_line(l),
                Err(_) => break,
            }
        }
    });
}
