//! `hex speaker-worker`: Hex's own Sortformer engine as a speaker worker,
//! a child process speaking the protocol [`super::worker`] reads, so the
//! model never runs inside the app. It serves `load`, `analyze` (with
//! started, progress after each piece, result or cancelled), `cancel`,
//! `ping`, `hello`, and `shutdown`; live tracks are not offered by this
//! engine (`live_open` answers an error), and Hex never asks for them.
//!
//! Protocol lines go to the stdout Hex started it with; anything a native
//! library prints goes to stderr instead, so it can't corrupt them.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

use color_eyre::eyre::Result;
use serde_json::{Value, json};

use super::engine::{Gate, PROTOCOL, Progress, SpeakerEngine};
use super::sortformer::Sortformer;

/// Runs the worker until `shutdown` or the end of stdin.
pub fn run() -> Result<()> {
    let mut out = protocol_output()?;
    let mut say = |event: Value| -> Result<()> {
        let mut line = serde_json::to_vec(&event)?;
        line.push(b'\n');
        out.write_all(&line)?;
        Ok(out.flush()?)
    };
    say(json!({
        "event": "ready",
        "protocol": PROTOCOL,
        "worker": format!("hex-sortformer {}", env!("CARGO_PKG_VERSION")),
        "pid": std::process::id(),
    }))?;
    // Requests arrive on their own thread, so a cancel reaches a job that
    // is running.
    let cancel = Arc::new(AtomicBool::new(false));
    // Hex closed our input (or is gone): nothing more is wanted.
    let closed = Arc::new(AtomicBool::new(false));
    let (requests, incoming) = mpsc::channel::<Value>();
    {
        let (cancel, closed) = (cancel.clone(), closed.clone());
        thread::Builder::new()
            .name("speaker-worker-requests".into())
            .spawn(move || {
                for line in std::io::stdin().lock().lines() {
                    let Ok(line) = line else { break };
                    let Ok(request) = serde_json::from_str::<Value>(&line) else {
                        let _ = requests.send(json!({"op": "_bad", "line": line}));
                        continue;
                    };
                    if request["op"] == "cancel" {
                        cancel.store(true, Ordering::Relaxed);
                        continue;
                    }
                    if requests.send(request).is_err() {
                        break;
                    }
                }
                // Hex closed our input, or is gone: a job still running is
                // for nobody, so it stops instead of computing on.
                closed.store(true, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
            })?;
    }
    let mut model: Option<PathBuf> = None;
    while let Ok(request) = incoming.recv() {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        match request["op"].as_str().unwrap_or_default() {
            "load" => match request["diarizer"]["path"].as_str() {
                Some(path) if std::path::Path::new(path).is_file() => {
                    model = Some(PathBuf::from(path));
                    say(json!({"event": "loaded", "id": id, "device": "auto"}))?;
                }
                _ => say(error(
                    &id,
                    "model_missing",
                    "the speaker model is not there",
                ))?,
            },
            "analyze" => {
                let job = request["job"].clone();
                // Without a load, Hex's own installed model (never a
                // download: the app does that).
                let installed = || {
                    crate::transcription::models::speaker_model_installed()
                        .then(crate::transcription::models::speaker_model_path)
                        .and_then(Result::ok)
                };
                let Some(model) = model.clone().or_else(installed) else {
                    say(error(&id, "not_loaded", "load a model first"))?;
                    continue;
                };
                let Some(wav) = request["source"]["wav"].as_str().map(PathBuf::from) else {
                    say(error(&id, "bad_request", "analyze needs source.wav"))?;
                    continue;
                };
                cancel.store(closed.load(Ordering::Relaxed), Ordering::Relaxed);
                say(json!({"event": "started", "id": id, "job": job}))?;
                let gate = Gate::new(&cancel);
                let mut engine = Sortformer::at(model);
                let mut sent = Ok(());
                let result = engine.analyze(&wav, &[], &gate, &mut |progress: Progress| {
                    if sent.is_ok() {
                        sent = say(json!({
                            "event": "progress",
                            "job": job,
                            "done_sec": progress.done_ms as f64 / 1_000.0,
                            "total_sec": progress.total_ms as f64 / 1_000.0,
                        }));
                    }
                });
                sent?;
                match result {
                    Ok(analysis) => say(json!({
                        "event": "result",
                        "id": id,
                        "job": job,
                        "spans": analysis.spans.iter().map(|span| json!({
                            "start": span.start_ms as f64 / 1_000.0,
                            "end": span.end_ms as f64 / 1_000.0,
                            "speaker": span.voice,
                        })).collect::<Vec<_>>(),
                        "speakers": analysis.voices.iter().map(|voice| json!({
                            "speaker": voice.voice,
                            "embedding": Value::Null,
                        })).collect::<Vec<_>>(),
                    }))?,
                    Err(_) if cancel.load(Ordering::Relaxed) => {
                        say(json!({"event": "cancelled", "job": job}))?;
                    }
                    Err(failure) => say(json!({
                        "event": "error",
                        "id": id,
                        "job": job,
                        "code": "runtime",
                        "message": failure.to_string(),
                        "fatal": false,
                    }))?,
                }
            }
            "ping" => say(json!({"event": "pong", "id": id}))?,
            "hello" => say(json!({"event": "hello", "id": id, "protocol": PROTOCOL}))?,
            "shutdown" => break,
            "_bad" => say(error(&id, "bad_request", "a request was not JSON"))?,
            other => say(error(&id, "unknown_op", &format!("unknown op {other}")))?,
        }
    }
    say(json!({"event": "bye"}))?;
    Ok(())
}

fn error(id: &Value, code: &str, message: &str) -> Value {
    json!({"event": "error", "id": id, "code": code, "message": message, "fatal": false})
}

/// The stdout Hex reads, moved out of the way of native libraries that
/// print: protocol lines keep the original descriptor and descriptor 1
/// becomes stderr.
#[cfg(unix)]
fn protocol_output() -> Result<std::fs::File> {
    use std::os::fd::FromRawFd;
    // SAFETY: dup and dup2 on the process's own standard descriptors,
    // before any other thread writes to them; the duplicate is owned by
    // the returned File alone.
    unsafe {
        let protocol = libc::dup(1);
        if protocol < 0 || libc::dup2(2, 1) < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(std::fs::File::from_raw_fd(protocol))
    }
}

#[cfg(not(unix))]
fn protocol_output() -> Result<std::io::Stdout> {
    Ok(std::io::stdout())
}
