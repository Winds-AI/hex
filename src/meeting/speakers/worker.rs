//! The Hex side of the speaker worker protocol: a child process that reads
//! one JSON request per line on stdin and writes one JSON event per line on
//! stdout (see [`super::engine`] for what it carries).
//!
//! Hex owns the child completely: it runs in a process group of its own,
//! and every way out (a result, cancellation, an error, silence, runaway
//! output, Hex quitting) kills and reaps the whole group before the pipe
//! readers are joined, so a descendant holding stdout can't keep a run
//! alive. Lines are bounded, stderr is drained into a short tail kept for
//! the error message, and a worker that says nothing for too long is
//! treated as hung. While dictation is busy a protocol 3 worker is asked to
//! pause its jobs (`jobs_pause`, acted on by its reader at once; at most one
//! short piece of work finishes) and to resume them after; a protocol 1
//! worker's group is stopped (SIGSTOP) and continued.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use color_eyre::eyre::{Result, WrapErr, eyre};
use serde::Deserialize;
use serde_json::{Value, json};

use super::engine::{
    EngineVoice, Gate, LiveSpan, LiveUpdate, PROTOCOL, PROTOCOL_3, Progress, SpeakerEngine,
    TrackAnalysis, TrackExtra, VoiceExtra, VoiceSpan,
};
use super::pipe::{
    ContiguousCopy, Incoming, STDERR_TAIL, base64, drain, read_events, write_requests,
};

/// How long a worker may take to say it is ready.
const STARTUP: Duration = Duration::from_secs(60);
/// How long a worker may stay silent while working (not paused) before it
/// counts as hung. Progress events reset it.
const SILENCE: Duration = Duration::from_secs(10 * 60);
/// How long a cancelled job may take to say so before it is killed.
const CANCEL_GRACE: Duration = Duration::from_secs(2);
/// How long the pipe readers may take to finish once the group is dead.
const JOIN_GRACE: Duration = Duration::from_secs(2);
/// How often the waiting loop looks at cancellation and dictation.
const POLL: Duration = Duration::from_millis(50);
/// Most event lines read ahead of Hex at once (and at most
/// [`super::pipe::EVENT_BUDGET`] bytes): past either, the reader stops reading, so a
/// worker that writes faster than Hex reads waits on its own pipe instead
/// of filling Hex's memory.
const EVENT_QUEUE: usize = 8;
/// Most events in a row Hex doesn't know before the worker counts as
/// broken: a storm of them would otherwise keep a hung run looking alive.
const UNKNOWN_EVENTS: usize = 10_000;
/// How long a worker that closed its output may take to exit before its
/// group is killed.
const EXIT_GRACE: Duration = Duration::from_secs(2);
/// How long a request may wait for a worker that is not reading its input.
const SEND_WAIT: Duration = Duration::from_secs(30);
/// Requests queued for the writer at once.
const SEND_QUEUE: usize = 2;
/// The `id`s of Hex's pause and resume requests, so a refusal (protocol
/// 3.1: a refused control does nothing) is known for which it was.
const JOBS_PAUSE: &str = "jobs_pause";
const JOBS_RESUME: &str = "jobs_resume";

/// One event from the worker, protocol 1 (Hex's own `hex speaker-worker`)
/// or 3 (`hexspk-worker`). Unknown events and fields are ignored.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(super) enum Event {
    Ready {
        protocol: u32,
        #[serde(default)]
        worker: Option<String>,
        /// Protocol 3.1 and later: the additive revision.
        #[serde(default)]
        protocol_minor: Option<u32>,
    },
    Loaded {
        #[serde(default)]
        embedder: Option<Embedder>,
    },
    Queued {
        /// Protocol 3: the job's generation, carried by every event about it.
        #[serde(default)]
        generation: Option<String>,
    },
    Started {
        #[serde(default)]
        total_sec: f64,
        #[serde(default)]
        generation: Option<String>,
    },
    Progress {
        done_sec: f64,
        total_sec: f64,
        #[serde(default)]
        generation: Option<String>,
    },
    Result {
        spans: Vec<WireSpan>,
        /// Protocol 1.
        #[serde(default)]
        speakers: Vec<WireSpeaker>,
        /// Protocol 3.
        #[serde(default)]
        voices: Vec<WireVoice>,
        #[serde(default)]
        generation: Option<String>,
        #[serde(default)]
        model: Option<Value>,
        #[serde(default)]
        settings: Option<Value>,
        #[serde(default)]
        source: Option<WireSource>,
    },
    /// Protocol 3: "who said this time range", one answer per range.
    Attribution {
        #[serde(default)]
        generation: Option<String>,
        results: Vec<WireAttribution>,
    },
    /// Protocol 3: embeddings of time ranges.
    Embeddings {
        #[serde(default)]
        vectors: Vec<Option<Vec<f32>>>,
        #[serde(default)]
        generation: Option<String>,
        /// The embedder that made them.
        #[serde(default)]
        model_sha256: Option<String>,
    },
    Cancelled {
        #[serde(default)]
        job: Option<String>,
    },
    /// Protocol 3: a pause or resume was acted on.
    JobsPaused,
    JobsResumed,
    Error {
        #[serde(default)]
        code: String,
        #[serde(default)]
        message: String,
        /// Protocol 3: the request was refused and had no effect at all
        /// (3.1: also a control the worker's reader would act on).
        #[serde(default)]
        rejected: bool,
        /// The refused request's `id`, echoed.
        #[serde(default)]
        id: Option<Value>,
        /// Protocol 3 live: the track failed and takes no more audio.
        #[serde(default)]
        track_failed: bool,
        /// Protocol 3: the job this error ended, when it ended one.
        #[serde(default)]
        job: Option<String>,
        #[serde(default)]
        terminal: bool,
    },
    LiveOpened {
        track: String,
        #[serde(default)]
        generation: Option<String>,
    },
    /// Protocol 3 live update (section 6 of its protocol).
    LiveUpdate {
        track: String,
        #[serde(default)]
        generation: Option<String>,
        frontier: f64,
        /// Samples of this generation taken in so far.
        #[serde(default)]
        accepted_samples: u64,
        #[serde(default)]
        voices: Vec<WireVoice>,
        #[serde(default)]
        settled_until: f64,
        #[serde(default)]
        spans: Vec<WireSpan>,
        #[serde(default)]
        remove: Vec<u64>,
        #[serde(default)]
        merges: Vec<WireMerge>,
    },
    /// Protocol 3: the track closed; what it heard stays retained for
    /// `attribute` until released (see [`super::handoff`]).
    LiveClosed {
        track: String,
        #[serde(flatten)]
        closed: Box<super::handoff::WireClosed>,
    },
    LiveAborted {
        track: String,
    },
    Bye,
    #[serde(other)]
    Other,
}

/// A voice as protocol 3 reports it.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireVoice {
    pub speaker: u32,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub embedding_sec: Option<f32>,
    /// Protocol 3.1: at least 8 s of really embedded audio; a voice may be
    /// unconfident where 3.0 said confident.
    #[serde(default)]
    pub identity_confident: bool,
    #[serde(default)]
    pub seeds: Vec<WireSeed>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireSeed {
    pub key: String,
    pub cosine: f32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireSource {
    #[serde(default)]
    pub audio_sha256: Option<String>,
}

/// One answer of `attribute`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireAttribution {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub speaker: Option<u32>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub speech_sec: Option<f64>,
    #[serde(default)]
    pub breakdown: Vec<WireShare>,
    /// The two leading voices, when the answer weighs them.
    #[serde(default)]
    pub best: Option<WireRival>,
    #[serde(default)]
    pub second: Option<WireRival>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub(super) struct WireRival {
    #[serde(default)]
    pub speaker: Option<u32>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub(super) struct WireShare {
    pub speaker: u32,
    pub sec: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub(super) struct WireMerge {
    pub from: u32,
    pub into: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Embedder {
    #[serde(default)]
    pub sha256: Option<String>,
}

/// A span as the worker sends it: seconds on the track's clock.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireSpan {
    /// Protocol 3: unique within its generation, never reused.
    #[serde(default)]
    pub sid: Option<u64>,
    /// Protocol 3 live: "final" or "provisional".
    #[serde(default)]
    pub state: Option<String>,
    pub start: f64,
    pub end: f64,
    pub speaker: u32,
    #[serde(default)]
    pub slot: Option<u32>,
    #[serde(default)]
    pub score: Option<f32>,
    #[serde(default)]
    pub overlap_sec: f64,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct WireSpeaker {
    pub speaker: u32,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

pub(super) fn ms(seconds: f64) -> u64 {
    if seconds.is_finite() && seconds > 0.0 {
        (seconds * 1_000.0).round() as u64
    } else {
        0
    }
}

impl WireSpan {
    pub(super) fn voice(&self) -> VoiceSpan {
        VoiceSpan {
            start_ms: ms(self.start),
            end_ms: ms(self.end),
            voice: self.speaker,
            score: self.score.filter(|score| score.is_finite()),
            embedding: self.embedding.clone().filter(|vector| !vector.is_empty()),
        }
    }

    fn live(&self) -> LiveSpan {
        LiveSpan {
            sid: self.sid.unwrap_or_default(),
            start_ms: ms(self.start),
            end_ms: ms(self.end),
            speaker: self.speaker,
            score: self.score.filter(|score| score.is_finite()),
            overlap_ms: ms(self.overlap_sec),
            settled: self.state.as_deref() == Some("final"),
        }
    }
}

/// A live update as the host algorithm applies it.
pub(super) fn live_update_of(
    track: String,
    frontier: f64,
    settled_until: f64,
    spans: &[WireSpan],
    remove: Vec<u64>,
    merges: Vec<WireMerge>,
) -> LiveUpdate {
    LiveUpdate {
        track,
        frontier_ms: ms(frontier),
        settled_until_ms: ms(settled_until),
        spans: spans.iter().map(WireSpan::live).collect(),
        remove,
        merges: merges
            .into_iter()
            .map(|merge| (merge.from, merge.into))
            .collect(),
    }
}

/// Why waiting for an event stopped.
pub(super) enum Stop {
    Cancelled,
    Failed(color_eyre::Report),
}

impl From<color_eyre::Report> for Stop {
    fn from(error: color_eyre::Report) -> Self {
        Self::Failed(error)
    }
}

/// A running worker process and its group.
pub(super) struct Worker {
    child: Child,
    /// Requests for the writer thread, which owns the worker's input: a
    /// worker that stops reading blocks that thread, never Hex's caller.
    stdin: Option<SyncSender<Vec<u8>>>,
    events: Receiver<(Incoming, usize)>,
    /// Bytes of event lines read but not yet taken.
    queued: Arc<AtomicUsize>,
    /// Set before the group is killed: every pipe thread's wait (the byte
    /// budget, a full queue) sees it and ends, so none outlives its worker.
    closed: Arc<AtomicBool>,
    /// Held by every pipe thread while it runs.
    alive: Arc<()>,
    /// Events in a row Hex didn't know.
    unknown: usize,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    readers: Vec<JoinHandle<()>>,
    paused: bool,
    /// The protocol the worker speaks: 1 (Hex's own Sortformer worker) or 3.
    protocol: u32,
    /// Protocol 3's additive revision (3.1 says 1), when it says.
    pub protocol_minor: Option<u32>,
    /// The pause or resume handed over and not yet acknowledged, so a
    /// refusal is known for which it was even when it echoes no `id`.
    control: Option<&'static str>,
    /// The `id` of the last request a job waits on, so a refusal of a
    /// request with no answer due (a cancel, a release, a stale one) is not
    /// taken for the job's own.
    asked: Option<String>,
    /// SHA-256 of the program that was started, recorded with each run.
    pub program_sha256: Option<String>,
    pub name: Option<String>,
    pub embedding_model: Option<String>,
    /// How long silence while working may last; tests shorten it.
    pub silence: Duration,
    /// How long a request may wait for a worker not reading; tests
    /// shorten it.
    pub send_wait: Duration,
}

impl Worker {
    /// Starts `program args…` and waits for its `ready`.
    pub fn spawn(program: &Path, args: &[OsString], gate: &Gate) -> Result<Self, Stop> {
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let mut child = command
            .spawn()
            .wrap_err_with(|| format!("could not start {}", program.display()))?;
        let stdout = child.stdout.take().expect("piped above");
        let stderr = child.stderr.take().expect("piped above");
        let stdin = child.stdin.take().expect("piped above");
        let (sender, events) = mpsc::sync_channel(EVENT_QUEUE);
        let (requests, outgoing) = mpsc::sync_channel::<Vec<u8>>(SEND_QUEUE);
        let queued = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(());
        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL)));
        let spawned = (|| -> Result<Vec<JoinHandle<()>>> {
            Ok(vec![
                {
                    let (queued, closed, alive) = (queued.clone(), closed.clone(), alive.clone());
                    thread::Builder::new()
                        .name("speaker-worker-out".into())
                        .spawn(move || {
                            let _alive = alive;
                            read_events(stdout, &sender, &queued, &closed);
                        })
                        .wrap_err("could not read the speaker worker")?
                },
                {
                    let (tail, alive) = (tail.clone(), alive.clone());
                    thread::Builder::new()
                        .name("speaker-worker-err".into())
                        .spawn(move || {
                            let _alive = alive;
                            drain(stderr, &tail);
                        })
                        .wrap_err("could not read the speaker worker")?
                },
                {
                    let alive = alive.clone();
                    thread::Builder::new()
                        .name("speaker-worker-in".into())
                        .spawn(move || {
                            let _alive = alive;
                            write_requests(stdin, &outgoing);
                        })
                        .wrap_err("could not write to the speaker worker")?
                },
            ])
        })();
        let readers = match spawned {
            Ok(readers) => readers,
            Err(error) => {
                closed.store(true, Ordering::Release);
                kill_group(&mut child);
                return Err(Stop::Failed(error));
            }
        };
        let mut worker = Self {
            stdin: Some(requests),
            child,
            events,
            queued,
            closed,
            alive,
            unknown: 0,
            stderr: tail,
            readers,
            paused: false,
            protocol: PROTOCOL,
            protocol_minor: None,
            control: None,
            asked: None,
            program_sha256: None,
            name: None,
            embedding_model: None,
            silence: SILENCE,
            send_wait: SEND_WAIT,
        };
        match worker.next(gate, STARTUP)? {
            Event::Ready {
                protocol,
                worker: name,
                protocol_minor,
            } if protocol == PROTOCOL || protocol == PROTOCOL_3 => {
                worker.name = name;
                worker.protocol = protocol;
                worker.protocol_minor = protocol_minor;
                worker.program_sha256 = program_sha256(program);
                Ok(worker)
            }
            Event::Ready { protocol, .. } => Err(Stop::Failed(eyre!(
                "the speaker worker speaks protocol {protocol}, not this Hex's {PROTOCOL} or {PROTOCOL_3}"
            ))),
            other => Err(Stop::Failed(eyre!(
                "the speaker worker began with {other:?} instead of ready"
            ))),
        }
    }

    /// Hands one request line to the writer. Waits at most
    /// [`Self::send_wait`] for a worker that is not reading (while it is
    /// paused for dictation, the wait doesn't count), so every caller gets
    /// back to cancellation and cleanup.
    pub fn send(&mut self, request: &Value) -> Result<()> {
        self.send_gated(request, None)
    }

    /// [`Self::send`], also giving up at once when `gate` is stopped and
    /// pausing the worker while dictation is busy during the wait.
    pub fn send_gated(&mut self, request: &Value, gate: Option<&Gate>) -> Result<()> {
        self.asked = request.get("id").and_then(Value::as_str).map(str::to_owned);
        let mut line = serde_json::to_vec(request)?;
        line.push(b'\n');
        let mut waited = Duration::ZERO;
        loop {
            if let Some(gate) = gate {
                if gate.stopped() {
                    return Err(eyre!("stopped"));
                }
                match (gate.dictation_busy(), self.paused) {
                    (true, false) => self.pause(),
                    (false, true) => self.resume(),
                    _ => {}
                }
            }
            let stdin = self
                .stdin
                .as_ref()
                .ok_or_else(|| eyre!("the speaker worker's input is closed"))?;
            match stdin.try_send(line) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(_)) => {
                    return Err(eyre!("the speaker worker stopped listening"));
                }
                Err(TrySendError::Full(back)) => line = back,
            }
            if waited >= self.send_wait {
                return Err(eyre!(
                    "the speaker worker stopped reading for {} s",
                    self.send_wait.as_secs()
                ));
            }
            thread::sleep(POLL);
            if !self.paused {
                waited += POLL;
            }
        }
    }

    /// Takes the next thing the reader passed on, releasing its bytes.
    fn take(&self, wait: Duration) -> Result<Incoming, RecvTimeoutError> {
        self.events.recv_timeout(wait).map(|(incoming, bytes)| {
            self.queued.fetch_sub(bytes, Ordering::AcqRel);
            incoming
        })
    }

    /// Bytes of event lines read ahead and not yet taken.
    #[cfg(test)]
    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }

    /// Something that tells whether any of this worker's pipe threads still
    /// runs, after the worker is gone.
    #[cfg(test)]
    pub fn threads(&self) -> std::sync::Weak<()> {
        Arc::downgrade(&self.alive)
    }

    /// The next event. Stops the group while dictation is busy and resumes
    /// it after, fails after `quiet` of silence while running, and returns
    /// [`Stop::Cancelled`] once the gate is stopped.
    pub fn next(&mut self, gate: &Gate, quiet: Duration) -> Result<Event, Stop> {
        let mut heard = Instant::now();
        loop {
            if gate.stopped() {
                self.resume();
                return Err(Stop::Cancelled);
            }
            match (gate.dictation_busy(), self.paused) {
                (true, false) => self.pause(),
                (false, true) => {
                    self.resume();
                    heard = Instant::now();
                }
                _ => {}
            }
            if self.paused {
                heard = Instant::now();
            }
            let received = self.take(POLL);
            if let Ok(Incoming::Event(_) | Incoming::Bad(_)) = &received {
                heard = Instant::now();
            }
            match received {
                Ok(Incoming::Event(Event::Error {
                    rejected: true, id, ..
                })) if self.control_refused(id.as_ref().and_then(Value::as_str)) => {}
                Ok(Incoming::Event(Event::Error {
                    rejected: true,
                    terminal: false,
                    id,
                    code,
                    message,
                    ..
                })) if !self.refuses_asked(id.as_ref().and_then(Value::as_str)) => {
                    // Refused with no effect, and not the request the job
                    // waits on: the run goes on.
                    tracing::warn!(code, message, "the speaker worker refused a request");
                }
                Ok(Incoming::Event(Event::JobsPaused | Event::JobsResumed)) => {
                    self.control = None;
                }
                Ok(Incoming::Event(Event::Error { code, message, .. })) => {
                    return Err(Stop::Failed(eyre!(
                        "the speaker worker failed ({code}): {message}{}",
                        self.tail()
                    )));
                }
                Ok(Incoming::Event(Event::Other)) => {
                    self.unknown += 1;
                    if self.unknown > UNKNOWN_EVENTS {
                        return Err(Stop::Failed(eyre!(
                            "the speaker worker sent more than {UNKNOWN_EVENTS} events in a row that Hex doesn't know{}",
                            self.tail()
                        )));
                    }
                    return Ok(Event::Other);
                }
                Ok(Incoming::Event(event)) => {
                    self.unknown = 0;
                    return Ok(event);
                }
                Ok(Incoming::Bad(why)) => {
                    return Err(Stop::Failed(eyre!("{why}{}", self.tail())));
                }
                Ok(Incoming::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    // Its output is closed; it may still be running. Give it
                    // a moment to exit (cancellation still counts), then
                    // its group is killed: never an unbounded wait.
                    self.resume();
                    let until = Instant::now() + EXIT_GRACE;
                    let mut status = None;
                    while Instant::now() < until {
                        if gate.stopped() {
                            return Err(Stop::Cancelled);
                        }
                        match self.child.try_wait() {
                            Ok(Some(exited)) => {
                                status = Some(exited);
                                break;
                            }
                            Ok(None) => thread::sleep(POLL),
                            Err(_) => break,
                        }
                    }
                    if status.is_none() {
                        kill_group(&mut self.child);
                    }
                    // Its last words on stderr, which usually say why.
                    let until = Instant::now() + Duration::from_millis(500);
                    while self
                        .readers
                        .get(1)
                        .is_some_and(|reader| !reader.is_finished())
                        && Instant::now() < until
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    return Err(Stop::Failed(eyre!(
                        "the speaker worker {}{}",
                        status.map_or("closed its output and was stopped".into(), |status| {
                            format!("stopped ({status})")
                        }),
                        self.tail()
                    )));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if heard.elapsed() > quiet {
                        return Err(Stop::Failed(eyre!(
                            "the speaker worker said nothing for {} s{}",
                            quiet.as_secs(),
                            self.tail()
                        )));
                    }
                }
            }
        }
    }

    /// Loads models; `request` is the whole `load` request.
    pub fn load(&mut self, request: &Value, gate: &Gate) -> Result<(), Stop> {
        self.send(request)?;
        loop {
            match self.next(gate, STARTUP)? {
                Event::Loaded { embedder } => {
                    self.embedding_model = embedder.and_then(|embedder| embedder.sha256);
                    return Ok(());
                }
                Event::Ready { .. } | Event::Other => {}
                other => {
                    return Err(Stop::Failed(eyre!(
                        "the speaker worker answered load with {other:?}"
                    )));
                }
            }
        }
    }

    /// Analyzes one WAV file as job `job`.
    pub fn analyze(
        &mut self,
        job: &str,
        track: &Path,
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis, Stop> {
        let options = json!({"progress_interval_sec": 1.0});
        self.send_gated(
            &json!({
                "op": "analyze",
                "id": job,
                "job": job,
                "source": {"wav": track},
                "options": options,
            }),
            Some(gate),
        )?;
        let mut queued_as: Option<String> = None;
        loop {
            let event = match self.next(gate, self.silence) {
                Err(Stop::Cancelled) => {
                    let queued = queued_as.clone();
                    self.cancel_as(job, queued.as_deref());
                    return Err(Stop::Cancelled);
                }
                other => other?,
            };
            match event {
                Event::Queued { generation } => queued_as = generation,
                Event::Other | Event::Ready { .. } => {}
                // A late event of an earlier generation (protocol 3) is not
                // this job's.
                Event::Started {
                    generation: Some(other),
                    ..
                }
                | Event::Progress {
                    generation: Some(other),
                    ..
                } if queued_as.as_ref().is_some_and(|queued| *queued != other) => {}
                Event::Started { total_sec, .. } => progress(Progress {
                    done_ms: 0,
                    total_ms: ms(total_sec),
                }),
                Event::Progress {
                    done_sec,
                    total_sec,
                    ..
                } => progress(Progress {
                    done_ms: ms(done_sec),
                    total_ms: ms(total_sec),
                }),
                Event::Result {
                    spans,
                    speakers,
                    voices,
                    generation,
                    model,
                    settings,
                    source,
                } => {
                    // Accepted only for the generation this job was queued as
                    // (protocol 3 names both; the first terminal wins).
                    let other = match (&queued_as, &generation) {
                        (Some(queued), Some(answered)) => queued != answered,
                        (None, None) => false,
                        _ => self.protocol == PROTOCOL_3,
                    };
                    if other {
                        return Err(Stop::Failed(eyre!(
                            "the speaker worker answered with another generation"
                        )));
                    }
                    let generation = generation.or(queued_as);
                    let kept: Vec<&WireSpan> = spans
                        .iter()
                        .filter(|span| ms(span.end) > ms(span.start))
                        .collect();
                    let mut engine_voices: Vec<EngineVoice> = speakers
                        .into_iter()
                        .map(|speaker| EngineVoice {
                            voice: speaker.speaker,
                            embedding: speaker.embedding.filter(|vector| !vector.is_empty()),
                        })
                        .collect();
                    engine_voices.extend(voices.iter().map(|voice| EngineVoice {
                        voice: voice.speaker,
                        embedding: voice.embedding.clone().filter(|vector| !vector.is_empty()),
                    }));
                    return Ok(TrackAnalysis {
                        spans: kept.iter().map(|span| span.voice()).collect(),
                        voices: engine_voices,
                        embedding_model: self.embedding_model.clone(),
                        extra: TrackExtra {
                            worker_generation: generation,
                            worker_sha256: self.program_sha256.clone(),
                            audio_sha256: source.and_then(|source| source.audio_sha256),
                            model,
                            settings,
                            sids: kept.iter().filter_map(|span| span.sid).collect(),
                            overlap_ms: kept.iter().map(|span| ms(span.overlap_sec)).collect(),
                            voices: voices
                                .iter()
                                .map(|voice| VoiceExtra {
                                    voice: voice.speaker,
                                    embedding_sec: voice.embedding_sec,
                                    seeds: voice
                                        .seeds
                                        .iter()
                                        .map(|seed| (seed.key.clone(), seed.cosine))
                                        .collect(),
                                })
                                .collect(),
                            lines: Vec::new(),
                        },
                    });
                }
                Event::Cancelled { .. } => return Err(Stop::Cancelled),
                other => {
                    return Err(Stop::Failed(eyre!(
                        "the speaker worker answered analyze with {other:?}"
                    )));
                }
            }
        }
    }

    /// Protocol 3: "who said this time range?" for each range (seconds on
    /// the track's clock) against the retained analysis of `job`, in
    /// requests within the worker's limits.
    pub fn attribute(
        &mut self,
        job: &str,
        generation: Option<&str>,
        ranges: &[(f64, f64)],
        gate: &Gate,
    ) -> Result<Vec<WireAttribution>, Stop> {
        self.attribute_in("job", job, generation, ranges, gate)
    }

    /// [`Self::attribute`] against a retained (closed) live track.
    pub fn attribute_track(
        &mut self,
        track: &str,
        generation: Option<&str>,
        ranges: &[(f64, f64)],
        gate: &Gate,
    ) -> Result<Vec<WireAttribution>, Stop> {
        self.attribute_in("track", track, generation, ranges, gate)
    }

    fn attribute_in(
        &mut self,
        key: &str,
        job: &str,
        generation: Option<&str>,
        ranges: &[(f64, f64)],
        gate: &Gate,
    ) -> Result<Vec<WireAttribution>, Stop> {
        const MOST_RANGES: usize = 20_000;
        const MOST_SECONDS: f64 = 7_000.0;
        let mut answers = Vec::with_capacity(ranges.len());
        let mut at = 0;
        while at < ranges.len() {
            let mut until = at;
            let mut seconds = 0.0;
            while until < ranges.len()
                && until - at < MOST_RANGES
                && (until == at || seconds + (ranges[until].1 - ranges[until].0) <= MOST_SECONDS)
            {
                seconds += ranges[until].1 - ranges[until].0;
                until += 1;
            }
            let mut request = json!({
                "op": "attribute",
                "id": format!("{job}-attribute-{at}"),
                key: job,
                "ranges": ranges[at..until]
                    .iter()
                    .map(|(start, end)| json!({"start": start, "end": end}))
                    .collect::<Vec<_>>(),
            });
            if let Some(generation) = generation {
                request["generation"] = generation.into();
            }
            self.send_gated(&request, Some(gate))?;
            loop {
                match self.next(gate, self.silence)? {
                    Event::Attribution {
                        results,
                        generation: answered,
                    } => {
                        // Evidence about another analysis never votes, and
                        // on protocol 3 an answer must say which it is about.
                        if self.protocol == PROTOCOL_3 && generation.is_some() && answered.is_none()
                        {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker answered who said what without its analysis"
                            )));
                        }
                        if let (Some(asked), Some(answered)) = (generation, &answered)
                            && asked != answered
                        {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker answered who said what about another analysis"
                            )));
                        }
                        if results.len() != until - at {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker answered {} ranges of {}",
                                results.len(),
                                until - at
                            )));
                        }
                        answers.extend(results);
                        break;
                    }
                    Event::Other | Event::Progress { .. } => {}
                    other => {
                        return Err(Stop::Failed(eyre!(
                            "the speaker worker answered attribute with {other:?}"
                        )));
                    }
                }
            }
            at = until;
        }
        Ok(answers)
    }

    /// Protocol 3: one embedding per span (seconds on the file's clock) of
    /// `track`, as embedding jobs within the worker's limits; `None` for a
    /// span too short to embed.
    pub fn embed(
        &mut self,
        job: &str,
        track: &Path,
        spans: &[(f64, f64)],
        gate: &Gate,
    ) -> Result<Vec<Option<Vec<f32>>>, Stop> {
        const MOST_SPANS: usize = 512;
        let mut vectors = Vec::with_capacity(spans.len());
        for (index, chunk) in spans.chunks(MOST_SPANS).enumerate() {
            let name = format!("{job}-embed-{index}");
            self.send_gated(
                &json!({
                    "op": "embed",
                    "id": name,
                    "job": name,
                    "source": {"wav": track},
                    "spans": chunk
                        .iter()
                        .map(|(start, end)| json!({"start": start, "end": end}))
                        .collect::<Vec<_>>(),
                    "pool": false,
                }),
                Some(gate),
            )?;
            let mut queued_as: Option<String> = None;
            loop {
                let event = match self.next(gate, self.silence) {
                    Err(Stop::Cancelled) => {
                        let queued = queued_as.clone();
                        self.cancel_as(&name, queued.as_deref());
                        return Err(Stop::Cancelled);
                    }
                    other => other?,
                };
                match event {
                    Event::Queued { generation } => queued_as = generation,
                    Event::Embeddings {
                        vectors: got,
                        generation,
                        model_sha256,
                    } => {
                        // Protocol 3 says whose job and which embedder: an
                        // answer that does not is not trusted.
                        if self.protocol == PROTOCOL_3
                            && (generation.is_none() || model_sha256.is_none())
                        {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker embedded without its generation or model"
                            )));
                        }
                        if let (Some(queued), Some(answered)) = (&queued_as, &generation)
                            && queued != answered
                        {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker embedded for another job"
                            )));
                        }
                        // Embeddings are compared only within one embedder.
                        if let (Some(loaded), Some(made)) = (&self.embedding_model, &model_sha256)
                            && loaded != made
                        {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker embedded with another model than it loaded"
                            )));
                        }
                        let got: Vec<Option<Vec<f32>>> = got
                            .into_iter()
                            .map(|vector| vector.filter(|v| unit_vector(v)))
                            .collect();
                        if got.len() != chunk.len() {
                            return Err(Stop::Failed(eyre!(
                                "the speaker worker embedded {} spans of {}",
                                got.len(),
                                chunk.len()
                            )));
                        }
                        vectors.extend(got);
                        break;
                    }
                    Event::Started { .. } | Event::Progress { .. } | Event::Other => {}
                    Event::Cancelled { .. } => return Err(Stop::Cancelled),
                    other => {
                        return Err(Stop::Failed(eyre!(
                            "the speaker worker answered embed with {other:?}"
                        )));
                    }
                }
            }
        }
        Ok(vectors)
    }

    /// Protocol 3: lets the worker drop a retained analysis.
    pub fn release(&mut self, job: &str) {
        if self.protocol == PROTOCOL_3 {
            let _ = self.offer(&json!({"op": "release", "job": job}));
        }
    }

    /// Asks the worker to cancel `job` and waits briefly for it to say so;
    /// the group is killed on drop either way. Only that job's terminal ends
    /// the wait (its protocol 3 `generation`, when known), never another's.
    fn cancel_as(&mut self, job: &str, generation: Option<&str>) {
        if self.send(&json!({"op": "cancel", "job": job})).is_err() {
            return;
        }
        // The job's first terminal event ends it, whichever it is: it may
        // have finished as the cancel went out (protocol 3.1: `unknown_job`
        // then, and its terminal is on the way or already here).
        let until = Instant::now() + CANCEL_GRACE;
        while Instant::now() < until {
            let ours = |answered: &Option<String>| match (generation, answered) {
                (Some(asked), Some(answered)) => asked == answered,
                _ => true,
            };
            match self.take(POLL) {
                Ok(Incoming::Event(Event::Cancelled { job: ended }))
                    if ended.as_deref().is_none_or(|ended| ended == job) =>
                {
                    return;
                }
                Ok(Incoming::Event(
                    Event::Result {
                        generation: answered,
                        ..
                    }
                    | Event::Embeddings {
                        generation: answered,
                        ..
                    },
                )) if ours(&answered) => return,
                Ok(Incoming::Eof | Incoming::Bad(_)) | Err(RecvTimeoutError::Disconnected) => {
                    return;
                }
                Ok(Incoming::Event(Event::Error {
                    terminal: true,
                    job: Some(ended),
                    ..
                })) if ended == job => return,
                _ => {}
            }
        }
    }

    /// Opens live track `track` for 16 kHz mono 16-bit samples, its clock
    /// starting at `t0_sec`, with `seeds` (voices heard before, which the
    /// worker only scores). Fails when it is refused, the worker fails, or
    /// it does not answer by `deadline`.
    pub fn open_live(
        &mut self,
        track: &str,
        t0_sec: f64,
        seeds: Option<&Value>,
        deadline: Instant,
    ) -> Result<(), String> {
        let mut options = json!({"t0_sec": t0_sec});
        if let Some(seeds) = seeds {
            options["seeds"] = json!({
                "embedder_sha256": self.embedding_model,
                "voices": seeds,
            });
        }
        let request = json!({
            "op": "live_open",
            "id": format!("live-open-{track}"),
            "track": track,
            "sample_rate": 16_000,
            "format": "s16le",
            "options": options,
        });
        self.send(&request).map_err(|error| error.to_string())?;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("the speaker worker did not open the live track in time".into());
            }
            match self.poll(left.min(POLL)) {
                Ok(Some(Event::LiveOpened { track: opened, .. })) if opened == track => {
                    return Ok(());
                }
                Ok(Some(Event::Error { code, message, .. })) => {
                    return Err(format!(
                        "the speaker worker refused the live track ({code}): {message}"
                    ));
                }
                Ok(_) => {}
                Err(Stop::Failed(error)) => return Err(error.to_string()),
                Err(Stop::Cancelled) => return Err("stopped".into()),
            }
        }
    }

    /// Hands a piece of a live track's audio to the writer without waiting:
    /// false when its queue is full (the worker is behind) or closed.
    pub fn offer_live_audio(&self, track: &str, samples: &[i16]) -> bool {
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        self.offer(&json!({
            "op": "live_audio",
            "track": track,
            "data": base64(&bytes),
        }))
    }

    /// Asks the worker to close live track `track` (its terminal
    /// `live_closed` follows), without waiting.
    pub fn offer_live_close(&self, track: &str) -> bool {
        self.offer(
            &json!({"op": "live_close", "id": format!("live-close-{track}"), "track": track}),
        )
    }

    /// The next event within `wait`, pausing nothing: `None` when none came.
    /// Fails once the worker is gone (its output closed, or a line that is
    /// not an event).
    pub fn poll(&mut self, wait: Duration) -> Result<Option<Event>, Stop> {
        match self.take(wait) {
            Ok(Incoming::Event(event)) => Ok(Some(event)),
            Ok(Incoming::Bad(why)) => Err(Stop::Failed(eyre!("{why}{}", self.tail()))),
            Ok(Incoming::Eof) | Err(RecvTimeoutError::Disconnected) => {
                // Give stderr a moment to say why.
                let until = Instant::now() + Duration::from_millis(200);
                while self
                    .readers
                    .get(1)
                    .is_some_and(|reader| !reader.is_finished())
                    && Instant::now() < until
                {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(Stop::Failed(eyre!(
                    "the speaker worker closed its output{}",
                    self.tail()
                )))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
        }
    }

    /// Sends a piece of a live track's audio.
    #[cfg(test)]
    pub fn live_audio(&mut self, track: &str, samples: &[i16]) -> Result<()> {
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        self.send(&json!({
            "op": "live_audio",
            "track": track,
            "data": base64(&bytes),
        }))
    }

    /// The next live update, if one arrives within `wait`.
    #[cfg(test)]
    pub fn live_update(&mut self, gate: &Gate, wait: Duration) -> Result<Option<LiveUpdate>, Stop> {
        let until = Instant::now() + wait;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            match self.next(gate, left) {
                Ok(Event::LiveUpdate {
                    track,
                    frontier,
                    settled_until,
                    spans,
                    remove,
                    merges,
                    ..
                }) => {
                    return Ok(Some(live_update_of(
                        track,
                        frontier,
                        settled_until,
                        &spans,
                        remove,
                        merges,
                    )));
                }
                Ok(_) => {}
                Err(Stop::Failed(_)) if Instant::now() >= until => return Ok(None),
                Err(stop) => return Err(stop),
            }
        }
    }

    /// Asks for a clean exit; the group is killed on drop regardless.
    pub fn shutdown(mut self) {
        let _ = self.send(&json!({"op": "shutdown"}));
        self.stdin = None;
        let until = Instant::now() + CANCEL_GRACE;
        while Instant::now() < until {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => thread::sleep(POLL),
            }
        }
    }

    fn tail(&self) -> String {
        let tail = self
            .stderr
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let text = String::from_utf8_lossy(tail.make_contiguous_copy().as_slice())
            .trim()
            .to_string();
        if text.is_empty() {
            String::new()
        } else {
            format!(": {}", text.lines().last().unwrap_or_default())
        }
    }

    /// Sends `signal` to the worker's group; false when it could not.
    #[cfg(unix)]
    fn signal(&self, signal: i32) -> bool {
        // The child leads its own group, so its pid is the group id.
        let group = self.child.id() as i32;
        // SAFETY: killpg only sends a signal to the group Hex started.
        let sent = unsafe { libc::killpg(group, signal) } == 0;
        if !sent {
            tracing::warn!(
                signal,
                error = %std::io::Error::last_os_error(),
                "could not signal the speaker worker"
            );
        }
        sent
    }

    /// Stops the group while dictation is busy. Only a stop that was sent
    /// counts as paused: a worker that could not be stopped keeps its
    /// silence budget running instead of being trusted to be idle.
    fn pause(&mut self) {
        if self.protocol == PROTOCOL_3 {
            // The worker's reader acts on it at once; its job waits between
            // pieces. Only a request handed over counts as paused.
            self.paused = self.offer(&json!({"op": "jobs_pause", "id": JOBS_PAUSE}));
            if self.paused {
                self.control = Some(JOBS_PAUSE);
            }
            return;
        }
        #[cfg(unix)]
        {
            self.paused = self.signal(libc::SIGSTOP);
        }
        #[cfg(not(unix))]
        {
            self.paused = true;
        }
    }

    fn resume(&mut self) {
        if self.paused {
            if self.protocol == PROTOCOL_3 {
                // Kept paused until the resume is handed over.
                self.paused = !self.offer(&json!({"op": "jobs_resume", "id": JOBS_RESUME}));
                if !self.paused {
                    self.control = Some(JOBS_RESUME);
                }
                return;
            }
            #[cfg(unix)]
            self.signal(libc::SIGCONT);
            self.paused = false;
        }
    }

    /// Protocol 3.1: a refused control had no effect at all. A refused
    /// pause leaves the jobs running and a refused resume leaves them
    /// paused; either is asked again at the next poll. True when `id` was
    /// one of Hex's controls.
    /// Whether a refusal echoing `id` is of the request the job waits on.
    fn refuses_asked(&self, id: Option<&str>) -> bool {
        matches!((id, self.asked.as_deref()), (Some(id), Some(asked)) if id == asked)
    }

    fn control_refused(&mut self, id: Option<&str>) -> bool {
        let Some(control) = self.control else {
            return false;
        };
        if id.is_some_and(|id| id != control) {
            return false;
        }
        self.control = None;
        match control {
            JOBS_PAUSE => {
                tracing::warn!("the speaker worker refused to pause; asking again");
                self.paused = false;
                true
            }
            JOBS_RESUME => {
                tracing::warn!("the speaker worker refused to resume; asking again");
                self.paused = true;
                true
            }
            _ => false,
        }
    }

    /// Hands a request to the writer without waiting: false when its queue
    /// is full or closed (tried again at the next poll).
    fn offer(&self, request: &Value) -> bool {
        let Some(stdin) = &self.stdin else {
            return false;
        };
        let Ok(mut line) = serde_json::to_vec(request) else {
            return false;
        };
        line.push(b'\n');
        stdin.try_send(line).is_ok()
    }

    /// The protocol this worker speaks.
    pub fn protocol(&self) -> u32 {
        self.protocol
    }
}

/// A vector Hex compares: finite, of unit length (the worker sends
/// L2-normalised embeddings; anything else is not comparable evidence).
fn unit_vector(vector: &[f32]) -> bool {
    !vector.is_empty()
        && vector.iter().all(|value| value.is_finite())
        && (vector.iter().map(|value| value * value).sum::<f32>().sqrt() - 1.0).abs() < 0.01
}

/// SHA-256 of the worker program, so each run records exactly which
/// engine made it (protocol 3.1: pin the executable's hash).
fn program_sha256(program: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(program).ok()?;
    Some(
        Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

/// Kills `child`'s whole group (it leads its own) and reaps it.
fn kill_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let group = child.id() as i32;
        // SAFETY: killpg only sends signals to the group Hex started.
        unsafe {
            libc::killpg(group, libc::SIGCONT);
            libc::killpg(group, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stdin = None;
        // Every pipe thread's wait ends on this, whatever its queue holds.
        self.closed.store(true, Ordering::Release);
        kill_group(&mut self.child);
        // The group is dead, so the pipes close and the readers end; one
        // held open by a process that left the group is abandoned rather
        // than waited for.
        let until = Instant::now() + JOIN_GRACE;
        for reader in self.readers.drain(..) {
            while !reader.is_finished() && Instant::now() < until {
                thread::sleep(Duration::from_millis(10));
            }
            if reader.is_finished() {
                let _ = reader.join();
            } else {
                tracing::warn!("a speaker worker pipe stayed open after its process group ended");
            }
        }
    }
}

/// A [`SpeakerEngine`] backed by a worker process, started on first use
/// and shut down when the engine is dropped (one per run).
pub struct WorkerEngine {
    program: PathBuf,
    args: Vec<OsString>,
    load: Option<Value>,
    worker: Option<Worker>,
    jobs: u32,
    #[cfg(test)]
    pub(super) silence: Option<Duration>,
}

impl WorkerEngine {
    pub fn new(program: PathBuf, args: Vec<OsString>, load: Option<Value>) -> Self {
        Self {
            program,
            args,
            load,
            worker: None,
            jobs: 0,
            #[cfg(test)]
            silence: None,
        }
    }

    fn worker(&mut self, gate: &Gate) -> Result<&mut Worker, Stop> {
        if self.worker.is_none() {
            let mut worker = Worker::spawn(&self.program, &self.args, gate)?;
            #[cfg(test)]
            if let Some(silence) = self.silence {
                worker.silence = silence;
            }
            if let Some(load) = &self.load {
                worker.load(load, gate)?;
            }
            self.worker = Some(worker);
        }
        Ok(self.worker.as_mut().expect("started above"))
    }
}

impl SpeakerEngine for WorkerEngine {
    fn id(&self) -> String {
        self.worker
            .as_ref()
            .and_then(|worker| worker.name.clone())
            .unwrap_or_else(|| {
                self.program
                    .file_name()
                    .map_or_else(|| "worker".into(), |name| name.to_string_lossy().into())
            })
    }

    fn analyze(
        &mut self,
        track: &Path,
        lines: &[(u64, u64)],
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis> {
        gate.check()?;
        self.jobs += 1;
        let job = format!("track-{}", self.jobs);
        // The models Hex loaded, which a protocol 3 result must name.
        let asked: Vec<(&'static str, Value)> = self
            .load
            .as_ref()
            .map(|load| {
                [
                    ("diarizer", "diarizer_sha256"),
                    ("embedder", "embedder_sha256"),
                ]
                .into_iter()
                .filter_map(|(model, field)| Some((field, load.get(model)?.get("sha256")?.clone())))
                .collect()
            })
            .unwrap_or_default();
        let result = self.worker(gate).and_then(|worker| {
            let mut analysis = worker.analyze(&job, track, gate, progress)?;
            if worker.protocol() == PROTOCOL_3
                && let Some(model) = &analysis.extra.model
                && let Some((field, _)) = asked
                    .iter()
                    .find(|(field, sha256)| model.get(*field).is_some_and(|said| said != sha256))
            {
                return Err(Stop::Failed(eyre!(
                    "the speaker worker answered with another model than Hex loaded ({field})"
                )));
            }
            if worker.protocol() == PROTOCOL_3 && !lines.is_empty() {
                analysis.extra.lines =
                    super::evidence::line_evidence(worker, &job, lines, &analysis, gate)?;
                worker.release(&job);
            }
            Ok(analysis)
        });
        match result {
            Ok(analysis) => Ok(analysis),
            Err(stop) => {
                // A failed or cancelled worker is never reused.
                self.worker = None;
                match stop {
                    Stop::Cancelled => Err(eyre!("stopped")),
                    Stop::Failed(error) => Err(error),
                }
            }
        }
    }
}

impl Drop for WorkerEngine {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.shutdown();
        }
    }
}
