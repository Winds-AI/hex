//! The boundary every speaker engine sits behind. An engine gets one audio
//! track and returns timed voice spans, each with the engine's confidence
//! when it gives one, plus what it knows about each voice as a whole (its
//! embedding); voice ids only need to agree within one track. Storage,
//! reconciliation, and the pane never see which engine ran.
//!
//! Engines run in a child process ([`super::worker`]) speaking a speaker
//! worker protocol (newline-delimited JSON requests and events). The
//! engine for the after-call pass is `hexspk-worker` (its protocol 3:
//! generations, `attribute` for who said each transcript line, `embed`,
//! `jobs_pause`/`jobs_resume` while dictating; it holds no names), loaded
//! with the two models Hex installs and verifies itself. A build that does
//! not ship it falls back to Hex's own Sortformer as `hex speaker-worker`
//! ([`super::serve`], protocol 1); `HEX_SPEAKER_ENGINE` names any other
//! worker. A crash, hang, or runaway output in the child can't take Hex,
//! recording, or dictation down.
//!
//! The live types ([`LiveUpdate`], [`LiveTrack`]) follow protocol 3's host
//! algorithm exactly; [`super::live`] feeds them from a recording.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use color_eyre::eyre::{Result, eyre};

/// The worker protocol Hex's own Sortformer worker speaks.
pub(crate) const PROTOCOL: u32 = 1;
/// The protocol of `hexspk-worker` (its `PROTOCOL.md`), which Hex also
/// speaks: generations, attribution, embeddings, pausing by request.
pub(crate) const PROTOCOL_3: u32 = 3;
/// How often a waiting run looks at dictation and cancellation again.
const DICTATION_POLL: Duration = Duration::from_millis(100);

/// One stretch of one voice on a track's own timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceSpan {
    pub start_ms: u64,
    pub end_ms: u64,
    /// The voice, the same number for the same voice within one track.
    pub voice: u32,
    /// How sure the engine is that this voice spoke here, 0 to 1, when it
    /// says. Kept apart from how much of a line a voice covers.
    pub score: Option<f32>,
    /// A voice embedding of just this span, when the engine gives one.
    pub embedding: Option<Vec<f32>>,
}

/// What the engine knows about one voice of a track as a whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineVoice {
    pub voice: u32,
    /// Its mean voice embedding (unit length), when the engine has one.
    pub embedding: Option<Vec<f32>>,
}

/// An engine's answer for one track.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackAnalysis {
    pub spans: Vec<VoiceSpan>,
    pub voices: Vec<EngineVoice>,
    /// The embedding model, by its SHA-256 or name: embeddings from
    /// different models are never compared.
    pub embedding_model: Option<String>,
    /// What a protocol 3 engine adds; empty for others.
    pub extra: TrackExtra,
}

/// What a protocol 3 engine says about a track's run beyond its spans:
/// its generation, the audio it analysed, what the result depends on, its
/// span ids and overlap, each voice's embedding basis and seed scores, and
/// its own verdict on each transcript line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackExtra {
    pub worker_generation: Option<String>,
    /// SHA-256 of the worker program.
    pub worker_sha256: Option<String>,
    pub audio_sha256: Option<String>,
    pub model: Option<serde_json::Value>,
    pub settings: Option<serde_json::Value>,
    /// Per span, in the order of `spans`: the engine's id and how much of
    /// it another voice talks over.
    pub sids: Vec<u64>,
    pub overlap_ms: Vec<u64>,
    pub voices: Vec<VoiceExtra>,
    /// The engine's own answer for each transcript line (`attribute`) and
    /// the naming rules' evidence for it, keyed by the line's span on the
    /// track's clock.
    pub lines: Vec<LineEvidence>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VoiceExtra {
    pub voice: u32,
    pub embedding_sec: Option<f32>,
    /// Remembered voices scored against it: (Hex's key, cosine).
    pub seeds: Vec<(String, f32)>,
}

/// "Who said this line?" as the engine answered it, with what the naming
/// rules need: seconds per voice active in it, clean speech of its dominant
/// voice and how much that sounds like the voice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineEvidence {
    pub start_ms: u64,
    pub end_ms: u64,
    /// The voice that said it, or none (`reason` says why).
    pub speaker: Option<u32>,
    pub reason: Option<String>,
    pub breakdown_ms: Vec<(u32, u64)>,
    pub speech_ms: u64,
    pub clean_ms: Option<u64>,
    pub cosine: Option<f32>,
}

/// How far a track's analysis is, in milliseconds of audio.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Progress {
    pub done_ms: u64,
    pub total_ms: u64,
}

/// A speaker engine.
pub trait SpeakerEngine {
    /// The engine and model, as the speakers file records it.
    fn id(&self) -> String;
    /// The voices heard on one WAV track. `lines` are the transcript's
    /// lines on that track (milliseconds on the track's own clock), for an
    /// engine that answers who said each one; others ignore them.
    /// `progress` hears how far it is; the gate pauses it while dictation is
    /// busy and stops it when the run is cancelled.
    fn analyze(
        &mut self,
        track: &Path,
        lines: &[(u64, u64)],
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis>;
}

/// Lets a run yield and stop: [`Gate::check`] waits while dictation is
/// busy and fails once the run is cancelled or Hex quits. A child engine is
/// paused outright (not just between pieces of work) while dictation is
/// busy, see [`super::worker`].
pub struct Gate<'a> {
    cancelled: &'a AtomicBool,
    /// A test's stand-in for dictation being busy.
    #[cfg(test)]
    busy: Option<&'a AtomicBool>,
}

impl<'a> Gate<'a> {
    pub fn new(cancelled: &'a AtomicBool) -> Self {
        Self {
            cancelled,
            #[cfg(test)]
            busy: None,
        }
    }

    /// A gate whose dictation is `busy`, for tests.
    #[cfg(test)]
    pub fn with_dictation(cancelled: &'a AtomicBool, busy: &'a AtomicBool) -> Self {
        Self {
            cancelled,
            busy: Some(busy),
        }
    }

    pub fn stopped(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || crate::desktop::process_exit::quitting()
    }

    /// Whether dictation is capturing or transcribing now.
    pub fn dictation_busy(&self) -> bool {
        #[cfg(test)]
        if let Some(busy) = self.busy {
            return busy.load(Ordering::Relaxed);
        }
        crate::transcription::engine::dictation_busy()
    }

    /// Call before each unit of work.
    pub fn check(&self) -> Result<()> {
        loop {
            if self.stopped() {
                return Err(eyre!("stopped"));
            }
            if !self.dictation_busy() {
                return Ok(());
            }
            thread::sleep(DICTATION_POLL);
        }
    }
}

/// `hexspk-worker`, the speaker engine of protocol 3, when this Hex has it:
/// `HEX_SPEAKER_WORKER` names it, or it ships beside Hex's program as
/// `hexspk/bin/hexspk-worker` (with its `hexspk/lib`).
pub fn speaker_worker() -> Option<PathBuf> {
    if let Some(program) = std::env::var_os("HEX_SPEAKER_WORKER").filter(|path| !path.is_empty()) {
        return Some(PathBuf::from(program));
    }
    let beside = std::env::current_exe()
        .ok()?
        .parent()?
        .join("hexspk")
        .join("bin")
        .join(if cfg!(windows) {
            "hexspk-worker.exe"
        } else {
            "hexspk-worker"
        });
    beside.is_file().then_some(beside)
}

/// Embedding threads of the after-call worker: it runs alone in the
/// speaker queue after the call, so it may use a few cores (the live worker
/// keeps one, beside recording and dictation).
const AFTER_CALL_EMBED_THREADS: u32 = 4;

/// The `load` request for `hexspk-worker`: its two models by path and
/// SHA-256 (the worker checks both and never downloads anything), for the
/// after-call pass only.
pub fn speaker_worker_load(diarizer: &Path, embedder: &Path) -> serde_json::Value {
    use crate::transcription::models::{SPEAKER_DIARIZER_ARTIFACT, SPEAKER_EMBEDDER_ARTIFACT};
    serde_json::json!({
        "op": "load",
        "id": "load",
        "diarizer": {"path": diarizer, "sha256": SPEAKER_DIARIZER_ARTIFACT.sha256},
        "embedder": {"path": embedder, "sha256": SPEAKER_EMBEDDER_ARTIFACT.sha256},
        "device": "auto",
        "after_call": true,
        "live": false,
        "embed_threads": AFTER_CALL_EMBED_THREADS,
    })
}

/// The `load` request for embedding a corrected line's speech only: the
/// embedder alone (worker 0.1.3+), no diarizer, so a line fix touches no
/// GPU. An older worker rejects it; the caller then loads both.
pub fn speaker_worker_load_embedder(embedder: &Path) -> serde_json::Value {
    use crate::transcription::models::SPEAKER_EMBEDDER_ARTIFACT;
    serde_json::json!({
        "op": "load",
        "id": "load",
        "embedder": {"path": embedder, "sha256": SPEAKER_EMBEDDER_ARTIFACT.sha256},
        "device": "auto",
        "after_call": false,
        "live": false,
        "embed_threads": 1,
    })
}

/// The `load` request for live labels during a call: the same two models,
/// for live tracks only (the after-call pass runs in a worker of its own).
pub fn speaker_worker_load_live(diarizer: &Path, embedder: &Path) -> serde_json::Value {
    let mut load = speaker_worker_load(diarizer, embedder);
    load["after_call"] = false.into();
    load["live"] = true.into();
    load["embed_threads"] = 1.into();
    load
}

/// The engine this Hex uses: the worker program `HEX_SPEAKER_ENGINE` names
/// (any worker, for testing another engine), else `hexspk-worker` with its
/// installed models, else, for a build that does not ship it, Hex's own
/// Sortformer worker (`hex speaker-worker`). A model `hexspk-worker` can't
/// load fails the run (Hex carries on without speakers); it never falls
/// back silently.
pub fn chosen() -> Result<Box<dyn SpeakerEngine>> {
    if let Some(program) =
        std::env::var_os("HEX_SPEAKER_ENGINE").filter(|program| !program.is_empty())
    {
        return Ok(Box::new(super::worker::WorkerEngine::new(
            PathBuf::from(program),
            Vec::new(),
            None,
        )));
    }
    if let Some(worker) = speaker_worker() {
        let Some((diarizer, embedder)) = crate::transcription::models::speaker_engine_models()
        else {
            super::sortformer::prepare();
            return Err(eyre!(
                "The speaker models are still downloading; try again when they're ready"
            ));
        };
        return Ok(Box::new(super::worker::WorkerEngine::new(
            worker,
            Vec::new(),
            Some(speaker_worker_load(&diarizer, &embedder)),
        )));
    }
    let model = super::sortformer::installed_model()?;
    let program = std::env::current_exe()
        .map_err(|error| eyre!("could not find Hex's own program: {error}"))?;
    Ok(Box::new(super::worker::WorkerEngine::new(
        program,
        vec!["speaker-worker".into()],
        Some(serde_json::json!({
            "op": "load",
            "diarizer": {
                "path": model.path,
                "sha256": model.sha256,
            },
        })),
    )))
}

/// One live span (protocol 3): keyed by its id within its generation. A
/// settled ("final") span never changes again; a provisional one may be
/// replaced (same id), removed, or have its voice merged.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSpan {
    pub sid: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker: u32,
    pub score: Option<f32>,
    pub overlap_ms: u64,
    pub settled: bool,
}

/// One live update for one track (protocol 3, section 6).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveUpdate {
    pub track: String,
    /// Audio up to here (on the track's own clock) has been diarized.
    pub frontier_ms: u64,
    /// Every span starting before this has been sent as final.
    pub settled_until_ms: u64,
    /// Spans to store under their ids (insert or replace).
    pub spans: Vec<LiveSpan>,
    /// Span ids to delete.
    pub remove: Vec<u64>,
    /// (from, into): voice `from` is the same voice as `into`.
    pub merges: Vec<(u32, u32)>,
}

/// A live track's evidence so far, by the protocol's complete host
/// algorithm: store each span under its id, delete removed ids, retire
/// merged voices, keep the latest of everything. Provisional evidence for
/// the call's duration only: the after-call analysis replaces it, and
/// nothing here is a person's fact ([`super::live`] feeds it).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveTrack {
    pub frontier_ms: u64,
    pub settled_until_ms: u64,
    spans: std::collections::BTreeMap<u64, LiveSpan>,
    merged: std::collections::BTreeMap<u32, u32>,
}

impl LiveTrack {
    /// Applies one update. A settled span is never replaced, removed or
    /// merged: an update that tries is the worker's error and is ignored
    /// for that span.
    pub fn apply(&mut self, update: LiveUpdate) {
        for span in update.spans {
            if self.spans.get(&span.sid).is_some_and(|old| old.settled) {
                continue;
            }
            self.spans.insert(span.sid, span);
        }
        for sid in update.remove {
            if self.spans.get(&sid).is_some_and(|old| !old.settled) {
                self.spans.remove(&sid);
            }
        }
        for (from, into) in update.merges {
            if from != into {
                self.merged.insert(from, into);
            }
        }
        self.frontier_ms = self.frontier_ms.max(update.frontier_ms);
        self.settled_until_ms = self.settled_until_ms.max(update.settled_until_ms);
    }

    /// The voice `id` reads as after every merge.
    pub fn voice(&self, mut id: u32) -> u32 {
        for _ in 0..=self.merged.len() {
            match self.merged.get(&id) {
                Some(&into) if into != id => id = into,
                _ => break,
            }
        }
        id
    }

    /// Spans in time order, with merged voices resolved.
    pub fn spans(&self) -> Vec<LiveSpan> {
        let mut spans: Vec<LiveSpan> = self
            .spans
            .values()
            .map(|span| LiveSpan {
                speaker: self.voice(span.speaker),
                ..span.clone()
            })
            .collect();
        spans.sort_by_key(|span| (span.start_ms, span.end_ms, span.sid));
        spans
    }

    /// The voice heard most between `start_ms` and `end_ms`, and whether
    /// that rests only on settled spans.
    pub fn speaker_between(&self, start_ms: u64, end_ms: u64) -> Option<(u32, bool)> {
        let mut heard: std::collections::BTreeMap<u32, (u64, bool)> = Default::default();
        for span in self.spans() {
            let shared = span
                .end_ms
                .min(end_ms)
                .saturating_sub(span.start_ms.max(start_ms));
            if shared > 0 {
                let entry = heard.entry(span.speaker).or_insert((0, true));
                entry.0 += shared;
                entry.1 &= span.settled;
            }
        }
        heard
            .into_iter()
            .max_by_key(|(speaker, (ms, _))| (*ms, std::cmp::Reverse(*speaker)))
            .map(|(speaker, (_, settled))| (speaker, settled))
    }
}
