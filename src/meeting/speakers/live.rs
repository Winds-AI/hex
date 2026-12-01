//! Labs › Speakers in meetings, during the call: provisional labels for the
//! other side's lines while a meeting records.
//!
//! With the Lab on and `hexspk-worker` and its two models here, a meeting
//! that starts recording also opens the worker's live mode for the system
//! track and streams it the audio capture delivers. What it hears is
//! written beside the meeting as [`FILE`] (spans with "Speaker N" numbers,
//! how far it heard, whether it stopped); readers project it onto the live
//! transcript (`attribute_live`). The microphone stays You during the call.
//!
//! Nothing here may cost the recording, the live text, or dictation:
//! - Capture hands audio over without ever waiting ([`LiveFeed::offer`]);
//!   if this side can't keep up, live labels stop for the call.
//! - Audio waiting for the engine is bounded ([`MOST_WAITING`], 30 s);
//!   past it live labels stop for the call and say once that labels finish
//!   after the call. The after-call pass repairs everything from the saved
//!   audio either way.
//! - While dictation is busy no audio is handed to the engine (its live
//!   track only works on audio it is given; `jobs_pause` pauses jobs, not
//!   live tracks); it catches up after, within the same bound.
//! - A worker that dies mid-call is started again once (protocol 3, flow
//!   10a): `live_open` at the last settled point with the voices heard so
//!   far as seeds, and the audio since then sent again, so each voice
//!   keeps its number (naming rules R3). A second death ends live labels.
//!
//! Numbers are given by first appearance and never change while the call
//! runs (a merged voice's number is retired, never reused). Nothing from
//! the live path is a person's fact: after the call it is only the previous
//! proposal the after-call pass is reconciled with by shared time, so a
//! voice that is the same voice keeps its number.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::{AudioPacket, MeetingSource, TranscriptEntry};
use super::assign::{Line, Track, VoiceDecision};
use super::engine::{Gate, LiveTrack, LiveUpdate, VoiceSpan};
use super::projection::{State, Voices};
use super::store::{
    Analysis, AnalyzedLine, Decision, LineRef, Loaded, ModelSpeaker, SpeakerFile, StoredSpan,
};
use super::worker::{Event, Stop, WireVoice, Worker};

/// The live labels beside a recording meeting.
pub(crate) const FILE: &str = "speakers.live.json";
/// The live track's sample rate (16 kHz mono 16-bit, as Hex transcribes).
const RATE: u64 = 16_000;
/// Most audio that may wait for the engine: captured but not yet taken in
/// by it. Past this, live labels stop for the call.
pub(super) const MOST_WAITING: u64 = 30 * RATE;
/// Measurement only: seconds that may wait instead of 30, so a machine too
/// slow to keep up (a CPU-only test VM) can still show what the labels
/// would be, late. Never set by Hex itself.
const MOST_WAITING_ENV: &str = "HEX_LIVE_SPEAKERS_MOST_WAITING_S";
/// Largest piece of audio in one `live_audio` request.
const PIECE: usize = RATE as usize;
/// Audio kept for sending again after a worker restart (the worker itself
/// keeps 120 s behind its frontier).
const HISTORY: u64 = 150 * RATE;
/// Blocks of about a second queued between capture and the live thread.
const FEED_BLOCKS: usize = 32;
/// How often the live file is rewritten while something changed.
const WRITE_EVERY: Duration = Duration::from_millis(500);
/// How long the track may take to close after Stop.
const CLOSE_WAIT: Duration = Duration::from_secs(20);
/// How long a worker may take to start, load, and open the track.
const OPEN_WAIT: Duration = Duration::from_secs(90);
/// A voice of a restarted worker keeps an earlier voice's number when its
/// best seed is that voice at this cosine or more (the worker's own
/// returning-voice threshold) and this far ahead of the next seed (naming
/// rules R3).
const SEED_SAME: f32 = 0.58;
const SEED_MARGIN: f32 = 0.10;
/// Worker deaths a call survives.
const RESTARTS: u32 = 1;
/// What the pane says once live labels stop for the call.
pub const FINISH_AFTER: &str = "Speaker labels will finish after the call";

// ------------------------------------------------------------------ file

/// Where live labels stand.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveState {
    /// Starting the engine, or labelling.
    #[default]
    Running,
    /// Stopped for this call; the after-call pass gives the labels.
    Stopped,
    /// The call ended and the track was closed.
    Closed,
}

/// One stretch of one live voice on the system track's own clock, with its
/// live number (`None`: a voice of a restarted worker not yet known as an
/// earlier one or a new one).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct LiveSpanOut {
    pub start_ms: u64,
    pub end_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<u32>,
    /// Final: never changes again.
    #[serde(default)]
    pub settled: bool,
}

/// [`FILE`]: what the live engine heard so far.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct LiveFile {
    pub version: u32,
    pub state: LiveState,
    /// Why live labels stopped, said once in the pane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The engine, as it introduced itself, and its program's SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_sha256: Option<String>,
    /// Capture-clock arrival of each track's first audio: the transcript's
    /// timeline starts at the earlier one, as `job::tracks_of` reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_first_arrival_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microphone_first_arrival_us: Option<u64>,
    /// Audio heard up to here, and settled up to here (system clock).
    pub frontier_ms: u64,
    pub settled_until_ms: u64,
    /// The number the next new voice gets.
    pub next_number: u32,
    pub restarts: u32,
    pub spans: Vec<LiveSpanOut>,
    /// The embedding model of the live worker, which `voices`' scores
    /// against remembered people were made with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedder_sha256: Option<String>,
    /// Each live number's voice embedding, for readers to recognize
    /// remembered people by (`people::overlay`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voices: Vec<LiveVoice>,
}

/// A live number's latest voice embedding (what remembered people are
/// recognized by, `people::recognize`) and the worker's scores against them.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct LiveVoice {
    pub speaker: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub seeds: Vec<super::store::SeedScore>,
}

impl LiveFile {
    /// How far the system track starts after the transcript's timeline.
    pub fn shift_ms(&self) -> u64 {
        let Some(system) = self.system_first_arrival_us else {
            return 0;
        };
        let origin = self
            .microphone_first_arrival_us
            .map_or(system, |microphone| microphone.min(system));
        (system - origin) / 1_000
    }
}

pub(crate) fn read(directory: &Path) -> Option<LiveFile> {
    serde_json::from_slice(&fs::read(directory.join(FILE)).ok()?).ok()
}

fn write(directory: &Path, file: &LiveFile) {
    let result = (|| -> color_eyre::Result<()> {
        let temporary = directory.join(format!("{FILE}.tmp"));
        fs::write(&temporary, serde_json::to_vec(file)?)?;
        super::super::set_owner_only(&temporary, false)?;
        fs::rename(&temporary, directory.join(FILE))?;
        Ok(())
    })();
    if let Err(error) = result {
        tracing::debug!(%error, "could not write live speaker labels");
    }
}

// ------------------------------------------------------------ projection

/// The live labels of `directory`'s meeting on `entries` (the rolling
/// transcript while recording, or the final one until the after-call pass
/// publishes), read-only. `None` when there are none.
pub fn attribute_live(directory: &Path, entries: &mut [TranscriptEntry]) -> Option<Voices> {
    let live = read(directory)?;
    let mut voices = project_live(&live, entries);
    remember_live(&mut voices, &live, &super::people::everyone());
    Some(voices)
}

/// Puts the remembered people `people` on live labels `voices`.
pub(super) fn remember_live(
    voices: &mut Voices,
    live: &LiveFile,
    people: &[super::people::PersonProfile],
) {
    let evidence = live
        .voices
        .iter()
        .map(|voice| {
            (
                voice.speaker,
                super::people::VoiceEvidence {
                    embedding_sec: voice.embedding_sec,
                    embedding: voice.embedding.clone(),
                },
            )
        })
        .collect();
    super::people::overlay(
        voices,
        &evidence,
        people,
        live.embedder_sha256.as_deref(),
        &[],
    );
}

/// [`attribute_live`] from a live file already read.
pub(super) fn project_live(live: &LiveFile, entries: &mut [TranscriptEntry]) -> Voices {
    let analysis = live_analysis(live, entries);
    let file = SpeakerFile {
        next_speaker: live.next_number.max(1),
        analysis: Some(analysis),
        ..SpeakerFile::default()
    };
    let mut voices = super::projection::project(&Loaded::Ready(file), entries, false);
    voices.writable = false;
    voices.state = State::Live {
        stopped: (live.state == LiveState::Stopped)
            .then(|| live.message.clone().unwrap_or_else(|| FINISH_AFTER.into())),
    };
    voices
}

/// The live labels as an analysis of `entries`, in live numbers: each
/// system line the engine has heard through takes the voice that clearly
/// spoke it (the same rule as an engine without its own answer), a voice
/// not yet known reads unclear, and a line past what it heard keeps its
/// source label.
pub(super) fn live_analysis(live: &LiveFile, entries: &[TranscriptEntry]) -> Analysis {
    let shift_ms = live.shift_ms();
    let track = Track::new(
        MeetingSource::System,
        shift_ms,
        live.spans
            .iter()
            .map(|span| VoiceSpan {
                start_ms: span.start_ms,
                end_ms: span.end_ms,
                // 0: a voice not known yet; it decides nothing.
                voice: span.speaker.unwrap_or(0),
                score: None,
                embedding: None,
            })
            .collect(),
    );
    let heard_through = live.frontier_ms + shift_ms;
    let mut lines = Vec::new();
    for entry in entries.iter().filter(|e| e.source == MeetingSource::System) {
        let decision = if entry.end_ms > heard_through {
            Decision::Silent
        } else {
            match Line::of(entry, &track).decide() {
                Some(VoiceDecision::Voice(0)) | Some(VoiceDecision::Unclear) => Decision::Unclear,
                Some(VoiceDecision::Voice(speaker)) => Decision::Speaker { speaker },
                Some(VoiceDecision::Overlap) => Decision::Overlap,
                None => Decision::Silent,
            }
        };
        lines.push(AnalyzedLine {
            line: LineRef::of(entry),
            decision,
            scores: Vec::new(),
            embedding: None,
            confidence: None,
            voiced_ms: None,
            clean_ms: None,
            cosine: None,
        });
    }
    let spans = live
        .spans
        .iter()
        .filter_map(|span| {
            Some(StoredSpan {
                source: MeetingSource::System,
                start_ms: span.start_ms + shift_ms,
                end_ms: span.end_ms + shift_ms,
                speaker: span.speaker?,
                score: None,
            })
        })
        .collect();
    Analysis {
        engine: "live".into(),
        transcript_sha256: String::new(),
        finished_at_ms: 0,
        speakers: numbered(live.next_number),
        lines,
        spans,
        embedding_model: None,
        review: Vec::new(),
    }
}

/// Every live number given so far, as speakers. Readers number speakers
/// by their rank among the known ones (so labels run 1, 2, 3 where ids
/// skip); with every number known, rank and number are the same, so a
/// retired number (a voice the engine merged) never shifts the others.
pub(super) fn numbered(next_number: u32) -> Vec<ModelSpeaker> {
    (1..next_number.max(1))
        .map(|number| ModelSpeaker::new(number, MeetingSource::System))
        .collect()
}

/// The live result, for the after-call pass: its voices on the
/// transcript's timeline, how far it heard (transcript time), and the
/// number the next new voice takes.
pub(super) struct LiveProposal {
    pub spans: Vec<StoredSpan>,
    pub heard_until_ms: u64,
    pub next_number: u32,
}

/// [`LiveProposal`] of `directory`'s meeting; `None` without live labels or
/// when no line showed a live number.
pub(super) fn previous_proposal(
    directory: &Path,
    entries: &[TranscriptEntry],
) -> Option<LiveProposal> {
    let live = read(directory)?;
    let analysis = live_analysis(&live, entries);
    // Only numbers the person saw on a line are kept: one the engine gave
    // a voice that never decided a line reserves nothing after the call.
    let shown: Vec<u32> = analysis
        .lines
        .iter()
        .filter_map(|line| match line.decision {
            Decision::Speaker { speaker } => Some(speaker),
            _ => None,
        })
        .collect();
    let spans: Vec<StoredSpan> = analysis
        .spans
        .into_iter()
        .filter(|span| shown.contains(&span.speaker))
        .collect();
    (!spans.is_empty()).then(|| LiveProposal {
        spans,
        heard_until_ms: live.frontier_ms + live.shift_ms(),
        next_number: shown.iter().max().map_or(1, |most| most + 1),
    })
}

/// The previous proposal the after-call `run` is reconciled with: a run
/// voice that shares at least half of the longer of the two with a live
/// number, *within the part of the call live labels heard* (they may have
/// stopped early, and then the run's whole voice would always be the
/// longer), carries that number: the proposal gives the number exactly the
/// run voice's spans, so reconciliation by shared time keeps it. A live
/// number nothing matched keeps its live spans. Same rule, same greedy
/// order (most shared first) as a rerun after a previous analysis.
pub(super) fn previous_for(live: &LiveProposal, run: &Analysis) -> Analysis {
    // Where live labels had evidence at all (any voice), up to how far they
    // heard: a stretch they lost (a worker death) or never reached does
    // not count against a voice.
    let until = live.heard_until_ms;
    let mut heard: Vec<(u64, u64)> = live
        .spans
        .iter()
        .filter(|span| span.start_ms < until)
        .map(|span| (span.start_ms, span.end_ms.min(until)))
        .collect();
    let heard = coalesce(&mut heard);
    let clip = |spans: &mut Vec<(u64, u64)>| intersect(&coalesce(spans), &heard);
    let by = |spans: &[StoredSpan]| {
        let mut by: BTreeMap<u32, Vec<(u64, u64)>> = BTreeMap::new();
        for span in spans
            .iter()
            .filter(|span| span.source == MeetingSource::System)
        {
            by.entry(span.speaker)
                .or_default()
                .push((span.start_ms, span.end_ms));
        }
        by
    };
    let numbers = by(&live.spans);
    let voices = by(&run.spans);
    let mut pairs = Vec::new();
    for (voice, spans) in &voices {
        let voice_heard = clip(&mut spans.clone());
        for (number, live_spans) in &numbers {
            let live_spans = clip(&mut live_spans.clone());
            let held = shared_ms(&voice_heard, &live_spans);
            let longer = total_ms(&voice_heard).max(total_ms(&live_spans));
            if held > 0 && held * 2 >= longer {
                pairs.push((held, *voice, *number));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let (mut voice_taken, mut number_taken) = (Vec::new(), Vec::new());
    let mut spans = Vec::new();
    for (_, voice, number) in pairs {
        if voice_taken.contains(&voice) || number_taken.contains(&number) {
            continue;
        }
        voice_taken.push(voice);
        number_taken.push(number);
        spans.extend(
            run.spans
                .iter()
                .filter(|span| span.source == MeetingSource::System && span.speaker == voice)
                .map(|span| StoredSpan {
                    speaker: number,
                    ..span.clone()
                }),
        );
    }
    spans.extend(
        live.spans
            .iter()
            .filter(|span| !number_taken.contains(&span.speaker))
            .cloned(),
    );
    spans.sort_by_key(|span| (span.start_ms, span.end_ms, span.speaker));
    Analysis {
        engine: "live".into(),
        transcript_sha256: String::new(),
        finished_at_ms: 0,
        speakers: numbered(live.next_number),
        lines: Vec::new(),
        spans,
        embedding_model: None,
        review: Vec::new(),
    }
}

fn coalesce(spans: &mut [(u64, u64)]) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &(start, end) in spans.iter() {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// The parts of `a` inside `b` (both coalesced and sorted).
fn intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        let (start, end) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if start < end {
            out.push((start, end));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn total_ms(spans: &[(u64, u64)]) -> u64 {
    spans.iter().map(|(start, end)| end - start).sum()
}

/// Time two coalesced, sorted interval lists share.
fn shared_ms(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let (mut i, mut j, mut held) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (start, end) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        held += end.saturating_sub(start);
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    held
}

// --------------------------------------------------------------- session

/// What one worker generation said about one voice.
#[derive(Clone, Debug, Default)]
struct VoiceSeen {
    embedding: Option<Vec<f32>>,
    embedding_sec: Option<f32>,
    seeds: Vec<(String, f32)>,
}

/// One worker generation of the system track.
#[derive(Debug, Default)]
struct Generation {
    /// Where its clock starts, in samples of the track.
    t0: u64,
    track: LiveTrack,
    /// Samples it took in.
    accepted: u64,
    voices: BTreeMap<u32, VoiceSeen>,
}

/// Why live labels stopped.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Why {
    /// More than [`MOST_WAITING`] waited for the engine.
    Behind,
    /// Capture outran the live thread's queue.
    Dropped,
    /// The worker died more than [`RESTARTS`] times, or could not start.
    Engine(String),
}

/// The live labels of one call, independent of any process: audio in,
/// worker events in, what to send and what to show out. The thread
/// ([`run`]) wires it to a real worker; tests drive it directly.
#[derive(Debug, Default)]
pub(super) struct Session {
    /// Samples of the system track captured so far (gaps included).
    received: u64,
    /// Kept audio, from `history_start` up to `received`.
    history: VecDeque<i16>,
    history_start: u64,
    /// Next sample to hand to the current generation.
    sent: u64,
    /// Captured audio before this was already captured when the worker was
    /// started again: sending it again is catching up, not falling behind.
    restart_mark: u64,
    generations: Vec<Generation>,
    /// Final spans of earlier generations, cut where the next one starts.
    kept: Vec<LiveSpanOut>,
    /// A dead generation's provisional spans past where the next one
    /// starts: shown until the next one has heard that far, so a line
    /// keeps its label while the new worker catches up.
    bridge: Vec<LiveSpanOut>,
    /// Live numbers by (generation, voice), and the next one.
    numbers: BTreeMap<(usize, u32), u32>,
    next_number: u32,
    /// The latest embedding heard for each live number, the next
    /// generation's seeds.
    embeddings: BTreeMap<u32, Vec<f32>>,
    /// Each live number's latest scores against remembered people.
    people: BTreeMap<u32, LiveVoice>,
    /// The worker's embedding model.
    pub embedder_sha256: Option<String>,
    pub restarts: u32,
    pub stopped: Option<Why>,
    pub closed: bool,
    /// `live_close` was handed to the worker.
    pub close_asked: bool,
    /// Something a reader would see changed since the last write.
    pub dirty: bool,
    pub system_first_arrival_us: Option<u64>,
    pub microphone_first_arrival_us: Option<u64>,
    /// [`MOST_WAITING`], unless measuring.
    most_waiting: u64,
}

impl Session {
    pub fn new() -> Self {
        Self {
            next_number: 1,
            dirty: true,
            most_waiting: std::env::var(MOST_WAITING_ENV)
                .ok()
                .and_then(|seconds| seconds.parse::<u64>().ok())
                .map_or(MOST_WAITING, |seconds| seconds * RATE),
            ..Self::default()
        }
    }

    /// Captured system audio at 16 kHz.
    pub fn captured(&mut self, samples: &[i16]) {
        self.received += samples.len() as u64;
        self.history.extend(samples);
        // Audio not yet handed to the worker is never dropped (the bound
        // on waiting audio keeps it short), so a restart's resend, which
        // may start at the oldest audio kept, is still there when the new
        // worker is ready.
        while self.history.len() as u64 > HISTORY && self.history_start < self.sent {
            self.history.pop_front();
            self.history_start += 1;
        }
    }

    /// A worker generation opened with its clock at sample `t0`.
    pub fn opened(&mut self, t0: u64) {
        self.close_asked = false;
        self.generations.push(Generation {
            t0,
            ..Generation::default()
        });
        self.sent = t0;
    }

    /// Samples captured but not yet taken in by the engine, not counting
    /// audio captured before a restart that is being sent again.
    pub fn waiting(&self) -> u64 {
        let accepted = self
            .generations
            .last()
            .map_or(0, |generation| generation.t0 + generation.accepted);
        self.received
            .saturating_sub(accepted.max(self.restart_mark))
    }

    /// How long the track may take to close after Stop: what may still
    /// wait for the engine then, at least [`CLOSE_WAIT`].
    pub fn close_wait(&self) -> Duration {
        CLOSE_WAIT.max(Duration::from_secs(self.most_waiting / RATE))
    }

    /// Whether one worker generation heard the whole call: never started
    /// again, and live labels never stopped.
    pub fn heard_whole(&self) -> bool {
        self.restarts == 0 && self.stopped.is_none()
    }

    /// Stops live labels for the call when too much waits.
    pub fn check_bound(&mut self) {
        if self.stopped.is_none() && self.waiting() > self.most_waiting {
            self.stop(Why::Behind);
        }
    }

    pub fn stop(&mut self, why: Why) {
        if self.stopped.is_none() {
            tracing::warn!(?why, "live speaker labels stopped for this call");
            self.stopped = Some(why);
            self.dirty = true;
        }
    }

    /// The next piece to send (at most [`PIECE`] samples), if any.
    pub fn next_piece(&self) -> Option<Vec<i16>> {
        if self.sent >= self.received || self.sent < self.history_start {
            return None;
        }
        let from = (self.sent - self.history_start) as usize;
        let to = (from + PIECE).min(self.history.len());
        Some(self.history.range(from..to).copied().collect())
    }

    /// The piece [`Self::next_piece`] gave was handed over.
    pub fn piece_sent(&mut self, samples: usize) {
        self.sent += samples as u64;
    }

    /// Applies one live update of the current generation.
    pub fn update(&mut self, update: LiveUpdate, accepted: u64, voices: &[WireVoice]) {
        let index = self.generations.len().saturating_sub(1);
        let Some(generation) = self.generations.last_mut() else {
            return;
        };
        generation.accepted = generation.accepted.max(accepted);
        generation.track.apply(update);
        for voice in voices {
            let seen = generation.voices.entry(voice.speaker).or_default();
            if let Some(embedding) = voice.embedding.clone().filter(|e| !e.is_empty()) {
                seen.embedding = Some(embedding);
            }
            seen.embedding_sec = voice.embedding_sec.or(seen.embedding_sec);
            seen.seeds = voice
                .seeds
                .iter()
                .map(|seed| (seed.key.clone(), seed.cosine))
                .collect();
        }
        self.number_voices(index);
        self.dirty = true;
    }

    /// Gives each voice of generation `index` that now appears its number:
    /// a first generation numbers voices by first appearance; a later one
    /// keeps an earlier voice's number when its seeds say it is that voice
    /// (R3), takes a new number when they say it is not, and waits while it
    /// has no embedding yet.
    fn number_voices(&mut self, index: usize) {
        let generation = &self.generations[index];
        let mut appearing: Vec<u32> = Vec::new();
        for span in generation.track.spans() {
            if !appearing.contains(&span.speaker) {
                appearing.push(span.speaker);
            }
        }
        for voice in appearing {
            if self.numbers.contains_key(&(index, voice)) {
                continue;
            }
            let seen = self.generations[index].voices.get(&voice);
            let number = if index == 0 {
                Some(None)
            } else {
                match seen {
                    Some(seen) if seen.embedding.is_some() => Some(same_voice(&seen.seeds)),
                    _ => None,
                }
            };
            let Some(earlier) = number else {
                continue;
            };
            let taken = |n: u32| {
                self.numbers
                    .iter()
                    .any(|((g, _), m)| *g == index && *m == n)
            };
            let number = match earlier {
                Some(n) if !taken(n) => n,
                _ => {
                    let n = self.next_number;
                    self.next_number += 1;
                    n
                }
            };
            self.numbers.insert((index, voice), number);
        }
        // Each number's latest embedding, for seeds after a restart, and
        // its scores against remembered people.
        let generation = &self.generations[index];
        for (voice, seen) in &generation.voices {
            let resolved = generation.track.voice(*voice);
            let Some(number) = self.numbers.get(&(index, resolved)) else {
                continue;
            };
            if let Some(embedding) = &seen.embedding {
                self.embeddings.insert(*number, embedding.clone());
            }
            let seeds: Vec<super::store::SeedScore> = seen
                .seeds
                .iter()
                .filter(|(key, _)| key.starts_with(super::people::SEED_PREFIX))
                .map(|(key, cosine)| super::store::SeedScore {
                    key: key.clone(),
                    cosine: *cosine,
                })
                .collect();
            if seen.embedding.is_some() || !seeds.is_empty() {
                let embedding = seen
                    .embedding
                    .clone()
                    .or_else(|| self.embeddings.get(number).cloned());
                self.people.insert(
                    *number,
                    LiveVoice {
                        speaker: *number,
                        embedding_sec: seen.embedding_sec,
                        embedding,
                        seeds,
                    },
                );
            }
        }
    }

    /// The worker died: keep what it said as final, before where the next
    /// generation will start (its last settled point, or the oldest audio
    /// still kept), and return that start. Provisional evidence is dropped.
    pub fn died(&mut self) -> u64 {
        // Nothing is sent until the next generation opens at the start
        // returned here: keep everything from there on.
        let index = self.generations.len().saturating_sub(1);
        let Some(generation) = self.generations.last() else {
            return 0;
        };
        let settled = generation.t0 + ms_to_samples(generation.track.settled_until_ms);
        let t0 = settled.max(self.history_start).min(self.received);
        let t0_ms = samples_to_ms(t0);
        // Finals before the new start are kept. So is provisional evidence
        // in a stretch the new worker will never hear again (it starts at
        // the oldest audio still kept, past the settled point): without it
        // those lines would lose their labels for the rest of the call.
        let settled_ms = samples_to_ms(settled);
        for span in generation.track.spans() {
            let start_ms = if span.settled {
                span.start_ms
            } else {
                span.start_ms.max(settled_ms)
            };
            if start_ms < t0_ms && start_ms < span.end_ms {
                self.kept.push(LiveSpanOut {
                    start_ms,
                    end_ms: span.end_ms.min(t0_ms),
                    speaker: self.numbers.get(&(index, span.speaker)).copied(),
                    settled: true,
                });
            }
        }
        self.kept.retain(|span| span.start_ms < t0_ms);
        for span in &mut self.kept {
            span.end_ms = span.end_ms.min(t0_ms);
        }
        self.bridge = generation
            .track
            .spans()
            .iter()
            .filter(|span| span.end_ms > t0_ms)
            .map(|span| LiveSpanOut {
                start_ms: span.start_ms.max(t0_ms),
                end_ms: span.end_ms,
                speaker: self.numbers.get(&(index, span.speaker)).copied(),
                settled: false,
            })
            .collect();
        // What the dead worker said now lives in `kept`; until the next
        // generation opens, readers see that and nothing past `t0`.
        if let Some(dead) = self.generations.last_mut() {
            *dead = Generation {
                t0,
                ..Generation::default()
            };
        }
        self.restart_mark = self.received;
        self.sent = t0;
        self.restarts += 1;
        self.dirty = true;
        t0
    }

    /// Seeds for a restarted generation: each live number's latest voice
    /// embedding, keyed by its number.
    pub fn seeds(&self) -> Vec<Value> {
        self.embeddings
            .iter()
            .map(|(number, embedding)| json!({"key": seed_key(*number), "embedding": embedding}))
            .collect()
    }

    /// What readers see.
    pub fn file(&self, worker: Option<&str>, worker_sha256: Option<&str>) -> LiveFile {
        let mut spans = self.kept.clone();
        let (mut frontier_ms, mut settled_until_ms) = (0, 0);
        if let Some(generation) = self.generations.last() {
            let index = self.generations.len() - 1;
            let base = samples_to_ms(generation.t0);
            frontier_ms = generation.track.frontier_ms.max(base);
            settled_until_ms = generation.track.settled_until_ms.max(base);
            for span in generation.track.spans() {
                spans.push(LiveSpanOut {
                    start_ms: span.start_ms,
                    end_ms: span.end_ms,
                    speaker: self.numbers.get(&(index, span.speaker)).copied(),
                    settled: span.settled,
                });
            }
        }
        // A dead generation's evidence the new one has not reached yet.
        spans.extend(
            self.bridge
                .iter()
                .filter(|span| span.end_ms > frontier_ms)
                .map(|span| LiveSpanOut {
                    start_ms: span.start_ms.max(frontier_ms),
                    ..*span
                }),
        );
        frontier_ms = frontier_ms.max(
            self.bridge
                .iter()
                .map(|span| span.end_ms)
                .max()
                .unwrap_or(0),
        );
        spans.sort_by_key(|span| (span.start_ms, span.end_ms));
        LiveFile {
            version: 1,
            state: if self.stopped.is_some() {
                LiveState::Stopped
            } else if self.closed {
                LiveState::Closed
            } else {
                LiveState::Running
            },
            message: self.stopped.as_ref().map(|_| FINISH_AFTER.to_string()),
            worker: worker.map(str::to_string),
            worker_sha256: worker_sha256.map(str::to_string),
            system_first_arrival_us: self.system_first_arrival_us,
            microphone_first_arrival_us: self.microphone_first_arrival_us,
            frontier_ms,
            settled_until_ms,
            next_number: self.next_number,
            restarts: self.restarts,
            spans,
            embedder_sha256: self.embedder_sha256.clone(),
            voices: self.people.values().cloned().collect(),
        }
    }
}

fn seed_key(number: u32) -> String {
    format!("speaker-{number}")
}

/// The earlier live number a restarted worker's voice is, by its seeds
/// (R3): best seed at [`SEED_SAME`] or more and [`SEED_MARGIN`] ahead of
/// the next. `None`: a new voice.
pub(super) fn same_voice(seeds: &[(String, f32)]) -> Option<u32> {
    // Remembered people are scored too; they are not earlier voices.
    let mut sorted: Vec<&(String, f32)> = seeds
        .iter()
        .filter(|(key, _)| key.starts_with("speaker-"))
        .collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let best = sorted.first()?;
    let second = sorted.get(1).map_or(f32::NEG_INFINITY, |seed| seed.1);
    (best.1 >= SEED_SAME && best.1 - second >= SEED_MARGIN)
        .then(|| best.0.strip_prefix("speaker-")?.parse().ok())
        .flatten()
}

fn ms_to_samples(ms: u64) -> u64 {
    ms * RATE / 1_000
}

fn samples_to_ms(samples: u64) -> u64 {
    samples * 1_000 / RATE
}

// ------------------------------------------------------------------ feed

/// What capture hands the live thread.
enum Input {
    /// System audio as captured, at its place in the WAV.
    Audio {
        position: u64,
        sample_rate: u32,
        samples: Vec<f32>,
        arrival_us: u64,
    },
    /// The microphone's first audio arrived (for the timeline's origin).
    Microphone { arrival_us: u64 },
}

/// The capture writer's end: never waits.
pub(in crate::meeting) struct LiveFeed {
    sender: SyncSender<Input>,
    dropped: Arc<AtomicBool>,
    block: Option<(u64, u32, Vec<f32>, u64)>,
    microphone_seen: bool,
}

impl LiveFeed {
    /// Hands a captured packet over without waiting. A full queue drops it
    /// and ends live labels for the call; the recording is untouched.
    pub(in crate::meeting) fn offer(&mut self, packet: &AudioPacket) {
        match packet.source {
            MeetingSource::Microphone => {
                if !self.microphone_seen {
                    self.microphone_seen = true;
                    self.send(Input::Microphone {
                        arrival_us: packet.arrival_us,
                    });
                }
            }
            MeetingSource::System => {
                if self
                    .block
                    .as_ref()
                    .is_some_and(|(position, rate, samples, _)| {
                        *rate != packet.sample_rate
                            || position + samples.len() as u64 != packet.position
                    })
                {
                    self.flush();
                }
                let block = self.block.get_or_insert_with(|| {
                    (
                        packet.position,
                        packet.sample_rate,
                        Vec::with_capacity(packet.sample_rate as usize),
                        packet.arrival_us,
                    )
                });
                block.2.extend_from_slice(&packet.samples);
                if block.2.len() >= block.1 as usize {
                    self.flush();
                }
            }
        }
    }

    /// Sends a partial block; call once capture ends.
    pub(in crate::meeting) fn flush(&mut self) {
        if let Some((position, sample_rate, samples, arrival_us)) = self.block.take() {
            self.send(Input::Audio {
                position,
                sample_rate,
                samples,
                arrival_us,
            });
        }
    }

    fn send(&mut self, input: Input) {
        if self.sender.try_send(input).is_err() && !self.dropped.swap(true, Ordering::Relaxed) {
            tracing::warn!("live speaker labels fell behind capture; they finish after the call");
        }
    }
}

/// Turns captured system audio into the live track's 16 kHz samples on
/// the WAV's timeline: a gap the writer padded is silence here too.
#[derive(Default)]
struct Resample {
    resampler: Option<crate::dictation::StreamingResampler>,
    rate: u32,
    /// Source samples expected next.
    next_position: u64,
    /// 16 kHz samples produced (the track's clock).
    produced: u64,
}

impl Resample {
    fn push(&mut self, position: u64, rate: u32, samples: &[f32]) -> Result<Vec<i16>, String> {
        let mut out = Vec::new();
        if self.resampler.is_none() || rate != self.rate || position != self.next_position {
            if position < self.next_position && self.resampler.is_some() && rate == self.rate {
                return Err("live audio went back in time".into());
            }
            if let Some(resampler) = self.resampler.take() {
                out.extend(resampler.finish());
            }
            let at = u128::from(position) * u128::from(RATE) / u128::from(rate.max(1));
            let produced = self.produced + out.len() as u64;
            out.resize(
                out.len() + (at as u64).saturating_sub(produced) as usize,
                0.0,
            );
            self.resampler = Some(crate::dictation::StreamingResampler::new(rate)?);
            self.rate = rate;
        }
        self.next_position = position + samples.len() as u64;
        if let Some(resampler) = &mut self.resampler {
            out.extend(resampler.push(samples));
        }
        self.produced += out.len() as u64;
        Ok(out
            .into_iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)
            .collect())
    }
}

// ---------------------------------------------------------------- thread

/// How to start the worker.
#[derive(Clone)]
pub(super) struct Launch {
    pub program: PathBuf,
    pub args: Vec<std::ffi::OsString>,
    pub load: Option<Value>,
    /// Remembered people, scored against every live voice (seeds).
    pub people: Vec<Value>,
    /// Stands in for dictation being busy (tests).
    pub busy: Option<Arc<AtomicBool>>,
}

/// Live labels for one recording meeting.
pub(crate) struct LiveSpeakers {
    feed: Option<LiveFeed>,
    thread: Option<JoinHandle<()>>,
}

impl LiveSpeakers {
    /// Starts live labels for the meeting recording into `directory` when
    /// Labs › Speakers in meetings is on and `hexspk-worker` and its models
    /// are installed; otherwise nothing starts and `None` is returned.
    pub(crate) fn start(directory: PathBuf) -> Option<Self> {
        let lab = crate::labs::meeting_speakers();
        Self::start_when(
            directory,
            lab,
            lab.then(super::engine::speaker_worker).flatten(),
            lab.then(crate::transcription::models::speaker_engine_models)
                .flatten(),
        )
    }

    /// [`Self::start`] with its three conditions given: the Lab, the worker
    /// program, and the installed models.
    pub(super) fn start_when(
        directory: PathBuf,
        lab: bool,
        program: Option<PathBuf>,
        models: Option<(PathBuf, PathBuf)>,
    ) -> Option<Self> {
        if !lab {
            return None;
        }
        let program = program?;
        let Some((diarizer, embedder)) = models else {
            tracing::info!(
                "live speaker labels need the speaker models; they finish after the call"
            );
            return None;
        };
        // A worker an earlier call left for its after-call pass is let go:
        // this call's worker takes its place.
        super::handoff::discard_any();
        Some(Self::spawn(
            directory,
            Launch {
                program,
                args: Vec::new(),
                load: Some(super::engine::speaker_worker_load_live(
                    &diarizer, &embedder,
                )),
                people: super::people::seeds_here(),
                busy: None,
            },
        ))
    }

    pub(super) fn spawn(directory: PathBuf, launch: Launch) -> Self {
        let (sender, receiver) = mpsc::sync_channel(FEED_BLOCKS);
        let dropped = Arc::new(AtomicBool::new(false));
        let thread_dropped = dropped.clone();
        let thread = thread::Builder::new()
            .name("meeting-live-speakers".into())
            .spawn(move || {
                crate::transcription::background_priority::deprioritize_background_thread();
                run(&directory, &launch, &receiver, &thread_dropped);
            })
            .map_err(|error| tracing::warn!(%error, "could not start live speaker labels"))
            .ok();
        Self {
            feed: Some(LiveFeed {
                sender,
                dropped,
                block: None,
                microphone_seen: false,
            }),
            thread,
        }
    }

    /// The capture writer's feed (taken once).
    pub(in crate::meeting) fn feed(&mut self) -> Option<LiveFeed> {
        self.feed.take()
    }

    /// Waits for the live thread to close its track (bounded by
    /// [`CLOSE_WAIT`] after its feed was dropped).
    #[cfg(test)]
    pub(super) fn join(mut self) {
        self.feed.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The live thread: a worker, the session, the file.
fn run(directory: &Path, launch: &Launch, receiver: &Receiver<Input>, dropped: &AtomicBool) {
    let mut session = Session::new();
    let mut resample = Resample::default();
    let mut written = Instant::now() - WRITE_EVERY;
    let mut worker: Option<Worker> = None;
    // A worker being started, loaded and opened on its own thread, so
    // capture is drained meanwhile (the bound still counts that audio).
    let mut opening: Option<(u64, Receiver<Result<Worker, String>>)> = None;
    let (mut name, mut sha256) = (None::<String>, None::<String>);
    let busy = || match &launch.busy {
        Some(busy) => busy.load(Ordering::Relaxed),
        None => crate::transcription::engine::dictation_busy(),
    };
    let mut capturing = true;
    let mut close_by: Option<Instant> = None;
    loop {
        // Capture's audio, waiting at most a moment for the first.
        let mut first = true;
        while capturing {
            let input = if first {
                first = false;
                match receiver.recv_timeout(Duration::from_millis(20)) {
                    Ok(input) => Ok(input),
                    Err(RecvTimeoutError::Timeout) => Err(TryRecvError::Empty),
                    Err(RecvTimeoutError::Disconnected) => Err(TryRecvError::Disconnected),
                }
            } else {
                receiver.try_recv()
            };
            match input {
                Ok(Input::Audio {
                    position,
                    sample_rate,
                    samples,
                    arrival_us,
                }) => {
                    if session.system_first_arrival_us.is_none() {
                        session.system_first_arrival_us = Some(arrival_us);
                        session.dirty = true;
                    }
                    if session.stopped.is_none() {
                        match resample.push(position, sample_rate, &samples) {
                            Ok(samples) => session.captured(&samples),
                            Err(error) => session.stop(Why::Engine(error)),
                        }
                    }
                }
                Ok(Input::Microphone { arrival_us }) => {
                    session
                        .microphone_first_arrival_us
                        .get_or_insert(arrival_us);
                    session.dirty = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => capturing = false,
            }
        }
        if dropped.load(Ordering::Relaxed) {
            session.stop(Why::Dropped);
        }
        if !directory.join("manifest.json").is_file() {
            // Discarded or deleted while recording: nothing to write.
            return;
        }
        // The worker: started once, and once more after a death.
        if session.stopped.is_none() && worker.is_none() && opening.is_none() && !session.closed {
            let t0 = if session.generations.is_empty() {
                Some(0)
            } else if !capturing {
                // Died after the call ended: the after-call pass has it.
                session.closed = true;
                session.dirty = true;
                None
            } else if session.restarts < RESTARTS {
                Some(session.died())
            } else {
                session.stop(Why::Engine("the speaker worker stopped twice".into()));
                None
            };
            if let Some(t0) = t0 {
                // A restart is seeded with the call's own voices only, so
                // remembered people never take a live number's seed slot
                // (they are recognized from the stored embeddings anyway).
                let seeds = if t0 > 0 {
                    session.seeds()
                } else {
                    launch.people.clone()
                };
                let seeds = (!seeds.is_empty()).then_some(Value::Array(seeds));
                let (sender, result) = mpsc::channel();
                let launch = launch.clone();
                let spawned = thread::Builder::new()
                    .name("meeting-live-speakers-open".into())
                    .spawn(move || {
                        let _ = sender.send(open(&launch, t0, seeds));
                    });
                match spawned {
                    Ok(_) => opening = Some((t0, result)),
                    Err(error) => session.stop(Why::Engine(error.to_string())),
                }
            }
        }
        if let Some((t0, result)) = &opening {
            match result.try_recv() {
                Ok(Ok(started)) => {
                    name = started.name.clone().or(name.take());
                    sha256 = started.program_sha256.clone().or(sha256.take());
                    session.embedder_sha256 = started.embedding_model.clone();
                    session.opened(*t0);
                    worker = Some(started);
                    opening = None;
                }
                Ok(Err(error)) => {
                    session.stop(Why::Engine(error));
                    opening = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    session.stop(Why::Engine("the speaker worker could not start".into()));
                    opening = None;
                }
            }
        }
        if let Some(live) = &mut worker {
            match pump(live, &mut session, busy(), !capturing) {
                Ok(Pumped::Going) => {}
                Ok(Pumped::Closed(closed)) => {
                    session.closed = true;
                    session.dirty = true;
                    if let Some(live) = worker.take() {
                        // A call heard whole by one worker generation hands
                        // its closed track to the after-call pass.
                        match closed.filter(|_| session.heard_whole()) {
                            Some(closed) => {
                                super::handoff::park(directory, live, closed);
                            }
                            None => live.shutdown(),
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "the live speaker worker stopped");
                    worker = None;
                }
            }
            if !capturing && close_by.is_none() && session.close_asked {
                close_by = Some(Instant::now() + session.close_wait());
            }
        }
        session.check_bound();
        if session.stopped.is_some() {
            // Ends the worker's group; a starting one is dropped as it comes.
            worker.take();
            opening.take();
        }
        if session.dirty && (written.elapsed() >= WRITE_EVERY || !capturing) {
            write(directory, &session.file(name.as_deref(), sha256.as_deref()));
            session.dirty = false;
            written = Instant::now();
        }
        let closing_over = close_by.is_some_and(|by| Instant::now() >= by);
        if !capturing && ((worker.is_none() && opening.is_none()) || closing_over) {
            if worker.take().is_some() || session.stopped.is_none() {
                session.closed = true;
            }
            write(directory, &session.file(name.as_deref(), sha256.as_deref()));
            return;
        }
    }
}

/// Starts a worker, loads its models, and opens the system track at sample
/// `t0` with `seeds` (without them if they are refused).
fn open(launch: &Launch, t0: u64, seeds: Option<Value>) -> Result<Worker, String> {
    let never = AtomicBool::new(false);
    let gate = Gate::new(&never);
    let started = Instant::now();
    let mut worker = Worker::spawn(&launch.program, &launch.args, &gate).map_err(stop_text)?;
    if let Some(load) = &launch.load {
        worker.load(load, &gate).map_err(stop_text)?;
    }
    let t0_sec = t0 as f64 / RATE as f64;
    match worker.open_live("system", t0_sec, seeds.as_ref(), started + OPEN_WAIT) {
        Ok(()) => Ok(worker),
        Err(error) if seeds.is_some() => {
            tracing::warn!(%error, "the live speaker worker refused the earlier voices; labelling without them");
            worker
                .open_live("system", t0_sec, None, started + OPEN_WAIT)
                .map(|()| worker)
        }
        Err(error) => Err(error),
    }
}

fn stop_text(stop: Stop) -> String {
    match stop {
        Stop::Cancelled => "stopped".into(),
        Stop::Failed(error) => error.to_string(),
    }
}

enum Pumped {
    Going,
    /// The track ended; with what it heard when it closed cleanly.
    Closed(Option<super::handoff::Closed>),
}

/// Hands waiting audio to the worker without waiting (none while dictation
/// is busy), then applies what it said. `close`: all audio is sent; ask it
/// to close the track.
fn pump(
    worker: &mut Worker,
    session: &mut Session,
    busy: bool,
    close: bool,
) -> Result<Pumped, String> {
    if !busy {
        while let Some(piece) = session.next_piece() {
            if !worker.offer_live_audio("system", &piece) {
                break;
            }
            session.piece_sent(piece.len());
        }
    }
    if close && !session.close_asked && session.sent >= session.received {
        // Asked again on the next turn when the writer is full.
        session.close_asked = worker.offer_live_close("system");
    }
    let mut events = 0;
    while events < 64 {
        let wait = if events == 0 {
            Duration::from_millis(10)
        } else {
            Duration::ZERO
        };
        let Some(event) = worker.poll(wait).map_err(stop_text)? else {
            break;
        };
        events += 1;
        match event {
            Event::LiveUpdate {
                track,
                frontier,
                settled_until,
                spans,
                remove,
                merges,
                accepted_samples,
                voices,
                ..
            } if track == "system" => {
                let update = super::worker::live_update_of(
                    track,
                    frontier,
                    settled_until,
                    &spans,
                    remove,
                    merges,
                );
                session.update(update, accepted_samples, &voices);
            }
            Event::LiveClosed { ref track, .. } if track == "system" => {
                return Ok(Pumped::Closed(super::handoff::Closed::of(event)));
            }
            Event::LiveAborted { track } if track == "system" => return Ok(Pumped::Closed(None)),
            Event::Error {
                code,
                message,
                track_failed,
                ..
            } if track_failed || code == "track_failed" => {
                return Err(format!("the live track failed ({code}): {message}"));
            }
            Event::Error { code, message, .. } => {
                tracing::warn!(code, message, "live speaker worker answered with an error");
            }
            _ => {}
        }
    }
    Ok(Pumped::Going)
}
