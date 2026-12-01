//! `speakers.json`, the versioned file beside a meeting's transcript that
//! holds everything Labs › Speakers in meetings knows about it: the last
//! analysis a speaker engine made, whether it ran, and every correction the
//! user made. The transcript, manifest, and audio are never rewritten for
//! speakers, so the official Hex opens the meeting as it always did and
//! simply ignores this file.
//!
//! One writer: every write in this process goes through [`update`], which
//! holds one lock, rereads the file, and replaces it atomically (temporary
//! file, sync, rename, sync the folder). A crash at any point leaves the
//! previous file or the new one, never a mix. A file from a newer Hex, or
//! one that can't be read, is left exactly as it is: it is ignored, and
//! writes refuse rather than replace it.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use color_eyre::eyre::{Result, WrapErr, eyre};
use serde::{Deserialize, Serialize};

use super::super::{MeetingSource, TranscriptEntry, TranscriptEntryKey, set_owner_only};
use crate::durable::sync_directory;

/// The file's name inside the meeting folder.
pub(crate) const FILE: &str = "speakers.json";
/// The layout this Hex writes. A file with a higher version is ignored.
/// Version 2 added the timed evidence, review items, and the notes
/// binding; a version 1 file reads as a version 2 file without them.
/// Version 3 keeps what the person confirmed as its own evidence (each
/// correction carries the speech it vouched for) and the identity
/// questions outside the analysis, so neither depends on the latest run;
/// a version 2 file is upgraded as it is read (`upgrade`).
/// Version 4 keeps each run's raw proposal as an immutable generation
/// beside the host's binding of it (the analysis, in meeting ids), with a
/// pointer to the authoritative after-call one; links every correction and
/// question to the generation (and voice) it was made against; adds
/// question kinds, "keep what I confirmed" resolutions, and promotions of a
/// voice by two agreeing line fixes. Versions 1-3 are read as version 4
/// (their provenance marked legacy); a version 4 file is read-only to an
/// older Hex, which reports it as from a newer one.
pub(crate) const SCHEMA_VERSION: u32 = 4;
/// Generations kept: the current one and the latest earlier ones.
pub(crate) const GENERATIONS_KEPT: usize = 4;

static WRITER: Mutex<()> = Mutex::new(());

/// Everything stored about one meeting's speakers.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SpeakerFile {
    pub schema_version: u32,
    /// Counts every change, so readers can tell two versions apart.
    pub revision: u64,
    /// The id the next new speaker takes. Ids are never reused, even after
    /// an Undo, so a correction can't come to mean a different voice.
    pub next_speaker: u32,
    /// The revision the exported Markdown shows, so a change whose export
    /// rewrite was put off (notes were being written, or Hex quit) is
    /// caught up later.
    #[serde(default)]
    pub exported_revision: u64,
    /// The host's binding of the current generation: its voices in meeting
    /// ids, and its verdict on each transcript line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<Analysis>,
    /// Raw run proposals, as the engine gave them (its own voice numbers),
    /// never changed once stored; the latest [`GENERATIONS_KEPT`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generations: Vec<Generation>,
    /// The generation `analysis` binds: the authoritative after-call run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<Job>,
    /// The user's corrections, oldest first. They are applied over the
    /// analysis every time it is read, so they win over any model output,
    /// including an analysis that finishes later.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corrections: Vec<Correction>,
    /// The exported Markdown Hex is about to write, by SHA-256, so a crash
    /// between writing it and recording its checksum in the manifest is
    /// recognised as Hex's own copy at the next refresh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_pending: Option<String>,
    /// Why the exported Markdown could not follow the speakers; it is
    /// retried at the next change, when notes finish, and at launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_error: Option<String>,
    /// The speakers revision the meeting's notes were written from, so
    /// notes written before a correction are shown as out of date.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<NotesBinding>,
    /// Identity questions runs raised: "is this voice <a confirmed
    /// speaker>?". Kept whatever later runs find; one is settled only by an
    /// answer in the corrections, so Undo reopens it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<Question>,
    /// The id the next question takes; never reused.
    #[serde(default = "first_question")]
    pub next_question: u64,
    /// What the user said about remembered people here: a speaker is (and
    /// taught their profile) or is not that person. Guesses are never
    /// stored; they are worked out from the run's seed scores when read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub people: Vec<PersonLink>,
}

fn first_question() -> u64 {
    1
}

/// The user's verdict on a speaker being a remembered person.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PersonLink {
    pub speaker: u32,
    /// The person's id in `people.json`.
    pub person: String,
    pub verdict: Verdict,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Named them (with "remember") or accepted the suggestion.
    Confirmed,
    /// "Not them": never read as or offered them here again.
    Rejected,
}

/// One stretch of speech on one track, on the transcript's timeline.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct Stretch {
    pub source: MeetingSource,
    pub start_ms: u64,
    pub end_ms: u64,
}

impl Stretch {
    pub fn ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// The speech a correction vouched for as one speaker's: the voice the
/// person saw under that speaker when they named it, merged it, or said it
/// was them, without the lines they had given someone else.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Vouch {
    pub speaker: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stretches: Vec<Stretch>,
    /// That voice's embedding and the model that made it, when the engine
    /// gave one: a later run's voice with a clearly different embedding
    /// from the same model is asked about, never given this speaker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voiceprint: Option<Voiceprint>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Voiceprint {
    pub model: String,
    pub embedding: Vec<f32>,
}

/// "Is this voice <speaker>?": a run heard speech the person vouched for
/// as `speaker`'s in a voice it could not give them without guessing (the
/// run divided their speech, or heard it together with someone else's).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Question {
    pub id: u64,
    pub speaker: u32,
    /// The generation that raised it, and the voice of that generation it
    /// asks about (by the engine's own number), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<VoiceRef>,
    /// Raised before Hex recorded where questions come from (version 3 or
    /// older): its provenance is not known.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub legacy: bool,
    /// What it asks: whether a voice a run proposed is `speaker`, or whether
    /// confirmed speech of `speaker` that a run heard no voice in (or could
    /// not decide) is still theirs.
    #[serde(default, skip_serializing_if = "QuestionKind::is_voice")]
    pub kind: QuestionKind,
    /// The voice in question, as that run heard it. Later runs find it again
    /// by time; its audio is the sample the pane plays.
    pub stretches: Vec<Stretch>,
}

/// One voice of one generation, by the engine's own number on one track.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct VoiceRef {
    pub source: MeetingSource,
    pub voice: u32,
}

/// One run's raw proposal, as the engine gave it: never changed once
/// stored. The host's binding of it (meeting ids, line verdicts) is the
/// file's `analysis` while it is current.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Generation {
    /// Unique within the file.
    pub id: String,
    pub kind: GenerationKind,
    /// The engine and model, as reported.
    pub engine: String,
    /// What the result depends on, as the engine reported it (protocol 3:
    /// `model` and `settings`), for telling runs apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<serde_json::Value>,
    pub finished_at_ms: u64,
    /// SHA-256 of the transcript it was matched against.
    pub transcript_sha256: String,
    /// The model that made its embeddings (compared only within one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// SHA-256 of the worker program that made it (protocol 3.1: a result
    /// says which engine made it; Hex pins the executable too).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_sha256: Option<String>,
    pub tracks: Vec<GenerationTrack>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationKind {
    /// The after-call pass over the saved recording: authoritative.
    AfterCall,
}

/// One track of a generation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct GenerationTrack {
    pub source: MeetingSource,
    /// The worker's own generation id for this track's job (protocol 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_generation: Option<String>,
    /// How far the track's audio starts after the transcript's timeline.
    #[serde(default)]
    pub shift_ms: u64,
    /// SHA-256 of the decoded samples analysed, when the engine says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_sha256: Option<String>,
    pub spans: Vec<GenerationSpan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voices: Vec<GenerationVoice>,
}

/// One span as the engine gave it, on the track's own clock.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct GenerationSpan {
    /// Unique within the track's generation, never reused.
    pub sid: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    /// The engine's own voice number.
    pub voice: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// How much of it another voice talks over.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub overlap_ms: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// One voice as the engine gave it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct GenerationVoice {
    pub voice: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Seconds of speech the embedding rests on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_sec: Option<f32>,
    /// Read-only match proposals against remembered voices: never a name,
    /// never an enrolment, never a change to another meeting.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<SeedScore>,
}

/// A remembered voice a run scored against one of its voices.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SeedScore {
    /// Hex's own reference: `profile:<uuid>@<revision>` for a remembered
    /// person, `generation:<id>/<voice>` for an earlier generation's voice.
    pub key: String,
    pub cosine: f32,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionKind {
    /// "Is this voice <speaker>?" (a yes joins the voice to them).
    #[default]
    Voice,
    /// "The latest run heard no one here (or could not tell): is it still
    /// <speaker>?" (a yes keeps it; a no takes it from them).
    Unheard,
}

impl QuestionKind {
    fn is_voice(&self) -> bool {
        *self == Self::Voice
    }
}

/// Which notes were written from which speakers.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct NotesBinding {
    /// The notes' `generated_at_ms`, so other notes are never vouched for.
    pub notes_at_ms: u64,
    pub revision: u64,
}

impl Default for SpeakerFile {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            revision: 0,
            next_speaker: 1,
            exported_revision: 0,
            analysis: None,
            generations: Vec::new(),
            current: None,
            job: None,
            corrections: Vec::new(),
            export_pending: None,
            export_error: None,
            notes: None,
            questions: Vec::new(),
            next_question: 1,
            people: Vec::new(),
        }
    }
}

/// What a speaker engine found, bound to the transcript it was matched to.
///
/// Every id in it is a meeting speaker id: the run's own voice numbers are
/// reconciled with the meeting's speakers when it is published
/// (`assign::reconcile`), against the previous analysis as the engine heard
/// it, never against the corrected view. So the analysis is always the
/// uncorrected evidence, and corrections replay over it unchanged.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Analysis {
    /// The engine and model that made it, such as
    /// `diar_streaming_sortformer_4spk-v2.1`.
    pub engine: String,
    /// SHA-256 of the `transcript.ndjson` the lines were matched against.
    pub transcript_sha256: String,
    pub finished_at_ms: u64,
    pub speakers: Vec<ModelSpeaker>,
    pub lines: Vec<AnalyzedLine>,
    /// The timed evidence the lines were decided from, on the transcript's
    /// timeline, so a later run (or another engine) is reconciled by time
    /// rather than by this run's line verdicts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spans: Vec<StoredSpan>,
    /// The model that made the speakers' embeddings; embeddings from
    /// different models are never compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// A version 2 file's review items; upgraded into
    /// [`SpeakerFile::questions`] as it is read, never written.
    #[serde(default, skip_serializing)]
    pub review: Vec<Review>,
}

/// One voice the engine heard, with its meeting speaker id.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ModelSpeaker {
    pub id: u32,
    pub source: MeetingSource,
    /// The voice's number in the engine's own output, for diagnosis only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_voice: Option<u32>,
    /// How much it spoke, in milliseconds.
    #[serde(default)]
    pub speech_ms: u64,
    /// Its mean voice embedding, unit length, when the engine gives one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// One stretch of one voice, as the engine reported it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct StoredSpan {
    pub source: MeetingSource,
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker: u32,
    /// The engine's own confidence, 0 to 1, when it gives one. Not the
    /// share of a line: that is coverage, kept in [`Score`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

/// A confirmed speaker a run could not match without guessing.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Review {
    pub speaker: u32,
    /// The run's speakers that may be them, most likely first.
    pub candidates: Vec<u32>,
}

/// The engine's verdict on one transcript line.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct AnalyzedLine {
    #[serde(flatten)]
    pub line: LineRef,
    pub decision: Decision,
    /// How much of the line's voiced time each voice spoke, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scores: Vec<Score>,
    /// A line's own voice embedding, which older builds stored and used to
    /// name unclear lines by similarity. Read and dropped: a line is never
    /// named by how it sounds.
    #[serde(default, skip_serializing)]
    pub embedding: Option<Vec<f32>>,
    /// The engine's mean confidence in the deciding voice over the line,
    /// when it gives confidences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// The naming rules' evidence for the line (`naming`): how long any
    /// voice spoke in it, how much of it is its dominant voice alone (clean
    /// speech), and how much that clean speech sounds like that voice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voiced_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clean_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cosine: Option<f32>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Score {
    pub speaker: u32,
    pub share: f32,
}

/// Who said a line, as the engine decided it: one voice, nobody it could be
/// sure of, or several at once.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Decision {
    Speaker {
        speaker: u32,
    },
    Unclear,
    Overlap,
    /// No voice was heard near the line: it keeps its source label. Stored
    /// so a line the engine looked at is never mistaken for one the
    /// transcript added later.
    Silent,
}

/// One transcript line, by its exact span and a digest of its words. A line
/// whose words changed is a different line: labels are never moved onto it
/// by its timing alone.
#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct LineRef {
    pub source: MeetingSource,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

impl LineRef {
    pub fn of(entry: &TranscriptEntry) -> Self {
        Self {
            source: entry.source,
            start_ms: entry.start_ms,
            end_ms: entry.end_ms,
            text: text_digest(&entry.text),
        }
    }

    pub fn key(&self) -> TranscriptEntryKey {
        TranscriptEntryKey {
            source: self.source,
            start_ms: self.start_ms,
            end_ms: self.end_ms,
        }
    }
}

/// The first 16 hex digits of the SHA-256 of a line's words.
pub fn text_digest(text: &str) -> String {
    let mut digest = super::super::text_sha256(text.trim().as_bytes());
    digest.truncate(16);
    digest
}

/// The last time the engine ran, or why it couldn't.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Job {
    pub state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub at_ms: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Complete,
    /// It ran and failed.
    Failed,
    /// It could not run: no audio, or no model yet.
    Unavailable,
}

/// One correction, as stored.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Correction {
    pub at_ms: u64,
    #[serde(flatten)]
    pub op: Op,
    /// The speech this correction vouched for, per speaker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heard: Vec<Vouch>,
    /// The generation it was made against (what the person saw), when
    /// there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub against: Option<String>,
    /// Made before Hex recorded that (version 3 or older): the vouched
    /// speech was reconstructed or captured without its generation, so it is
    /// never used to remember a voice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub legacy: bool,
    /// Questions this correction raised (a yes that covered only part of a
    /// voice asks about the rest; a fix that contradicts a promotion asks
    /// about that voice). Undo of the correction takes them back with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raised: Vec<u64>,
}

/// A correction's effect. `Assign` with `created` made its speaker, which
/// is how "New speaker" and Split are stored.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Names a speaker; an empty name clears it.
    Name { speaker: u32, name: String },
    Assign {
        lines: Vec<LineRef>,
        speaker: u32,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        created: bool,
        /// Each line's words when it was given, so a line the transcript
        /// later splits or rewrites can still be shown to the person.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        words: Vec<String>,
        /// This line fix and earlier ones agree on a whole voice (the naming
        /// rules' two agreeing line fixes): that voice is vouched for as the
        /// speaker's too. Undoing the fix takes only that back.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        promote: Option<Promotion>,
        /// The voice each line voted for when it was given, by the naming
        /// rules (V1-V3), in the generation the correction was made against:
        /// what a promotion by other line fixes is weighed against.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        votes: Vec<Option<u32>>,
    },
    /// "Same person as": `from`'s lines become `into`'s. `answers` are the
    /// questions it settled (one asked whether `from` is `into`).
    Merge {
        from: u32,
        into: u32,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        answers: Vec<u64>,
    },
    /// Marks the speaker who is the user ("This is me"), or nobody.
    Me { speaker: Option<u32> },
    /// An answer to question `question`: yes, the voice is its speaker
    /// (then `candidate`, the voice's speaker when answered, joins them), or
    /// no, it isn't (its speech stops counting as theirs).
    Answer {
        question: u64,
        yes: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        candidate: Option<u32>,
    },
    /// "Keep what I confirmed, treat the rest as new voices": closes exactly
    /// these questions (the set the person saw) without changing any
    /// evidence. Undo reopens them all.
    Resolve { questions: Vec<u64> },
    /// A line the person gave `speaker` that the transcript no longer has
    /// word for word (split or rewritten): `lines`, the lines there now,
    /// are given to `speaker` instead, or none (the assignment is let go).
    Settle {
        line: LineRef,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        lines: Vec<LineRef>,
        speaker: u32,
        /// The new lines' words, as for `Assign`: they are given lines too.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        words: Vec<String>,
    },
}

/// A voice named by agreeing line fixes, and the fixes that agreed.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Promotion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    /// The voice, as a meeting speaker id of that generation's binding.
    pub voice: u32,
    /// The distinct lines that voted for it (this fix's among them).
    pub lines: Vec<LineRef>,
}

impl ModelSpeaker {
    pub fn new(id: u32, source: MeetingSource) -> Self {
        Self {
            id,
            source,
            engine_voice: None,
            speech_ms: 0,
            embedding: None,
        }
    }
}

/// A meeting's speakers file as found on disk. Read once per reader and
/// matched at once, so its size difference costs nothing worth a box.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Loaded {
    Missing,
    Ready(SpeakerFile),
    /// Written by a newer Hex: ignored, and never overwritten.
    Newer(u32),
    /// Damaged or not this format: ignored, and never overwritten.
    Unreadable(String),
}

impl Loaded {
    pub fn file(&self) -> Option<&SpeakerFile> {
        match self {
            Self::Ready(file) => Some(file),
            _ => None,
        }
    }
}

pub fn load(directory: &Path) -> Loaded {
    match fs::read(directory.join(FILE)) {
        Ok(data) => parse(&data),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Loaded::Missing,
        Err(error) => Loaded::Unreadable(error.to_string()),
    }
}

pub(super) fn parse(data: &[u8]) -> Loaded {
    #[derive(Deserialize)]
    struct Version {
        schema_version: u32,
    }
    match serde_json::from_slice::<Version>(data) {
        Ok(version) if version.schema_version > SCHEMA_VERSION => {
            Loaded::Newer(version.schema_version)
        }
        Ok(version) => match serde_json::from_slice::<SpeakerFile>(data) {
            Ok(mut file) => {
                if version.schema_version < 3 {
                    upgrade(&mut file);
                }
                if version.schema_version < 4 {
                    mark_legacy(&mut file);
                }
                match validate(&mut file) {
                    Ok(()) => Loaded::Ready(file),
                    Err(error) => Loaded::Unreadable(error),
                }
            }
            Err(error) => Loaded::Unreadable(error.to_string()),
        },
        Err(error) => Loaded::Unreadable(error.to_string()),
    }
}

/// Reads a version 1 or 2 file as version 3: each correction that named,
/// merged, or marked a speaker vouches for the speech that speaker had in
/// the analysis it was made over (the stored one: those versions kept no
/// other), and the analysis's review items become questions.
pub(super) fn upgrade(file: &mut SpeakerFile) {
    for index in 0..file.corrections.len() {
        if !file.corrections[index].heard.is_empty() {
            continue;
        }
        let speakers: Vec<u32> = match &file.corrections[index].op {
            Op::Name { speaker, name } if !name.is_empty() => vec![*speaker],
            Op::Me {
                speaker: Some(speaker),
            } => vec![*speaker],
            Op::Merge { from, into, .. } => vec![*from, *into],
            // Giving lines to a speaker the person saw vouches for that
            // speaker as shown, as a correction made now does.
            Op::Assign {
                speaker,
                created: false,
                ..
            } => vec![*speaker],
            _ => Vec::new(),
        };
        let mut before = file.clone();
        before.corrections.truncate(index);
        let heard = speakers
            .into_iter()
            .map(|speaker| super::identity::vouch(&before, None, speaker))
            .filter(|vouch| !vouch.stretches.is_empty())
            .collect();
        file.corrections[index].heard = heard;
    }
    let Some(analysis) = file.analysis.as_mut() else {
        return;
    };
    for review in std::mem::take(&mut analysis.review) {
        for candidate in review.candidates {
            let stretches = super::identity::coalesce(
                analysis
                    .spans
                    .iter()
                    .filter(|span| span.speaker == candidate)
                    .map(StoredSpan::stretch)
                    .collect(),
            );
            if stretches.is_empty() {
                continue;
            }
            file.questions.push(Question {
                id: file.next_question.max(1),
                speaker: review.speaker,
                kind: QuestionKind::Voice,
                generation: None,
                voice: None,
                legacy: true,
                stretches,
            });
            file.next_question = file.next_question.max(1) + 1;
        }
    }
}

/// Reads a version 1-3 file as version 4: every confirmed fact and the
/// whole Undo history are kept as they are; what Hex did not record then
/// (which generation each correction and question was made against) is
/// marked legacy rather than guessed. The analysis stays the binding of a
/// run whose raw proposal was not kept.
pub(super) fn mark_legacy(file: &mut SpeakerFile) {
    for correction in &mut file.corrections {
        correction.legacy = true;
    }
    for question in &mut file.questions {
        question.legacy = true;
    }
}

impl StoredSpan {
    pub fn stretch(&self) -> Stretch {
        Stretch {
            source: self.source,
            start_ms: self.start_ms,
            end_ms: self.end_ms.max(self.start_ms),
        }
    }
}

/// Checks what JSON alone can't: every speaker a line, span, or question
/// names exists, ids are unique, every answer names a question, and the
/// next ids are past every id in use (raised when an older Hex left them
/// lower, so no id is ever handed out twice). Merges are read the way the
/// projection replays them: a merge of two speakers that are already one
/// person changes nothing, so no accepted history can loop. A file that
/// fails is left alone like a damaged one; a write that would produce one
/// is refused ([`update`]).
pub(super) fn validate(file: &mut SpeakerFile) -> std::result::Result<(), String> {
    use std::collections::{BTreeSet, HashMap};
    let mut known = BTreeSet::new();
    let mut highest = 0;
    if let Some(analysis) = &file.analysis {
        let mut dimension = None;
        for speaker in &analysis.speakers {
            if speaker.id == 0 || !known.insert(speaker.id) {
                return Err(format!("speaker {} is listed twice or is 0", speaker.id));
            }
            if let Some(embedding) = &speaker.embedding
                && *dimension.get_or_insert(embedding.len()) != embedding.len()
            {
                return Err("its voice embeddings have different sizes".into());
            }
        }
        let unknown = |id: u32| (!known.contains(&id)).then(|| format!("speaker {id} is unknown"));
        for line in &analysis.lines {
            if let Decision::Speaker { speaker } = line.decision {
                unknown(speaker).map_or(Ok(()), Err)?;
            }
            for score in &line.scores {
                unknown(score.speaker).map_or(Ok(()), Err)?;
            }
        }
        for span in &analysis.spans {
            unknown(span.speaker).map_or(Ok(()), Err)?;
        }
        highest = highest.max(known.iter().copied().max().unwrap_or(0));
    }
    let mut questions = BTreeSet::new();
    let mut highest_question = 0;
    for question in &file.questions {
        if question.id == 0 || question.speaker == 0 || !questions.insert(question.id) {
            return Err(format!("question {} is listed twice or is 0", question.id));
        }
        highest_question = highest_question.max(question.id);
        highest = highest.max(question.speaker);
    }
    let mut merged: HashMap<u32, u32> = HashMap::new();
    let root = |merged: &HashMap<u32, u32>, mut id: u32| {
        while let Some(&into) = merged.get(&id) {
            id = into;
        }
        id
    };
    for correction in &file.corrections {
        let mut ids: Vec<u32> = match &correction.op {
            Op::Name { speaker, .. } => vec![*speaker],
            Op::Assign { speaker, .. } | Op::Settle { speaker, .. } => vec![*speaker],
            Op::Merge {
                from,
                into,
                answers,
            } => {
                if from == into || *from == 0 || *into == 0 {
                    return Err(format!("speaker {from} is merged into itself"));
                }
                if let Some(missing) = answers.iter().find(|id| !questions.contains(id)) {
                    return Err(format!("question {missing} is unknown"));
                }
                let (from_root, into_root) = (root(&merged, *from), root(&merged, *into));
                if from_root != into_root {
                    merged.insert(from_root, into_root);
                }
                vec![*from, *into]
            }
            Op::Me { speaker } => speaker.iter().copied().collect(),
            Op::Resolve { questions: closed } => {
                if let Some(missing) = closed.iter().find(|id| !questions.contains(id)) {
                    return Err(format!("question {missing} is unknown"));
                }
                Vec::new()
            }
            Op::Answer {
                question,
                candidate,
                ..
            } => {
                if !questions.contains(question) {
                    return Err(format!("question {question} is unknown"));
                }
                candidate.iter().copied().collect()
            }
        };
        ids.extend(correction.heard.iter().map(|vouch| vouch.speaker));
        if ids.contains(&0) {
            return Err("a correction names speaker 0".into());
        }
        highest = highest.max(ids.into_iter().max().unwrap_or(0));
    }
    let mut generations = BTreeSet::new();
    for generation in &file.generations {
        if generation.id.is_empty() || !generations.insert(generation.id.as_str()) {
            return Err(format!("generation {:?} is listed twice", generation.id));
        }
        let mut sids = BTreeSet::new();
        for track in &generation.tracks {
            for span in &track.spans {
                if !sids.insert((track.source == MeetingSource::System, span.sid)) {
                    return Err(format!("span {} is listed twice", span.sid));
                }
            }
        }
    }
    if let Some(current) = &file.current
        && !generations.contains(current.as_str())
    {
        return Err(format!("the current generation {current:?} is unknown"));
    }
    file.next_speaker = file.next_speaker.max(highest + 1).max(1);
    file.next_question = file.next_question.max(highest_question + 1).max(1);
    Ok(())
}

/// Changes a meeting's speakers file under the one writer lock: rereads it
/// (or starts a new one), lets `change` edit it, and writes it back with
/// the next revision. Nothing is written when `change` fails, when the
/// meeting is gone (deleted or expired meanwhile, so a late result can't
/// recreate its folder), or when the file is one this Hex must not replace.
pub(super) fn update<T>(
    directory: &Path,
    change: impl FnOnce(&mut SpeakerFile) -> Result<T>,
) -> Result<T> {
    let _writer = hold_writer();
    let mut file = writable(directory)?;
    let answer = change_in(&mut file, change)?;
    write(directory, &file)?;
    Ok(answer)
}

/// The change [`update`] makes, in memory: `change` edits a copy, the id
/// high-water marks never go down, the revision is counted, and the result
/// replaces `file` only when it reads back (see [`admit`]).
pub(super) fn change_in<T>(
    file: &mut SpeakerFile,
    change: impl FnOnce(&mut SpeakerFile) -> Result<T>,
) -> Result<T> {
    let mut next = file.clone();
    let answer = change(&mut next)?;
    next.next_speaker = next.next_speaker.max(file.next_speaker);
    next.next_question = next.next_question.max(file.next_question);
    next.schema_version = SCHEMA_VERSION;
    next.revision += 1;
    admit(&mut next)?;
    *file = next;
    Ok(answer)
}

/// Changes bookkeeping that is not a change of who said what (the export
/// journal, the notes binding, a dismissed review): written without a new
/// revision, so nothing derived from the speakers goes out of date.
pub(super) fn update_quietly<T>(
    directory: &Path,
    change: impl FnOnce(&mut SpeakerFile) -> Result<T>,
) -> Result<T> {
    let _writer = hold_writer();
    let mut file = writable(directory)?;
    let before = file.clone();
    let answer = change(&mut file)?;
    if file != before {
        file.schema_version = SCHEMA_VERSION;
        admit(&mut file)?;
        write(directory, &file)?;
    }
    Ok(answer)
}

/// Refuses a change whose result this Hex could not read back: the file
/// is serialized and parsed exactly as the next reader will, so an accepted
/// change never makes the file unreadable (and Undo unavailable).
pub(super) fn admit(file: &mut SpeakerFile) -> Result<()> {
    let bytes = serde_json::to_vec(file)?;
    match parse(&bytes) {
        Loaded::Ready(read) => {
            file.next_speaker = read.next_speaker;
            file.next_question = read.next_question;
            Ok(())
        }
        Loaded::Unreadable(error) => Err(eyre!(
            "That change would leave the speakers file unreadable, so it was not made: {error}"
        )),
        Loaded::Newer(_) | Loaded::Missing => Err(eyre!("That change was not made")),
    }
}

fn writable(directory: &Path) -> Result<SpeakerFile> {
    if !directory.join("manifest.json").is_file() {
        return Err(eyre!("the meeting no longer exists"));
    }
    match load(directory) {
        Loaded::Missing => Ok(SpeakerFile::default()),
        Loaded::Ready(file) => Ok(file),
        Loaded::Newer(version) => Err(eyre!(
            "This meeting's speakers were saved by a newer Hex (format {version}); update Hex to change them"
        )),
        Loaded::Unreadable(error) => Err(eyre!(
            "This meeting's speakers file can't be read, so it was left as it is: {error}"
        )),
    }
}

/// The lock every speakers write holds. Deleting a meeting holds it too
/// while the folder moves, so no write lands in between.
pub(crate) fn hold_writer() -> MutexGuard<'static, ()> {
    WRITER.lock().unwrap_or_else(|error| error.into_inner())
}

fn write(directory: &Path, file: &SpeakerFile) -> Result<()> {
    let temporary = directory.join(format!("{FILE}.tmp"));
    let mut writer = BufWriter::new(
        File::create(&temporary)
            .wrap_err_with(|| format!("could not write {}", temporary.display()))?,
    );
    set_owner_only(&temporary, false)?;
    serde_json::to_writer(&mut writer, file)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    crash_point(Boundary::BeforeRename)?;
    fs::rename(&temporary, directory.join(FILE))?;
    crash_point(Boundary::AfterRename)?;
    sync_directory(directory)?;
    Ok(())
}

/// Where a test can make a write stop as if Hex had crashed there.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Boundary {
    /// The temporary file is written and synced but not renamed.
    BeforeRename,
    /// The new file is in place; the folder is not synced yet.
    AfterRename,
}

#[cfg(test)]
thread_local! {
    pub(super) static CRASH_AT: std::cell::Cell<Option<Boundary>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn crash_point(at: Boundary) -> Result<()> {
    if CRASH_AT.with(|crash| crash.get()) == Some(at) {
        return Err(eyre!("crashed at {at:?}"));
    }
    Ok(())
}

#[cfg(not(test))]
fn crash_point(_: Boundary) -> Result<()> {
    Ok(())
}
