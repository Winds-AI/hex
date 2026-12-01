//! Protocol 3's evidence for each transcript line of a track: the engine's
//! own answer (`attribute`) and what the naming rules need to let a line
//! fix vote (clean speech of its dominant voice, and, only once the line is
//! corrected, how much it sounds like that voice). Split from
//! [`super::worker`].

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use color_eyre::eyre::eyre;

use super::super::MeetingSource;
use super::engine::{Gate, LineEvidence, TrackAnalysis};
use super::store::{LineRef, SpeakerFile};
use super::worker::{Stop, Worker};

/// Clean speech is cut into pieces at least this long, and at most this
/// much of it per line is embedded (the naming rules, section 2).
const CLEAN_PIECE_MS: u64 = 250;
const CLEAN_MOST_MS: u64 = 20_000;
/// A line fix votes only with at least this much clean speech, so only
/// such a line is embedded when it is corrected.
const LAZY_CLEAN_MS: u64 = 1_000;

/// Protocol 3: the engine's answer for each transcript line of a track
/// (`attribute` against the retained analysis) and the naming rules'
/// evidence for it that costs no embedding: clean speech of its dominant
/// voice (the line minus every other voice's spans). How much that sounds
/// like the voice (`cosine`) is left out here and computed only for a line
/// the person actually corrects ([`lazy_cosines`]): most lines never are.
pub(super) fn line_evidence(
    worker: &mut Worker,
    job: &str,
    lines: &[(u64, u64)],
    analysis: &TrackAnalysis,
    gate: &Gate,
) -> Result<Vec<LineEvidence>, Stop> {
    let ranges = ranges_of(lines);
    let generation = analysis.extra.worker_generation.clone();
    let answers = worker.attribute(job, generation.as_deref(), &ranges, gate)?;
    Ok(evidence_of(lines, &answers, analysis))
}

/// The seconds of each line (milliseconds on the track's clock) as
/// `attribute` ranges.
pub(super) fn ranges_of(lines: &[(u64, u64)]) -> Vec<(f64, f64)> {
    let seconds = |ms: u64| ms as f64 / 1_000.0;
    lines
        .iter()
        .map(|(start, end)| (seconds(*start), seconds((*end).max(*start + 1))))
        .collect()
}

/// [`line_evidence`] from the engine's `answers` (one per line, in the
/// voices of `analysis`).
pub(super) fn evidence_of(
    lines: &[(u64, u64)],
    answers: &[super::worker::WireAttribution],
    analysis: &TrackAnalysis,
) -> Vec<LineEvidence> {
    let spans: Vec<(u64, u64, u32)> = analysis
        .spans
        .iter()
        .map(|span| (span.start_ms, span.end_ms, span.voice))
        .collect();
    let mut evidence: Vec<LineEvidence> = Vec::with_capacity(lines.len());
    for ((start, end), answer) in lines.iter().zip(answers) {
        let breakdown: Vec<(u32, f32)> = answer
            .breakdown
            .iter()
            .map(|share| (share.speaker, share.sec as f32))
            .collect();
        let dominant = super::naming::dominant(&breakdown);
        let clean_ms = match (dominant, super::naming::one_person(&breakdown)) {
            (Some(voice), true) => Some(clean_pieces(*start, *end, voice, &spans).1),
            _ => None,
        };
        evidence.push(LineEvidence {
            start_ms: *start,
            end_ms: *end,
            speaker: answer.speaker,
            reason: answer.reason.clone(),
            breakdown_ms: answer
                .breakdown
                .iter()
                .map(|share| (share.speaker, (share.sec * 1_000.0).round() as u64))
                .collect(),
            speech_ms: answer
                .speech_sec
                .map_or(0, |sec| (sec * 1_000.0).round() as u64),
            clean_ms,
            cosine: None,
        });
    }
    evidence
}

/// The clean speech of `voice` in the line `start..end` (milliseconds on
/// one clock with `spans`, given as (start, end, voice)): the line minus
/// every other voice's spans, in pieces of at least [`CLEAN_PIECE_MS`], at
/// most [`CLEAN_MOST_MS`] in all; and how much that is.
pub(super) fn clean_pieces(
    start: u64,
    end: u64,
    voice: u32,
    spans: &[(u64, u64, u32)],
) -> (Vec<(u64, u64)>, u64) {
    let mut others: Vec<(u64, u64)> = spans
        .iter()
        .filter(|(_, _, other)| *other != voice)
        .map(|(start, end, _)| (*start, *end))
        .collect();
    others.sort_unstable();
    let mut at = start;
    let mut mine = Vec::new();
    for (other_start, other_end) in others {
        if other_end <= at || other_start >= end {
            continue;
        }
        if other_start > at {
            mine.push((at, other_start.min(end)));
        }
        at = at.max(other_end);
    }
    if at < end {
        mine.push((at, end));
    }
    let mut kept = 0;
    let mut pieces = Vec::new();
    for (piece_start, piece_end) in mine {
        if piece_end - piece_start < CLEAN_PIECE_MS || kept >= CLEAN_MOST_MS {
            continue;
        }
        let piece_end = piece_end.min(piece_start + CLEAN_MOST_MS - kept);
        kept += piece_end - piece_start;
        pieces.push((piece_start, piece_end));
    }
    (pieces, kept)
}

/// `vector` at unit length, the norm taken in f64 so 1e30-scale or
/// subnormal values neither overflow nor vanish; `None` for a zero or
/// non-finite one (it was NaN, or 0 for a same-direction voice).
fn unit(vector: &[f32]) -> Option<Vec<f32>> {
    let norm = vector
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    (norm.is_finite() && norm > 0.0).then(|| {
        vector
            .iter()
            .map(|value| (f64::from(*value) / norm) as f32)
            .collect()
    })
}

/// How much clean speech sounds like a voice: its pieces' embeddings
/// pooled by length, against the voice's own embedding. `None` when no
/// piece was embedded or the dimensions disagree.
pub(super) fn pooled_cosine(
    pieces: &[(u64, u64)],
    vectors: &[Option<Vec<f32>>],
    voice: &[f32],
) -> Option<f32> {
    let mut sum: Option<Vec<f32>> = None;
    for ((start, end), vector) in pieces.iter().zip(vectors) {
        let Some(vector) = vector.as_deref().and_then(unit) else {
            continue;
        };
        let weight = (end - start) as f32;
        let total = sum.get_or_insert_with(|| vec![0.0; vector.len()]);
        if total.len() == vector.len() {
            for (total, value) in total.iter_mut().zip(vector) {
                *total += value * weight;
            }
        }
    }
    let sum = sum?;
    if sum.len() != voice.len() || sum.iter().all(|value| *value == 0.0) {
        return None;
    }
    let (a, b) = (unit(&sum)?, unit(voice)?);
    let cosine: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    Some(cosine.clamp(-1.0, 1.0))
}

/// The embedder that made some embeddings, and one per span (`None` for a
/// span too short to embed).
pub(super) type Embedded = (Option<String>, Vec<Option<Vec<f32>>>);

/// What embeds clean speech when a line fix needs it: one embedding per
/// span (seconds on `track`'s clock), and the embedder that made them.
pub(super) trait LineEmbedder {
    fn embed(&mut self, track: &Path, spans: &[(f64, f64)]) -> color_eyre::Result<Embedded>;
}

/// [`LineEmbedder`] by a speaker worker, started on first use (a line fix
/// that needs no embedding never starts one) and shut down when dropped.
pub(super) struct WorkerEmbedder {
    program: PathBuf,
    args: Vec<std::ffi::OsString>,
    load: Option<serde_json::Value>,
    /// Tried before `load`: the embedder alone (no GPU diarizer). A worker
    /// that rejects it is replaced by one loaded with `load`.
    embedder_only: Option<serde_json::Value>,
    worker: Option<Worker>,
}

impl WorkerEmbedder {
    pub fn new(
        program: PathBuf,
        args: Vec<std::ffi::OsString>,
        load: Option<serde_json::Value>,
    ) -> Self {
        Self {
            program,
            args,
            load,
            embedder_only: None,
            worker: None,
        }
    }

    /// Loads the embedder alone first (`embedder_only`), falling back to
    /// `load` when the worker rejects it.
    pub fn embedder_first(mut self, embedder_only: serde_json::Value) -> Self {
        self.embedder_only = Some(embedder_only);
        self
    }

    /// `hexspk-worker` with its installed models, when this Hex has both.
    #[cfg_attr(test, allow(dead_code))]
    pub fn installed() -> Option<Self> {
        let program = super::engine::speaker_worker()?;
        let (diarizer, embedder) = crate::transcription::models::speaker_engine_models()?;
        Some(
            Self::new(
                program,
                Vec::new(),
                Some(super::engine::speaker_worker_load(&diarizer, &embedder)),
            )
            .embedder_first(super::engine::speaker_worker_load_embedder(&embedder)),
        )
    }
}

impl LineEmbedder for WorkerEmbedder {
    fn embed(&mut self, track: &Path, spans: &[(f64, f64)]) -> color_eyre::Result<Embedded> {
        let cancelled = AtomicBool::new(false);
        let gate = Gate::new(&cancelled);
        let stopped = |stop: Stop| match stop {
            Stop::Cancelled => eyre!("stopped"),
            Stop::Failed(error) => error,
        };
        if self.worker.is_none() {
            let spawn = || -> color_eyre::Result<Worker> {
                let worker = Worker::spawn(&self.program, &self.args, &gate).map_err(stopped)?;
                if worker.protocol() != super::engine::PROTOCOL_3 {
                    worker.shutdown();
                    return Err(eyre!("the speaker worker can't embed speech"));
                }
                Ok(worker)
            };
            let mut worker = spawn()?;
            let mut loaded = false;
            if let Some(only) = &self.embedder_only {
                match worker.load(only, &gate) {
                    Ok(()) => loaded = true,
                    Err(Stop::Cancelled) => return Err(eyre!("stopped")),
                    Err(Stop::Failed(error)) => {
                        // An older worker: load both models instead.
                        tracing::debug!(%error, "embedder-only load rejected; loading both");
                        worker.shutdown();
                        worker = spawn()?;
                    }
                }
            }
            if !loaded && let Some(load) = &self.load {
                worker.load(load, &gate).map_err(stopped)?;
            }
            self.worker = Some(worker);
        }
        let worker = self.worker.as_mut().expect("started above");
        match worker.embed("line", track, spans, &gate) {
            Ok(vectors) => Ok((worker.embedding_model.clone(), vectors)),
            Err(stop) => {
                // A failed worker is never reused.
                self.worker = None;
                Err(stopped(stop))
            }
        }
    }
}

impl Drop for WorkerEmbedder {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.shutdown();
        }
    }
}

#[cfg(test)]
type EmbedderFactory = Box<dyn Fn() -> Option<Box<dyn LineEmbedder>>>;

#[cfg(test)]
thread_local! {
    static TEST_EMBEDDER: std::cell::RefCell<Option<EmbedderFactory>> =
        const { std::cell::RefCell::new(None) };
}

/// Makes [`installed_embedder`] this on the calling thread (tests).
#[cfg(test)]
pub(super) fn use_embedder_in_tests(factory: Option<EmbedderFactory>) {
    TEST_EMBEDDER.with(|slot| *slot.borrow_mut() = factory);
}

/// The embedder a line fix uses: `hexspk-worker` with its installed
/// models, when this Hex has them. Tests never start one: they set theirs
/// with `use_embedder_in_tests`.
pub(super) fn installed_embedder() -> Option<Box<dyn LineEmbedder>> {
    #[cfg(test)]
    return TEST_EMBEDDER.with(|slot| slot.borrow().as_ref().and_then(|factory| factory()));
    #[cfg(not(test))]
    WorkerEmbedder::installed().map(|embedder| Box::new(embedder) as Box<dyn LineEmbedder>)
}

/// One line [`lazy_cosines`] embeds: its clean pieces on its track's
/// clock, and its dominant voice's embedding.
struct Wanted<'a> {
    line: LineRef,
    pieces: Vec<(u64, u64)>,
    voice: &'a [f32],
}

/// The cosine a line fix needs, computed only when it is made: for each of
/// `lines` the current analysis has with one person speaking, at least a
/// second of clean speech, and no cosine yet, its clean speech (at most
/// [`CLEAN_MOST_MS`]) is embedded from the meeting's audio and scored
/// against its dominant voice's embedding, both of the same embedder.
/// Nothing when the audio is gone or no embedder is at hand: the fix then
/// simply casts no vote for a voice. Returns the generation they were
/// computed against, with each line's cosine.
pub(super) fn lazy_cosines(
    directory: &Path,
    file: &SpeakerFile,
    lines: &[LineRef],
    embedder: &mut dyn FnMut() -> Option<Box<dyn LineEmbedder>>,
) -> Option<(String, Vec<(LineRef, f32)>)> {
    let analysis = file.analysis.as_ref()?;
    let current = file.current.as_ref()?;
    let generation = file.generations.iter().find(|g| &g.id == current)?;
    let model = generation
        .embedding_model
        .as_deref()
        .or(analysis.embedding_model.as_deref())?;
    let mut wanted: Vec<Wanted<'_>> = Vec::new();
    for line in lines {
        let Some(found) = analysis.lines.iter().find(|found| found.line == *line) else {
            continue;
        };
        if found.cosine.is_some() || found.clean_ms.unwrap_or(0) < LAZY_CLEAN_MS {
            continue;
        }
        let Some(evidence) = super::naming::line_evidence(found) else {
            continue;
        };
        let (Some(speaker), true) = (evidence.dominant, evidence.one_person) else {
            continue;
        };
        let Some(voice) = analysis
            .speakers
            .iter()
            .find(|known| known.id == speaker && known.source == line.source)
            .and_then(|known| known.engine_voice)
        else {
            continue;
        };
        let Some(track) = generation
            .tracks
            .iter()
            .find(|track| track.source == line.source)
        else {
            continue;
        };
        let Some(embedding) = track
            .voices
            .iter()
            .find(|engine| engine.voice == voice)
            .and_then(|engine| engine.embedding.as_deref())
        else {
            continue;
        };
        let spans: Vec<(u64, u64, u32)> = track
            .spans
            .iter()
            .map(|span| (span.start_ms, span.end_ms, span.voice))
            .collect();
        let (pieces, kept) = clean_pieces(
            line.start_ms.saturating_sub(track.shift_ms),
            line.end_ms.saturating_sub(track.shift_ms),
            voice,
            &spans,
        );
        if kept >= LAZY_CLEAN_MS {
            wanted.push(Wanted {
                line: line.clone(),
                pieces,
                voice: embedding,
            });
        }
    }
    if wanted.is_empty() {
        return None;
    }
    let manifest = super::super::read_manifest(directory).ok()?;
    if manifest.audio_removed_at_ms.is_some() {
        return None;
    }
    let tracks = super::job::tracks_of(&manifest);
    let mut embedder = embedder()?;
    let seconds = |ms: u64| ms as f64 / 1_000.0;
    let mut cosines = Vec::new();
    for source in [MeetingSource::System, MeetingSource::Microphone] {
        let here: Vec<&Wanted<'_>> = wanted
            .iter()
            .filter(|wanted| wanted.line.source == source)
            .collect();
        if here.is_empty() {
            continue;
        }
        let Some(path) = tracks
            .iter()
            .find(|(track, _, _)| *track == source)
            .map(|(_, file, _)| directory.join(file))
            .filter(|path| path.is_file())
        else {
            continue;
        };
        let spans: Vec<(f64, f64)> = here
            .iter()
            .flat_map(|wanted| &wanted.pieces)
            .map(|(start, end)| (seconds(*start), seconds(*end)))
            .collect();
        let vectors = match embedder.embed(&path, &spans) {
            // Embeddings are compared only within one embedder.
            Ok((Some(made), vectors)) if made == model && vectors.len() == spans.len() => vectors,
            Ok(_) => {
                tracing::warn!("a corrected line's speech was embedded by another model");
                continue;
            }
            Err(error) => {
                tracing::warn!(%error, "could not embed a corrected line's clean speech");
                continue;
            }
        };
        let mut at = 0;
        for wanted in here {
            let mine = &vectors[at..at + wanted.pieces.len()];
            at += wanted.pieces.len();
            if let Some(cosine) = pooled_cosine(&wanted.pieces, mine, wanted.voice) {
                cosines.push((wanted.line.clone(), cosine));
            }
        }
    }
    Some((current.clone(), cosines))
}

/// Whether any of `lines` would get a cosine from [`lazy_cosines`]: in the
/// current analysis without one yet, with enough clean speech to vote.
pub(super) fn wants_cosine(file: &SpeakerFile, lines: &[LineRef]) -> bool {
    let Some(analysis) = file.analysis.as_ref() else {
        return false;
    };
    analysis.lines.iter().any(|found| {
        lines.contains(&found.line)
            && found.cosine.is_none()
            && found.clean_ms.unwrap_or(0) >= LAZY_CLEAN_MS
    })
}

/// Stores cosines [`lazy_cosines`] computed against generation `against`
/// on the lines still without one, while that generation is current.
pub(super) fn store_cosines(file: &mut SpeakerFile, against: &str, cosines: &[(LineRef, f32)]) {
    if file.current.as_deref() != Some(against) {
        return;
    }
    let Some(analysis) = file.analysis.as_mut() else {
        return;
    };
    for (line, cosine) in cosines {
        if let Some(found) = analysis
            .lines
            .iter_mut()
            .find(|found| found.line == *line && found.cosine.is_none())
        {
            found.cosine = Some(*cosine);
        }
    }
}
