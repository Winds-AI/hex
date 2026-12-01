//! Running an engine over a finished meeting and publishing what it found.
//! The run reads the audio and a snapshot of the transcript; publication
//! takes the speakers writer, rereads the transcript, keeps only lines that
//! are still there word for word, and merges into the file as it is now, so
//! a correction, a deleted line, or a deleted meeting from meanwhile always
//! wins over a result that arrives late.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use color_eyre::eyre::{Result, eyre};

use super::super::{
    MeetingManifest, MeetingSource, TranscriptEntry, final_transcript_exists, now_ms,
    read_manifest, root, text_sha256,
};
use super::assign::{Track, attribute_lines};
use super::engine::{Gate, Progress, SpeakerEngine};
use super::store::{
    self, Analysis, Generation, GenerationKind, GenerationSpan, GenerationTrack, GenerationVoice,
    Job, JobState, LineRef, SeedScore,
};

/// The speaker queue: one meeting is analyzed at a time, across every
/// meeting, so a model never runs twice at once however many older
/// meetings were asked for. One thread serves it while it has work.
struct Queue {
    waiting: VecDeque<(String, Box<dyn FnOnce() + Send>)>,
    running: Option<String>,
    cancelled: Option<Arc<AtomicBool>>,
    progress: Option<Progress>,
    serving: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    waiting: VecDeque::new(),
    running: None,
    cancelled: None,
    progress: None,
    serving: false,
});

fn queue() -> std::sync::MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|error| error.into_inner())
}

/// Whether a meeting's speakers are being told apart now, or wait to be.
pub fn speakers_in_progress(id: &str) -> bool {
    let queue = queue();
    queue.running.as_deref() == Some(id) || queue.waiting.iter().any(|(queued, _)| queued == id)
}

/// How far the run for `id` is, from 0 to 1, while it runs.
pub fn speakers_progress(id: &str) -> Option<f32> {
    let queue = queue();
    if queue.running.as_deref() != Some(id) {
        return None;
    }
    queue
        .progress
        .filter(|progress| progress.total_ms > 0)
        .map(|progress| (progress.done_ms as f32 / progress.total_ms as f32).clamp(0.0, 1.0))
}

/// Stops the run for `id`, or takes it out of the queue: deleting or
/// expiring a meeting, or Stop in the pane, doesn't wait for its speakers.
/// A run that already finished its model work finds the folder gone and
/// writes nothing. A queued run's `done` still runs, so what waits on it
/// (the notes) is not lost.
pub fn cancel(id: &str) {
    let removed = {
        let mut queue = queue();
        if queue.running.as_deref() == Some(id)
            && let Some(cancelled) = &queue.cancelled
        {
            cancelled.store(true, Ordering::Relaxed);
        }
        let (removed, kept) = std::mem::take(&mut queue.waiting)
            .into_iter()
            .partition::<VecDeque<_>, _>(|(queued, _)| queued == id);
        queue.waiting = kept;
        removed
    };
    if let Ok(root) = root() {
        super::handoff::discard(&root.join(id));
    }
    for (_, done) in removed {
        done();
    }
}

/// Queues telling a finished meeting's speakers apart, then calls `done`.
/// False when it is already queued or running (`done` is not kept then)
/// or the thread could not start (`done` is not called).
pub fn spawn(id: String, done: impl FnOnce() + Send + 'static) -> bool {
    let start = {
        let mut queue = queue();
        if queue.running.as_deref() == Some(id.as_str())
            || queue.waiting.iter().any(|(queued, _)| *queued == id)
        {
            return false;
        }
        queue.waiting.push_back((id, Box::new(done)));
        !std::mem::replace(&mut queue.serving, true)
    };
    if !start {
        return true;
    }
    let started = thread::Builder::new()
        .name("meeting-speakers".into())
        .spawn(serve)
        .map_err(|error| tracing::error!(%error, "could not start meeting speakers"))
        .is_ok();
    if !started {
        let mut queue = queue();
        queue.serving = false;
        queue.waiting.clear();
    }
    started
}

/// Serves the queue until it is empty.
fn serve() {
    crate::transcription::background_priority::deprioritize_background_thread();
    loop {
        let (id, done, cancelled) = {
            let mut queue = queue();
            let Some((id, done)) = queue.waiting.pop_front() else {
                queue.serving = false;
                return;
            };
            queue.running = Some(id.clone());
            queue.progress = None;
            let cancelled = Arc::new(AtomicBool::new(false));
            queue.cancelled = Some(cancelled.clone());
            (id, done, cancelled)
        };
        match root() {
            Ok(root) => {
                let directory = root.join(&id);
                match super::engine::chosen() {
                    Ok(mut engine) => {
                        run(&directory, engine.as_mut(), &cancelled);
                    }
                    Err(error) => record(&directory, JobState::Unavailable, &error),
                }
                super::export::refresh(&directory);
            }
            Err(error) => tracing::warn!(%error, "no meetings folder for speakers"),
        }
        {
            let mut queue = queue();
            queue.running = None;
            queue.progress = None;
        }
        done();
    }
}

fn report(progress: Progress) {
    queue().progress = Some(progress);
}

/// Analyzes `directory` with `engine` and publishes the result, recording
/// why when it can't. A cancelled run records nothing.
pub(super) fn run(directory: &Path, engine: &mut dyn SpeakerEngine, cancelled: &AtomicBool) {
    let started = Instant::now();
    match analyze(directory, engine, cancelled) {
        Ok(Some(run)) => {
            let (speakers, lines) = (run.analysis.speakers.len(), run.analysis.lines.len());
            match publish(directory, run) {
                Ok(()) => tracing::info!(
                    meeting = %directory.display(),
                    speakers,
                    lines,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "told the meeting's speakers apart"
                ),
                Err(error) => {
                    tracing::warn!(%error, "could not save the meeting's speakers");
                }
            }
        }
        // Cancelled: by Delete or expiry (the folder is gone and nothing
        // is written), by Stop, or because audio retention took the audio,
        // which is worth saying.
        Ok(None) => {
            let audio_gone = read_manifest(directory).is_ok_and(|manifest| {
                manifest.audio_removed_at_ms.is_some()
                    || tracks_of(&manifest)
                        .iter()
                        .any(|(_, file, _)| !directory.join(file).is_file())
            });
            if audio_gone {
                record(
                    directory,
                    JobState::Unavailable,
                    &eyre!("The meeting's audio is no longer kept"),
                );
            }
        }
        Err(Refusal::Unavailable(error)) => record(directory, JobState::Unavailable, &error),
        Err(Refusal::Failed(error)) => record(directory, JobState::Failed, &error),
    }
}

enum Refusal {
    Unavailable(color_eyre::Report),
    Failed(color_eyre::Report),
}

/// `None` when the run was cancelled.
fn analyze(
    directory: &Path,
    engine: &mut dyn SpeakerEngine,
    cancelled: &AtomicBool,
) -> std::result::Result<Option<Run>, Refusal> {
    let manifest = read_manifest(directory).map_err(Refusal::Failed)?;
    if !final_transcript_exists(directory) {
        return Err(Refusal::Unavailable(eyre!(
            "The meeting has no final transcript"
        )));
    }
    if manifest.audio_removed_at_ms.is_some() {
        return Err(Refusal::Unavailable(eyre!(
            "The meeting's audio is no longer kept"
        )));
    }
    let (entries, _) = transcript(directory).map_err(Refusal::Failed)?;
    let gate = Gate::new(cancelled);
    let mut tracks = Vec::new();
    let mut embedding_model = None;
    let present: Vec<_> = tracks_of(&manifest)
        .into_iter()
        .filter(|(_, file, _)| directory.join(file).is_file())
        .collect();
    if present.is_empty() {
        return Err(Refusal::Unavailable(eyre!(
            "The meeting has no audio to listen to"
        )));
    }
    // A track without a transcript line has nothing to attribute: it is
    // never diarized (a silent microphone track over a long call cost
    // seconds for no span anyone reads).
    let wanted: Vec<_> = present
        .into_iter()
        .map(|(source, file, shift_ms)| {
            let lines = lines_on(&entries, source, shift_ms);
            (source, file, shift_ms, lines)
        })
        .filter(|(_, _, _, lines)| !lines.is_empty())
        .collect();
    let count = wanted.len().max(1) as u64;
    // The live worker that heard the call, when it closed cleanly: it
    // stands in for analyzing the call track again (`handoff`), and is let
    // go (shut down) when this run ends either way.
    // (Never when `HEX_SPEAKER_ENGINE` names another engine to test.)
    let mut parked = super::handoff::take(directory).filter(|_| {
        std::env::var_os("HEX_SPEAKER_ENGINE").is_none_or(|program| program.is_empty())
    });
    let mut reused_by = None;
    let mut engine_ran = false;
    for (index, (source, file, shift_ms, lines)) in wanted.into_iter().enumerate() {
        let path = directory.join(file);
        if !directory.join("manifest.json").is_file() {
            // Deleted or expired meanwhile: nothing to write.
            return Ok(None);
        }
        if !path.is_file() {
            return Err(Refusal::Unavailable(eyre!(
                "The meeting's audio is no longer kept"
            )));
        }
        // Both tracks in one bar: each counts for its share.
        let mut progress = |progress: Progress| {
            let total = progress.total_ms.max(1);
            report(Progress {
                done_ms: index as u64 * total + progress.done_ms.min(total),
                total_ms: count * total,
            });
        };
        if source == MeetingSource::System
            && let Some(live) = parked.take()
            && let Some(reused) = super::handoff::reuse(live, &path, &lines, &gate)
        {
            progress(Progress {
                done_ms: 1,
                total_ms: 1,
            });
            embedding_model = embedding_model.or(reused.analysis.embedding_model);
            reused_by = reused.engine;
            tracks.push(Track {
                source,
                shift_ms,
                spans: reused.analysis.spans,
                voices: reused.analysis.voices,
                extra: reused.analysis.extra,
            });
            continue;
        }
        engine_ran = true;
        match engine.analyze(&path, &lines, &gate, &mut progress) {
            Ok(analysis) => {
                embedding_model = embedding_model.or(analysis.embedding_model);
                tracks.push(Track {
                    source,
                    shift_ms,
                    spans: analysis.spans,
                    voices: analysis.voices,
                    extra: analysis.extra,
                });
            }
            Err(_) if gate.stopped() => return Ok(None),
            // Audio removed meanwhile (a separate audio retention): the
            // meeting can't be told apart now, which is not a failure.
            Err(_) if !path.is_file() => {
                return Err(Refusal::Unavailable(eyre!(
                    "The meeting's audio is no longer kept"
                )));
            }
            Err(error) => return Err(Refusal::Failed(error)),
        }
    }
    let id = match reused_by {
        Some(name) if !engine_ran => name,
        _ => engine.id(),
    };
    Ok(Some(analysis_of(id, &entries, &tracks, embedding_model)))
}

/// The transcript's lines on track `source`, on the track's own clock
/// (`shift_ms` after the transcript's timeline).
pub(super) fn lines_on(
    entries: &[TranscriptEntry],
    source: MeetingSource,
    shift_ms: u64,
) -> Vec<(u64, u64)> {
    entries
        .iter()
        .filter(|entry| entry.source == source)
        .map(|entry| {
            (
                entry.start_ms.saturating_sub(shift_ms),
                entry.end_ms.saturating_sub(shift_ms),
            )
        })
        .collect()
}

/// A run before it is reconciled: the engine's raw proposal (a
/// generation, kept as given) and its verdicts on the transcript's lines
/// with its voices numbered from 1.
pub(super) struct Run {
    pub analysis: Analysis,
    pub generation: Generation,
}

/// A run's result before it is reconciled.
pub(super) fn analysis_of(
    engine: String,
    entries: &[TranscriptEntry],
    tracks: &[Track],
    embedding_model: Option<String>,
) -> Run {
    let heard = attribute_lines(entries, tracks);
    let finished_at_ms = now_ms();
    let generation = Generation {
        id: String::new(),
        kind: GenerationKind::AfterCall,
        engine: engine.clone(),
        model: tracks.iter().find_map(|track| track.extra.model.clone()),
        settings: tracks.iter().find_map(|track| track.extra.settings.clone()),
        finished_at_ms,
        transcript_sha256: String::new(),
        embedding_model: embedding_model.clone(),
        worker_sha256: tracks
            .iter()
            .find_map(|track| track.extra.worker_sha256.clone()),
        tracks: tracks
            .iter()
            .map(|track| GenerationTrack {
                source: track.source,
                worker_generation: track.extra.worker_generation.clone(),
                shift_ms: track.shift_ms,
                audio_sha256: track.extra.audio_sha256.clone(),
                spans: track
                    .spans
                    .iter()
                    .enumerate()
                    .map(|(index, span)| GenerationSpan {
                        sid: track
                            .extra
                            .sids
                            .get(index)
                            .copied()
                            .unwrap_or(index as u64 + 1),
                        start_ms: span.start_ms,
                        end_ms: span.end_ms,
                        voice: span.voice,
                        score: span.score,
                        overlap_ms: track.extra.overlap_ms.get(index).copied().unwrap_or(0),
                    })
                    .collect(),
                voices: track
                    .voices
                    .iter()
                    .map(|voice| {
                        let extra = track.extra.voices.iter().find(|v| v.voice == voice.voice);
                        GenerationVoice {
                            voice: voice.voice,
                            embedding: voice.embedding.clone(),
                            embedding_sec: extra.and_then(|extra| extra.embedding_sec),
                            seeds: extra
                                .map(|extra| {
                                    extra
                                        .seeds
                                        .iter()
                                        .map(|(key, cosine)| SeedScore {
                                            key: key.clone(),
                                            cosine: *cosine,
                                        })
                                        .collect()
                                })
                                .unwrap_or_default(),
                        }
                    })
                    .collect(),
            })
            .collect(),
    };
    Run {
        analysis: Analysis {
            engine,
            transcript_sha256: String::new(),
            finished_at_ms,
            speakers: heard.speakers,
            lines: heard.lines,
            spans: heard.spans,
            embedding_model,
        },
        generation,
    }
}

/// The tracks to listen to and how far each starts after the transcript's
/// timeline, which is measured from the earlier of the two.
pub(super) fn tracks_of(manifest: &MeetingManifest) -> Vec<(MeetingSource, String, u64)> {
    let origin = [
        manifest.system.first_arrival_us,
        manifest.microphone.first_arrival_us,
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or_default();
    let shift = |first: Option<u64>| first.unwrap_or(origin).saturating_sub(origin) / 1_000;
    let mut tracks = vec![(
        MeetingSource::System,
        manifest.system.file.clone(),
        shift(manifest.system.first_arrival_us),
    )];
    if !manifest.imported && manifest.microphone.samples > 0 {
        tracks.push((
            MeetingSource::Microphone,
            manifest.microphone.file.clone(),
            shift(manifest.microphone.first_arrival_us),
        ));
    }
    tracks
}

/// The published final transcript and its SHA-256.
fn transcript(directory: &Path) -> Result<(Vec<TranscriptEntry>, String)> {
    let path = directory.join("transcript.ndjson");
    let bytes = fs::read(&path)?;
    let entries = super::super::read_ndjson(&path)?;
    Ok((entries, text_sha256(&bytes)))
}

/// Stores `run` under the writer, matched to the transcript as it is now:
/// a line deleted or rewritten meanwhile is dropped, never restored.
fn publish(directory: &Path, run: Run) -> Result<()> {
    store::update(directory, |file| {
        let (entries, sha256) = transcript(directory)?;
        let previous = super::live::previous_proposal(directory, &entries);
        merge_result_after(file, run, &entries, sha256, previous);
        Ok(())
    })
}

/// Merges a run's `analysis` into `file` as the transcript is now
/// (`entries`): a line deleted or rewritten meanwhile is dropped, never
/// restored; the voices are reconciled with what the person confirmed, and
/// the questions it raises are added to the ones still open.
pub(super) fn merge_result(
    file: &mut store::SpeakerFile,
    run: Run,
    entries: &[TranscriptEntry],
    sha256: String,
) {
    merge_result_after(file, run, entries, sha256, None);
}

/// [`merge_result`] for a meeting whose call had live labels: `live` (its
/// voices on the timeline, and the next free number) stands in as the
/// previous proposal when the meeting was never analysed, so a voice that
/// is the same voice keeps its live number by shared time, exactly as a
/// rerun keeps the previous run's. Live labels are never a person's fact:
/// they only ever take the place of an earlier run.
pub(super) fn merge_result_after(
    file: &mut store::SpeakerFile,
    run: Run,
    entries: &[TranscriptEntry],
    sha256: String,
    live: Option<super::live::LiveProposal>,
) {
    let Run {
        mut analysis,
        mut generation,
    } = run;
    let current: HashSet<LineRef> = entries.iter().map(LineRef::of).collect();
    analysis.lines.retain(|line| current.contains(&line.line));
    analysis.transcript_sha256 = sha256.clone();
    // Unique within the file: the revision this change makes.
    generation.id = format!("g{}", file.revision + 1);
    generation.transcript_sha256 = sha256;
    let reconciled = match live {
        Some(live) if file.analysis.is_none() && file.generations.is_empty() => {
            let next = live.next_number;
            let seeded = store::SpeakerFile {
                analysis: Some(super::live::previous_for(&live, &analysis)),
                next_speaker: file.next_speaker.max(next),
                ..file.clone()
            };
            let mut reconciled =
                super::identity::reconcile(&seeded, analysis, entries, Some(&generation.id));
            // Every live number stays known (with no lines), so labels,
            // which follow a speaker's rank among the known ones, read the
            // number each voice had during the call.
            for speaker in super::live::numbered(next) {
                if !reconciled
                    .analysis
                    .speakers
                    .iter()
                    .any(|known| known.id == speaker.id)
                {
                    reconciled.analysis.speakers.push(speaker);
                }
            }
            reconciled
                .analysis
                .speakers
                .sort_by_key(|speaker| speaker.id);
            reconciled
        }
        _ => super::identity::reconcile(file, analysis, entries, Some(&generation.id)),
    };
    // Verdicts on remembered people follow their voice to its new number.
    file.people = super::identity::carry_people(file, &reconciled.analysis);
    file.next_speaker = file.next_speaker.max(reconciled.next_speaker);
    file.next_question = file.next_question.max(reconciled.next_question);
    file.questions.extend(reconciled.questions);
    file.analysis = Some(reconciled.analysis);
    file.current = Some(generation.id.clone());
    file.generations.push(generation);
    let extra = file
        .generations
        .len()
        .saturating_sub(store::GENERATIONS_KEPT);
    file.generations.drain(..extra);
    file.job = Some(Job {
        state: JobState::Complete,
        error: None,
        at_ms: now_ms(),
    });
}

fn record(directory: &Path, state: JobState, error: &color_eyre::Report) {
    tracing::warn!(%error, meeting = %directory.display(), "could not tell the meeting's speakers apart");
    let saved = store::update(directory, |file| {
        file.job = Some(Job {
            state,
            error: Some(error.to_string()),
            at_ms: now_ms(),
        });
        Ok(())
    });
    if let Err(error) = saved {
        tracing::info!(%error, "left the meeting's speakers file as it is");
    }
}
