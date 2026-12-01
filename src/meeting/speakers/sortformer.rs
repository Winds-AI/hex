//! NVIDIA Sortformer 4spk v2.1 through transcribe.cpp: the default speaker
//! engine. It runs inside `hex speaker-worker` (see [`super::serve`]), a
//! child process, never in the app itself. The model's memory grows with the audio it is
//! given, so a track runs in overlapping 10-minute chunks whose voices are
//! matched by who talks in the overlap. It reports activity only: spans have
//! no confidence and no embedding (transcribe.cpp's segments carry `p = NaN`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(test))]
use std::thread;
#[cfg(not(test))]
use std::time::Duration;

use color_eyre::eyre::{Result, eyre};

use super::engine::{EngineVoice, Gate, Progress, SpeakerEngine, TrackAnalysis, VoiceSpan};
use crate::transcription::models as transcription_models;

/// Audio the model sees at once, and how much of it repeats the previous
/// chunk so its speakers can be matched.
const CHUNK_MS: u64 = 10 * 60 * 1_000;
const OVERLAP_MS: u64 = 60 * 1_000;
const RATE: u64 = 16_000;
/// Talking together for less than this in an overlap is no match.
const MIN_MATCH_MS: u64 = 500;

#[cfg_attr(test, allow(dead_code))]
static DOWNLOAD_STARTED: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Called while the Lab is on: downloads the speaker model once, so the
/// first meeting after turning it on is ready.
pub(crate) fn prepare() {
    if INSTALLED.load(Ordering::Relaxed) {
        return;
    }
    let installed = if super::engine::speaker_worker().is_some() {
        transcription_models::speaker_engine_models().is_some()
    } else {
        transcription_models::speaker_model_installed()
    };
    if installed {
        INSTALLED.store(true, Ordering::Relaxed);
    } else {
        start_download();
    }
}

fn start_download() {
    #[cfg(not(test))]
    if !DOWNLOAD_STARTED.swap(true, Ordering::Relaxed) {
        let _ = thread::Builder::new()
            .name("hex-speaker-model-download".into())
            .spawn(|| {
                // The models of the engine this Hex runs: `hexspk-worker`'s
                // two when it ships one, else the Sortformer model.
                let downloaded = if super::engine::speaker_worker().is_some() {
                    transcription_models::download_speaker_engine_models(&AtomicBool::new(false))
                        .map(|_| ())
                } else {
                    transcription_models::download_speaker_model(&AtomicBool::new(false))
                        .map(|_| ())
                };
                if let Err(error) = downloaded {
                    tracing::warn!(%error, "could not download the speaker model");
                    // The next pass of the meeting controller tries again.
                    thread::sleep(Duration::from_secs(60));
                    DOWNLOAD_STARTED.store(false, Ordering::Relaxed);
                }
            });
    }
}

/// The installed speaker model, as the worker's `load` names it.
pub struct InstalledModel {
    pub path: std::path::PathBuf,
    pub sha256: String,
}

/// The speaker model, once it is on disk; fails, and starts the download,
/// while it is missing.
pub fn installed_model() -> Result<InstalledModel> {
    if !transcription_models::speaker_model_installed() {
        start_download();
        return Err(eyre!(
            "The speaker model is still downloading; try again when it's ready"
        ));
    }
    Ok(InstalledModel {
        path: transcription_models::speaker_model_path()?,
        sha256: transcription_models::SPEAKER_MODEL_ARTIFACT
            .sha256
            .to_string(),
    })
}

/// The engine inside the worker, with the model it was told to load.
pub struct Sortformer {
    model: std::path::PathBuf,
}

impl Sortformer {
    pub fn at(model: std::path::PathBuf) -> Self {
        Self { model }
    }
}

impl SpeakerEngine for Sortformer {
    fn id(&self) -> String {
        transcription_models::SPEAKER_MODEL_ARTIFACT
            .variant
            .to_string()
    }

    fn analyze(
        &mut self,
        track: &Path,
        _lines: &[(u64, u64)],
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis> {
        gate.check()?;
        let model = load_model(&self.model)?;
        let mut session = model.diarize_session()?;
        let mut reader = hound::WavReader::open(track)
            .map_err(|error| eyre!("could not read {}: {error}", track.display()))?;
        let rate = reader.spec().sample_rate;
        // hound counts a file's duration in frames, whatever its channels.
        let total_ms = u64::from(reader.duration()) * 1_000 / u64::from(rate.max(1));
        progress(Progress {
            done_ms: 0,
            total_ms,
        });
        let mut resampler =
            Some(crate::dictation::StreamingResampler::new(rate).map_err(|error| eyre!(error))?);
        let mut samples = crate::meeting::transcript::track_samples(&mut reader);
        let blocks = std::iter::from_fn(|| {
            let mut block = Vec::with_capacity(rate as usize);
            for sample in samples.by_ref().take(rate as usize) {
                match sample {
                    Ok(sample) => block.push(sample),
                    Err(error) => return Some(Err(eyre!(error))),
                }
            }
            if block.is_empty() {
                return resampler.take().map(|resampler| Ok(resampler.finish()));
            }
            Some(Ok(resampler.as_mut()?.push(&block)))
        });
        let mut done_ms = 0;
        let segments = diarize_stream(blocks, |pcm| {
            gate.check()?;
            done_ms = (done_ms + pcm.len() as u64 * 1_000 / RATE).min(total_ms);
            let options = transcribe_cpp::DiarizeOptions::default();
            Ok(session
                .run(pcm, &options)?
                .into_iter()
                .filter(|segment| segment.t1_ms > segment.t0_ms && segment.speaker_id > 0)
                .map(|segment| Segment {
                    start_ms: segment.t0_ms.max(0) as u64,
                    end_ms: segment.t1_ms.max(0) as u64,
                    speaker: segment.speaker_id as u32,
                })
                .collect::<Vec<_>>())
            .inspect(|_| progress(Progress { done_ms, total_ms }))
        })?;
        let spans: Vec<VoiceSpan> = segments
            .into_iter()
            .map(|segment| VoiceSpan {
                start_ms: segment.start_ms,
                end_ms: segment.end_ms,
                voice: segment.speaker,
                score: None,
                embedding: None,
            })
            .collect();
        let voices = spans
            .iter()
            .map(|span| span.voice)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|voice| EngineVoice {
                voice,
                embedding: None,
            })
            .collect();
        Ok(TrackAnalysis {
            spans,
            voices,
            ..TrackAnalysis::default()
        })
    }
}

/// Loads the speaker model. Off macOS the backend is the one Speech engine
/// chose (`init_backends`), so a CPU choice or a GPU that crashed before
/// never loads a driver here either.
fn load_model(path: &Path) -> Result<transcribe_cpp::Model> {
    #[cfg(not(target_os = "macos"))]
    let backend = crate::transcription::local_transcriber::init_backends()?;
    #[cfg(target_os = "macos")]
    let backend = transcribe_cpp::Backend::Auto;
    Ok(transcribe_cpp::Model::load_with(
        path,
        &transcribe_cpp::ModelOptions {
            backend,
            ..Default::default()
        },
    )?)
}

/// One stretch of one voice, in milliseconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker: u32,
}

/// Feeds 16 kHz audio to `run` in overlapping chunks and stitches what it
/// finds into one set of segments with speaker ids shared by every chunk.
pub(super) fn diarize_stream(
    blocks: impl Iterator<Item = Result<Vec<f32>>>,
    mut run: impl FnMut(&[f32]) -> Result<Vec<Segment>>,
) -> Result<Vec<Segment>> {
    let chunk = samples(CHUNK_MS);
    let step = samples(CHUNK_MS - OVERLAP_MS);
    let mut buffer = Vec::with_capacity(chunk);
    let mut offset_ms = 0;
    let mut chunks = Vec::new();
    for block in blocks {
        buffer.extend(block?);
        while buffer.len() >= chunk {
            chunks.push((offset_ms, run(&buffer[..chunk])?));
            buffer.drain(..step);
            offset_ms += CHUNK_MS - OVERLAP_MS;
        }
    }
    // What is left after a full chunk is its overlap, already heard.
    if !buffer.is_empty() && (chunks.is_empty() || buffer.len() > samples(OVERLAP_MS)) {
        chunks.push((offset_ms, run(&buffer)?));
    }
    Ok(stitch(&chunks, OVERLAP_MS))
}

pub(super) fn samples(ms: u64) -> usize {
    (ms * RATE / 1_000) as usize
}

/// Joins chunks that start at their offsets and repeat `overlap_ms` of the
/// chunk before. A chunk's speakers take the ids of the previous chunk's
/// speakers they talk together with most in the overlap; the rest get new
/// ids. Each chunk keeps its segments from the middle of its leading
/// overlap to the middle of the next.
pub(super) fn stitch(chunks: &[(u64, Vec<Segment>)], overlap_ms: u64) -> Vec<Segment> {
    let mut stitched = Vec::new();
    let mut previous: Vec<Segment> = Vec::new();
    let mut next_id = 1;
    for (index, (offset, segments)) in chunks.iter().enumerate() {
        let segments: Vec<Segment> = segments
            .iter()
            .map(|segment| Segment {
                start_ms: segment.start_ms + offset,
                end_ms: segment.end_ms + offset,
                speaker: segment.speaker,
            })
            .collect();
        let ids = match_speakers(
            &previous,
            &segments,
            (*offset, offset + overlap_ms),
            &mut next_id,
        );
        let global: Vec<Segment> = segments
            .iter()
            .map(|segment| Segment {
                speaker: ids[&segment.speaker],
                ..*segment
            })
            .collect();
        let low = if index == 0 {
            0
        } else {
            offset + overlap_ms / 2
        };
        let high = chunks
            .get(index + 1)
            .map_or(u64::MAX, |(next, _)| next + overlap_ms / 2);
        stitched.extend(global.iter().filter_map(|segment| {
            let start_ms = segment.start_ms.max(low);
            let end_ms = segment.end_ms.min(high);
            (end_ms > start_ms).then_some(Segment {
                start_ms,
                end_ms,
                ..*segment
            })
        }));
        previous = global;
    }
    stitched.sort_by_key(|segment| (segment.start_ms, segment.speaker));
    stitched
}

/// The id each of `current`'s chunk-local speakers takes.
fn match_speakers(
    previous: &[Segment],
    current: &[Segment],
    (low, high): (u64, u64),
    next_id: &mut u32,
) -> HashMap<u32, u32> {
    let mut together: HashMap<(u32, u32), u64> = HashMap::new();
    for old in previous {
        for new in current {
            let start = old.start_ms.max(new.start_ms).max(low);
            let end = old.end_ms.min(new.end_ms).min(high);
            if end > start {
                *together.entry((old.speaker, new.speaker)).or_default() += end - start;
            }
        }
    }
    let mut pairs: Vec<_> = together.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut ids = HashMap::new();
    let mut taken = BTreeSet::new();
    for ((old, new), shared_ms) in pairs {
        if shared_ms >= MIN_MATCH_MS && !ids.contains_key(&new) && taken.insert(old) {
            ids.insert(new, old);
            *next_id = (*next_id).max(old + 1);
        }
    }
    let mut local: Vec<u32> = current.iter().map(|segment| segment.speaker).collect();
    local.sort_unstable();
    local.dedup();
    for speaker in local {
        ids.entry(speaker).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            id
        });
    }
    ids
}
