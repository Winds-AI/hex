//! Labs › Speakers in meetings, at Stop: the live worker's closed system
//! track, kept for the after-call pass.
//!
//! A call heard whole by one live worker generation (never restarted, live
//! labels never stopped, the track closed complete and retained) has
//! already diarized every sample `system.wav` holds. Attributing the final
//! transcript against that closed track, with the voices it reports the
//! after-call merge pass would join merged, scored the same as a fresh
//! after-call `analyze` of the whole file on five real calls (1,604 judged
//! lines, 0.0 points apart), and skips that pass (20–35 s on an hour).
//!
//! So at Stop the live worker is parked here, one at a time, for at most
//! [`IDLE`]; a new recording, cancelling the meeting's speakers, or Hex
//! quitting lets it go sooner. The after-call pass ([`super::job`]) takes
//! it, checks that the track heard exactly the saved file (`audio.sha256`
//! against the WAV's samples as the worker decoded them), and attributes
//! the lines against it. Anything else (no parked worker, another meeting,
//! a mismatch, a failure) runs the after-call `analyze` as before.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::engine::{EngineVoice, Gate, TrackAnalysis, TrackExtra, VoiceExtra, VoiceSpan};
use super::worker::{Event, Stop, WireAttribution, WireShare, WireSpan, WireVoice, Worker, ms};

/// How long a parked worker waits for its after-call pass (which starts a
/// few seconds after Stop) before it is let go.
const IDLE: Duration = Duration::from_secs(300);
/// How often a waiting watchdog looks at Hex quitting.
const QUIT_POLL: Duration = Duration::from_millis(250);
/// The live track's sample rate.
const RATE: u32 = 16_000;
const TRACK: &str = "system";

/// Two voices of a closed live track the after-call merge pass would join:
/// `speaker` into `similar_to` (the older id).
#[derive(Clone, Copy, Debug, serde::Deserialize, PartialEq)]
pub(super) struct WireSimilar {
    pub speaker: u32,
    pub similar_to: u32,
}

/// The audio a closed live track took in: its SHA-256 is of the samples as
/// the worker decoded them (little-endian f32 of each s16 sample / 32768).
#[derive(Clone, Debug, Default, serde::Deserialize, PartialEq)]
pub(super) struct WireLiveAudio {
    #[serde(default)]
    pub t0_sec: f64,
    #[serde(default)]
    pub sample_rate: u32,
    #[serde(default)]
    pub accepted_samples: u64,
    #[serde(default)]
    pub sha256: Option<String>,
}

/// What `live_closed` says beside its track (kept boxed in the event).
#[derive(Clone, Debug, Default, serde::Deserialize, PartialEq)]
pub(super) struct WireClosed {
    #[serde(default)]
    pub generation: Option<String>,
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub retained: bool,
    #[serde(default)]
    pub spans: Vec<WireSpan>,
    #[serde(default)]
    pub voices: Vec<WireVoice>,
    #[serde(default)]
    pub similar_voices: Vec<WireSimilar>,
    #[serde(default)]
    pub model: Option<Value>,
    #[serde(default)]
    pub settings: Option<Value>,
    #[serde(default)]
    pub audio: Option<WireLiveAudio>,
}

/// What a cleanly closed live track said (`live_closed`).
#[derive(Clone, Debug)]
pub(super) struct Closed {
    generation: String,
    spans: Vec<WireSpan>,
    voices: Vec<WireVoice>,
    similar: Vec<WireSimilar>,
    model: Value,
    settings: Value,
    /// Samples it took in from 0, and their SHA-256 as the worker decoded
    /// them.
    accepted_samples: u64,
    sha256: String,
}

impl Closed {
    /// The track a `live_closed` event closed, when it can stand in for the
    /// after-call pass: complete, retained, from the start of the call, at
    /// 16 kHz, with its generation, model, settings, and audio hash.
    pub(super) fn of(event: Event) -> Option<Self> {
        let Event::LiveClosed { closed, .. } = event else {
            return None;
        };
        let WireClosed {
            generation,
            complete: true,
            retained: true,
            spans,
            voices,
            similar_voices,
            model,
            settings,
            audio: Some(audio),
        } = *closed
        else {
            return None;
        };
        let sha256 = audio.sha256.filter(|sha256| sha256.len() == 64)?;
        if audio.sample_rate != RATE || audio.t0_sec != 0.0 || audio.accepted_samples == 0 {
            return None;
        }
        Some(Self {
            generation: generation?,
            spans,
            voices,
            similar: similar_voices,
            model: model?,
            settings: settings?,
            accepted_samples: audio.accepted_samples,
            sha256,
        })
    }
}

/// A live worker parked with its closed track, for one meeting.
pub(super) struct Parked {
    directory: PathBuf,
    worker: Option<Worker>,
    closed: Closed,
    /// Tells this parking from a later one (the watchdog's).
    token: u64,
}

impl Drop for Parked {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.shutdown();
        }
    }
}

static SLOT: Mutex<Option<Parked>> = Mutex::new(None);
/// Signalled whenever the slot changes, so a watchdog ends at once.
static CHANGED: Condvar = Condvar::new();
static NEXT: AtomicU64 = AtomicU64::new(1);

fn slot() -> MutexGuard<'static, Option<Parked>> {
    SLOT.lock().unwrap_or_else(|error| error.into_inner())
}

/// Parks `worker` and its `closed` track for the after-call pass of the
/// meeting in `directory`, letting go of any worker parked before.
pub(super) fn park(directory: &Path, worker: Worker, closed: Closed) -> Option<JoinHandle<()>> {
    park_for(directory, worker, closed, IDLE)
}

/// [`park`] for at most `idle`. Returns the watchdog, which ends once the
/// worker is taken, replaced, or let go.
pub(super) fn park_for(
    directory: &Path,
    worker: Worker,
    closed: Closed,
    idle: Duration,
) -> Option<JoinHandle<()>> {
    let token = NEXT.fetch_add(1, Ordering::Relaxed);
    let replaced = slot().replace(Parked {
        directory: directory.to_path_buf(),
        worker: Some(worker),
        closed,
        token,
    });
    CHANGED.notify_all();
    // Shut down outside the lock.
    drop(replaced);
    let until = Instant::now() + idle;
    match thread::Builder::new()
        .name("meeting-speakers-handoff".into())
        .spawn(move || watch(token, until))
    {
        Ok(watchdog) => Some(watchdog),
        Err(error) => {
            tracing::warn!(%error, "could not keep the live speaker worker for after the call");
            let mut held = slot();
            let ours = held.as_ref().is_some_and(|parked| parked.token == token);
            let dropped = if ours { held.take() } else { None };
            drop(held);
            drop(dropped);
            None
        }
    }
}

/// Lets parking `token` go at `until`, or when Hex quits.
fn watch(token: u64, until: Instant) {
    let mut held = slot();
    loop {
        if held.as_ref().map(|parked| parked.token) != Some(token) {
            return;
        }
        let now = Instant::now();
        if now >= until || crate::desktop::process_exit::quitting() {
            let expired = held.take();
            drop(held);
            tracing::info!("the live speaker worker was not needed after the call; let go");
            drop(expired);
            return;
        }
        held = match CHANGED.wait_timeout(held, (until - now).min(QUIT_POLL)) {
            Ok((held, _)) => held,
            Err(error) => error.into_inner().0,
        };
    }
}

/// The worker parked for the meeting in `directory`, taken out of the slot.
pub(super) fn take(directory: &Path) -> Option<Parked> {
    let mut held = slot();
    if !held
        .as_ref()
        .is_some_and(|parked| same_folder(&parked.directory, directory))
    {
        return None;
    }
    let taken = held.take();
    drop(held);
    CHANGED.notify_all();
    taken
}

/// Lets go of the worker parked for `directory`, if any.
pub(super) fn discard(directory: &Path) {
    drop(take(directory));
}

/// Lets go of whatever worker is parked.
pub(super) fn discard_any() {
    let parked = slot().take();
    CHANGED.notify_all();
    drop(parked);
}

/// Whether a worker is parked for `directory` (tests).
#[cfg(test)]
pub(super) fn parked_for(directory: &Path) -> bool {
    slot()
        .as_ref()
        .is_some_and(|parked| same_folder(&parked.directory, directory))
}

fn same_folder(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The after-call result for the system track `wav` from a parked closed
/// track, and the engine that made it.
pub(super) struct Reused {
    pub analysis: TrackAnalysis,
    pub engine: Option<String>,
}

/// The closed track of `parked` as the after-call analysis of `wav`, with
/// its own answer for each of `lines` (milliseconds on the track's clock),
/// when it heard exactly `wav`; the worker is shut down either way. `None`
/// sends the track to the after-call `analyze` instead.
pub(super) fn reuse(
    mut parked: Parked,
    wav: &Path,
    lines: &[(u64, u64)],
    gate: &Gate,
) -> Option<Reused> {
    let started = Instant::now();
    let closed = &parked.closed;
    let heard = live_sha256(wav, closed.accepted_samples);
    if heard.as_deref() != Some(closed.sha256.as_str()) {
        tracing::info!(
            readable = heard.is_some(),
            "the live track did not hear exactly the saved call; analyzing it after the call"
        );
        return None;
    }
    let mut ids = Ids::of(&closed.spans, &closed.similar);
    let worker = parked.worker.as_mut()?;
    let mut analysis = analysis_of(closed, &mut ids, worker);
    let ranges = super::evidence::ranges_of(lines);
    let mut answers = match worker.attribute_track(TRACK, Some(&closed.generation), &ranges, gate) {
        Ok(answers) => answers,
        Err(Stop::Cancelled) => return None,
        Err(Stop::Failed(error)) => {
            tracing::warn!(%error, "the live track could not say who said each line; analyzing it after the call");
            return None;
        }
    };
    for answer in &mut answers {
        ids.remap(answer);
    }
    analysis.extra.lines = super::evidence::evidence_of(lines, &answers, &analysis);
    tracing::info!(
        lines = lines.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "the after-call pass used the live track heard during the call"
    );
    Some(Reused {
        analysis,
        engine: worker.name.clone(),
    })
}

/// The voices of the closed track as the after-call pass numbers them: a
/// voice the merge pass would join (`similar_voices`) takes the older id's
/// number, and numbers run 1..N by first appearance.
struct Ids {
    /// Union-find over raw voice ids: each joined set's root is its lowest
    /// id, so chains, cycles and repeated pairs all land on one voice.
    root: BTreeMap<u32, u32>,
    numbers: BTreeMap<u32, u32>,
}

/// An ambiguous answer whose two leaders are one voice is that voice only if
/// no third voice is still in it: one with this much speech of its own...
const CROSSTALK_SEC: f64 = 0.4;
/// ...or within this share of the line's speech of the joined voice (the
/// worker's `min_margin`).
const MIN_MARGIN: f64 = 0.1;

impl Ids {
    fn of(spans: &[WireSpan], similar: &[WireSimilar]) -> Self {
        let mut ids = Self {
            root: BTreeMap::new(),
            numbers: BTreeMap::new(),
        };
        for pair in similar {
            ids.join(pair.speaker, pair.similar_to);
        }
        for span in ordered(spans) {
            ids.get(span.speaker);
        }
        ids
    }

    fn find(&self, raw: u32) -> u32 {
        let mut id = raw;
        while let Some(&parent) = self.root.get(&id) {
            if parent == id {
                break;
            }
            id = parent;
        }
        id
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (low, high) = (a.min(b), a.max(b));
            self.root.insert(high, low);
        }
    }

    /// The number of raw voice `raw`, given on first sight.
    fn get(&mut self, raw: u32) -> u32 {
        let id = self.find(raw);
        let next = self.numbers.len() as u32 + 1;
        *self.numbers.entry(id).or_insert(next)
    }

    /// An `attribute` answer in these numbers: the shares of merged voices
    /// add up, and a tie between two voices that are one is that voice,
    /// unless another voice still contends for the line.
    fn remap(&mut self, answer: &mut WireAttribution) {
        answer.speaker = answer.speaker.map(|raw| self.get(raw));
        let mut shares: Vec<WireShare> = Vec::new();
        for share in &answer.breakdown {
            let speaker = self.get(share.speaker);
            match shares.iter_mut().find(|known| known.speaker == speaker) {
                Some(known) => known.sec += share.sec,
                None => shares.push(WireShare {
                    speaker,
                    sec: share.sec,
                }),
            }
        }
        answer.breakdown = shares;
        if answer.speaker.is_none()
            && answer.reason.as_deref() == Some("ambiguous")
            && let (Some(best), Some(second)) = (
                answer.best.and_then(|rival| rival.speaker),
                answer.second.and_then(|rival| rival.speaker),
            )
            && self.get(best) == self.get(second)
        {
            let joined = self.get(best);
            let mine = answer
                .breakdown
                .iter()
                .filter(|share| share.speaker == joined)
                .map(|share| share.sec)
                .sum::<f64>();
            let speech = answer
                .speech_sec
                .filter(|sec| *sec > 0.0)
                .unwrap_or_else(|| answer.breakdown.iter().map(|share| share.sec).sum());
            let contended = answer.breakdown.iter().any(|share| {
                share.speaker != joined
                    && (share.sec >= CROSSTALK_SEC
                        || (speech > 0.0 && (mine - share.sec) / speech < MIN_MARGIN))
            });
            // When `breakdown` is empty (every voice was below the worker's
            // 0.50 activity floor, e.g. 0.40/0.39/0.38), we cannot rule out a
            // third sub-threshold contender, so preserve ambiguity.
            if !answer.breakdown.is_empty() && mine > 0.0 && !contended {
                answer.speaker = Some(joined);
                answer.reason = None;
            }
        }
    }
}

/// Spans with time, in time order.
fn ordered(spans: &[WireSpan]) -> Vec<&WireSpan> {
    let mut kept: Vec<&WireSpan> = spans
        .iter()
        .filter(|span| ms(span.end) > ms(span.start))
        .collect();
    kept.sort_by_key(|span| (ms(span.start), ms(span.end), span.sid));
    kept
}

/// The closed track as an engine's answer for the track, without its lines.
fn analysis_of(closed: &Closed, ids: &mut Ids, worker: &Worker) -> TrackAnalysis {
    let kept = ordered(&closed.spans);
    let spans: Vec<VoiceSpan> = kept
        .iter()
        .map(|span| VoiceSpan {
            voice: ids.get(span.speaker),
            ..span.voice()
        })
        .collect();
    // Merged voices pool their embeddings by the speech each rests on; the
    // seed scores are the best-measured one's.
    let mut by: BTreeMap<u32, Vec<&WireVoice>> = BTreeMap::new();
    for voice in &closed.voices {
        by.entry(ids.get(voice.speaker)).or_default().push(voice);
    }
    let mut voices = Vec::new();
    let mut extra = Vec::new();
    for (id, heard) in by {
        let weight = |voice: &WireVoice| voice.embedding_sec.unwrap_or(1.0).max(0.0);
        let mut pooled: Option<Vec<f32>> = None;
        for voice in &heard {
            let Some(embedding) = voice.embedding.as_ref().filter(|e| !e.is_empty()) else {
                continue;
            };
            let sum = pooled.get_or_insert_with(|| vec![0.0; embedding.len()]);
            if sum.len() == embedding.len() {
                for (sum, value) in sum.iter_mut().zip(embedding) {
                    *sum += value * weight(voice);
                }
            }
        }
        let embedding = pooled.and_then(|sum| {
            let norm = sum.iter().map(|value| value * value).sum::<f32>().sqrt();
            (norm > 0.0).then(|| sum.iter().map(|value| value / norm).collect())
        });
        let best = heard.iter().max_by(|a, b| {
            weight(a)
                .total_cmp(&weight(b))
                .then(b.speaker.cmp(&a.speaker))
        });
        let embedding_sec: f32 = heard.iter().filter_map(|voice| voice.embedding_sec).sum();
        voices.push(EngineVoice {
            voice: id,
            embedding,
        });
        extra.push(VoiceExtra {
            voice: id,
            embedding_sec: heard
                .iter()
                .any(|voice| voice.embedding_sec.is_some())
                .then_some(embedding_sec),
            seeds: best
                .map(|voice| {
                    voice
                        .seeds
                        .iter()
                        .map(|seed| (seed.key.clone(), seed.cosine))
                        .collect()
                })
                .unwrap_or_default(),
        });
    }
    TrackAnalysis {
        spans,
        voices,
        embedding_model: worker.embedding_model.clone(),
        extra: TrackExtra {
            worker_generation: Some(closed.generation.clone()),
            worker_sha256: worker.program_sha256.clone(),
            audio_sha256: Some(closed.sha256.clone()),
            model: Some(closed.model.clone()),
            settings: Some(closed.settings.clone()),
            sids: kept.iter().filter_map(|span| span.sid).collect(),
            overlap_ms: kept.iter().map(|span| ms(span.overlap_sec)).collect(),
            voices: extra,
            lines: Vec::new(),
        },
    }
}

/// SHA-256 of `wav`'s samples as the live track took them in, which is how
/// `hexspk-worker` hashes a live track's `audio`: each sample as Hex hands it
/// over (clamped, scaled to 16 bits, `live::Resample`), decoded back as the
/// worker does (/ 32768), as little-endian f32. The track is 16-bit PCM
/// (already that quantisation) or, for meetings recorded before, 32-bit
/// float. `None` unless `wav` is 16 kHz mono with exactly `frames` samples.
pub(super) fn live_sha256(wav: &Path, frames: u64) -> Option<String> {
    let mut reader = hound::WavReader::open(wav).ok()?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != RATE || u64::from(reader.duration()) != frames {
        return None;
    }
    let samples: Box<dyn Iterator<Item = hound::Result<i16>>> =
        match (spec.sample_format, spec.bits_per_sample) {
            (hound::SampleFormat::Int, 16) => Box::new(reader.samples::<i16>()),
            (hound::SampleFormat::Float, 32) => Box::new(
                reader
                    .samples::<f32>()
                    .map(|sample| sample.map(crate::meeting::pcm16)),
            ),
            _ => return None,
        };
    const BUFFER: usize = 256 * 1024;
    let mut hasher = Sha256::new();
    let mut buffer: Vec<u8> = Vec::with_capacity(BUFFER + 4);
    for sample in samples {
        buffer.extend_from_slice(&(f32::from(sample.ok()?) / 32_768.0).to_le_bytes());
        if buffer.len() >= BUFFER {
            hasher.update(&buffer);
            buffer.clear();
        }
    }
    hasher.update(&buffer);
    Some(
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

#[cfg(test)]
mod ids_tests {
    use super::*;
    use crate::meeting::speakers::worker::WireRival;

    fn pairs(list: &[(u32, u32)]) -> Vec<WireSimilar> {
        list.iter()
            .map(|&(speaker, similar_to)| WireSimilar {
                speaker,
                similar_to,
            })
            .collect()
    }

    #[test]
    fn similar_voices_join_transitively_through_chains_cycles_and_repeats() {
        let mut ids = Ids::of(
            &[],
            &pairs(&[(3, 2), (2, 1), (1, 3), (3, 2), (5, 4), (4, 6)]),
        );
        assert_eq!(ids.find(3), 1);
        assert_eq!(ids.find(2), 1);
        assert_eq!(ids.find(6), 4);
        assert_eq!(ids.get(2), ids.get(3));
        assert_eq!(ids.get(1), ids.get(3));
        assert_eq!(ids.get(6), ids.get(5));
        assert_ne!(ids.get(5), ids.get(1));
        // A repeated pair with another target does not split the first join.
        let mut ids = Ids::of(&[], &pairs(&[(2, 1), (2, 3)]));
        assert_eq!(ids.get(1), ids.get(3));
    }

    fn ambiguous(breakdown: &[(u32, f64)], speech_sec: f64) -> WireAttribution {
        WireAttribution {
            start: 0.0,
            end: 5.0,
            speaker: None,
            reason: Some("ambiguous".into()),
            speech_sec: Some(speech_sec),
            breakdown: breakdown
                .iter()
                .map(|&(speaker, sec)| WireShare { speaker, sec })
                .collect(),
            best: Some(WireRival { speaker: Some(1) }),
            second: Some(WireRival { speaker: Some(2) }),
        }
    }

    #[test]
    fn a_tie_between_joined_voices_resolves_only_without_a_third_contender() {
        let mut ids = Ids::of(&[], &pairs(&[(2, 1)]));
        let mut answer = ambiguous(&[(1, 2.0), (2, 2.0), (3, 0.1)], 4.1);
        ids.remap(&mut answer);
        assert_eq!(answer.speaker, Some(ids.get(1)));
        assert_eq!(answer.reason, None);

        let mut answer = ambiguous(&[(1, 2.0), (2, 2.0), (3, 0.5)], 4.5);
        ids.remap(&mut answer);
        assert_eq!(answer.speaker, None, "a third voice in crosstalk");
        assert_eq!(answer.reason.as_deref(), Some("ambiguous"));
    }
    /// Union-find over random `similar_voices` graphs (chains, cycles,
    /// stars, repeats, self-loops) is an equivalence relation whose root is
    /// the lowest voice of each class, and numbers follow the classes.
    #[test]
    fn similar_voices_form_an_equivalence_with_the_lowest_root() {
        let mut state: u64 = 0x1d5_352;
        let mut next = |n: u64| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d) % n
        };
        for case in 0..1_000 {
            let voices = 1 + next(10) as u32;
            let edges: Vec<(u32, u32)> = (0..next(14))
                .map(|_| {
                    (
                        1 + next(u64::from(voices)) as u32,
                        1 + next(u64::from(voices)) as u32,
                    )
                })
                .collect();
            let mut ids = Ids::of(&[], &pairs(&edges));
            // Reference classes by repeated relaxation.
            let mut class: Vec<u32> = (0..=voices).collect();
            loop {
                let mut changed = false;
                for &(a, b) in &edges {
                    let low = class[a as usize].min(class[b as usize]);
                    for v in [a, b] {
                        if class[v as usize] != low {
                            class[v as usize] = low;
                            changed = true;
                        }
                    }
                }
                for v in 1..=voices {
                    let root = class[class[v as usize] as usize];
                    if class[v as usize] != root {
                        class[v as usize] = root;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for a in 1..=voices {
                assert_eq!(
                    ids.find(a),
                    class[a as usize],
                    "case {case}: {edges:?} voice {a}"
                );
                for b in 1..=voices {
                    let same = class[a as usize] == class[b as usize];
                    assert_eq!(
                        ids.get(a) == ids.get(b),
                        same,
                        "case {case}: {edges:?} {a}~{b}"
                    );
                }
            }
        }
    }

    /// A tie between joined voices never resolves while a third voice has
    /// 0.4 s of crosstalk or is within the margin of the joined voice.
    #[test]
    fn a_contended_tie_stays_ambiguous_over_random_shares() {
        let mut state: u64 = 0xa3b_352;
        let mut unit = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..2_000 {
            let mut ids = Ids::of(&[], &pairs(&[(2, 1)]));
            let (one, two, third) = (unit() * 3.0, unit() * 3.0, unit() * 1.5);
            let speech = one + two + third;
            let mut answer = ambiguous(&[(1, one), (2, two), (3, third)], speech);
            ids.remap(&mut answer);
            let contended = third >= CROSSTALK_SEC
                || (speech > 0.0 && ((one + two) - third) / speech < MIN_MARGIN);
            if contended {
                assert_eq!(answer.speaker, None, "case {case}: {one} {two} {third}");
                assert_eq!(answer.reason.as_deref(), Some("ambiguous"), "case {case}");
            } else {
                assert_eq!(
                    answer.speaker,
                    Some(ids.get(1)),
                    "case {case}: {one} {two} {third}"
                );
            }
        }
    }
}

#[cfg(test)]
mod wav_tests {
    use super::*;

    fn write(path: &Path, int: bool, samples: &[f32]) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: if int { 16 } else { 32 },
            sample_format: if int {
                hound::SampleFormat::Int
            } else {
                hound::SampleFormat::Float
            },
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for &sample in samples {
            if int {
                writer.write_sample(crate::meeting::pcm16(sample)).unwrap();
            } else {
                writer.write_sample(sample).unwrap();
            }
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn a_16_bit_track_hashes_and_reads_as_its_float_original() {
        let folder = std::env::temp_dir().join(format!("hex-wav-parity-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let samples: Vec<f32> = (0..4_000)
            .map(|at| ((at as f32) * 0.013).sin() * 1.2)
            .collect();
        let (int, float) = (folder.join("i16.wav"), folder.join("f32.wav"));
        write(&int, true, &samples);
        write(&float, false, &samples);
        let frames = samples.len() as u64;
        assert_eq!(live_sha256(&int, frames), live_sha256(&float, frames));
        assert!(live_sha256(&int, frames).is_some());
        assert_eq!(live_sha256(&int, frames + 1), None);

        let read = |path: &Path| -> Vec<f32> {
            let mut reader = hound::WavReader::open(path).unwrap();
            crate::meeting::transcript::track_samples(&mut reader)
                .collect::<Result<_, _>>()
                .unwrap()
        };
        let (from_int, from_float) = (read(&int), read(&float));
        assert_eq!(from_int.len(), from_float.len());
        for (a, b) in from_int.iter().zip(&from_float) {
            assert!((a - b.clamp(-1.0, 1.0)).abs() < 1.0e-4, "{a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&folder);
    }
}
