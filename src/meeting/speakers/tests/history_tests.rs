//! Generated histories: the specification of who a speaker is, checked
//! after every step of random meetings.
//!
//! A meeting is a hidden truth on the audio timeline (who really spoke when,
//! including two people at once and speaker changes inside a line) plus a
//! transcript over it. Steps are runs of engines with different span
//! semantics (exact, padded, fragmented, coarse; spans that do not follow
//! lines; overlapping voices; low-score abstentions; per-span and per-voice
//! embeddings; empty, all-overlap and repeated runs), every correction,
//! Undo at any point, and transcript changes (splits at any point, joins,
//! extensions, boundary moves, deletions and their return, rewrites).
//! Every step goes through the production code (`job::merge_result`,
//! `corrections::apply`, `store::change_in` with its parse-back,
//! `projection::project`).
//!
//! The oracle is independent of the implementation: it replays the stored
//! log with its own interval arithmetic and its own merge roots, and judges
//! what the person sees. Invariants after every step:
//!
//! 1. Readable: every accepted step's file parses back, identical.
//! 2. A line the person gave someone shows that person while it exists;
//!    when the transcript no longer has it, it is listed until settled.
//! 3. Authority: a confirmed person is shown on a line only with valid
//!    authority for that line: the line was given to them, or their
//!    confirmed evidence (what they vouched for, plus a yes, minus every
//!    no) covers all speech the latest run heard in the line and touches
//!    the line. Shown as the line's only speaker, no other confirmed
//!    person's evidence may lie in the line. No exemption while some
//!    question is open. With a truthful person, a person is shown only on
//!    a line they really spoke in.
//! 4. Undo right after a correction restores the view exactly.
//! 5. Ids (speakers and questions) are never reused.
//! 6. An open question disappears only when answered (or resolved), or
//!    when Undo took away everything said about its speaker.
//! 7. Replaying the stored history from scratch gives the same view.
//! 8. Conservation: for every line that holds speech a person confirmed
//!    (and that nobody gave to someone since), that person is still shown
//!    on it, or a question about them whose audio overlaps exactly that
//!    speech is open and visible. Never a silent change to another person,
//!    to Them, to unclear or to overlapping.
//! 9. Every question the oracle counts as open is visible in the pane.
//! 10. Right after a run, confirmed speech in a line the run gave no voice
//!     has an Unheard question about it (open, answered or resolved).
//! 11. A yes vouches at most for what its question presented (its own
//!     stretches), derived from the question as displayed, never from what
//!     the production code wrote; a voice holding speech the question did
//!     not present does not join the person, and that rest is asked again.
//! 12. A promotion rests on line fixes only: the oracle counts it while its
//!     lines are still given to that person and no line given to someone
//!     else voted for its voice when given, and a correction that withdraws
//!     it leaves a question about that voice.
//! 13. The vote recorded with each line fix is the line's vote by the
//!     oracle's own naming-rules arithmetic on the analysis it was made over.
//!
//! Authority (3) compares a sole name against each concurrent voice of the
//! run separately: two voices talking at once for 0.4 s are not one person.
//!
//! The suite runs a few hundred histories; `HEX_SPEAKERS_HISTORY_STEPS`
//! (total steps) and `HEX_SPEAKERS_HISTORY_SEED` run it long:
//! `HEX_SPEAKERS_HISTORY_STEPS=500000 cargo test generated_histories -- --nocapture`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::super::assign::Track;
use super::super::corrections::{Fix, Target, apply};
use super::super::engine::{EngineVoice, LineEvidence, TrackExtra, VoiceSpan};
use super::super::job::{analysis_of, merge_result};
use super::super::projection::{Provenance, Voice, Voices, project};
use super::super::store::{self, LineRef, Loaded, Op, SpeakerFile};
use crate::meeting::{MeetingSource, TranscriptEntry, TranscriptEntryKey};

const SYSTEM: MeetingSource = MeetingSource::System;
const MIC: MeetingSource = MeetingSource::Microphone;

/// xorshift64*: small, seeded, and the same everywhere.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
    fn range(&mut self, low: u64, high: u64) -> u64 {
        if high <= low {
            low
        } else {
            low + self.next() % (high - low + 1)
        }
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            None
        } else {
            Some(&items[self.below(items.len())])
        }
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            let other = self.below(index + 1);
            items.swap(index, other);
        }
    }
}

// ---------------------------------------------------------------------------
// The oracle's own interval arithmetic (never the production one).

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Iv {
    source: u8,
    a: u64,
    b: u64,
}

fn src(source: MeetingSource) -> u8 {
    match source {
        MeetingSource::System => 0,
        MeetingSource::Microphone => 1,
    }
}

fn iv(source: MeetingSource, a: u64, b: u64) -> Iv {
    Iv {
        source: src(source),
        a,
        b: b.max(a),
    }
}

/// Sorted, disjoint, non-empty.
fn norm(mut set: Vec<Iv>) -> Vec<Iv> {
    set.retain(|x| x.b > x.a);
    set.sort();
    let mut out: Vec<Iv> = Vec::new();
    for x in set {
        match out.last_mut() {
            Some(last) if last.source == x.source && x.a <= last.b => last.b = last.b.max(x.b),
            _ => out.push(x),
        }
    }
    out
}

fn plus(a: &[Iv], b: &[Iv]) -> Vec<Iv> {
    norm(a.iter().chain(b).copied().collect())
}

fn minus(a: &[Iv], b: &[Iv]) -> Vec<Iv> {
    let b = norm(b.to_vec());
    let mut out = Vec::new();
    for x in norm(a.to_vec()) {
        let mut at = x.a;
        for y in b.iter().filter(|y| y.source == x.source && y.a < x.b) {
            if y.b <= at {
                continue;
            }
            if y.a > at {
                out.push(Iv {
                    source: x.source,
                    a: at,
                    b: y.a,
                });
            }
            at = at.max(y.b);
        }
        if at < x.b {
            out.push(Iv {
                source: x.source,
                a: at,
                b: x.b,
            });
        }
    }
    out
}

fn inter(a: &[Iv], b: &[Iv]) -> Vec<Iv> {
    let (a, b) = (norm(a.to_vec()), norm(b.to_vec()));
    let mut out = Vec::new();
    for x in &a {
        for y in b.iter().filter(|y| y.source == x.source) {
            let (lo, hi) = (x.a.max(y.a), x.b.min(y.b));
            if hi > lo {
                out.push(Iv {
                    source: x.source,
                    a: lo,
                    b: hi,
                });
            }
        }
    }
    norm(out)
}

fn ms(set: &[Iv]) -> u64 {
    norm(set.to_vec()).iter().map(|x| x.b - x.a).sum()
}

fn line_iv(key: &TranscriptEntryKey) -> Iv {
    iv(key.source, key.start_ms, key.end_ms.max(key.start_ms + 1))
}

// ---------------------------------------------------------------------------
// The hidden truth.

/// Who really spoke when: utterances on the audio timeline. Two can overlap
/// (crosstalk); a transcript line can hold several.
#[derive(Clone, Debug)]
struct Truth {
    utterances: Vec<(MeetingSource, u64, u64, usize)>,
}

impl Truth {
    /// The people who really spoke inside `[start, end)` on `source`.
    fn people(&self, source: MeetingSource, start: u64, end: u64) -> BTreeSet<usize> {
        self.utterances
            .iter()
            .filter(|(s, a, b, _)| *s == source && *a < end && start < *b)
            .map(|u| u.3)
            .collect()
    }

    /// The one person of a stretch, when it is one person's.
    fn one(&self, source: MeetingSource, start: u64, end: u64) -> Option<usize> {
        let people = self.people(source, start, end);
        (people.len() == 1).then(|| *people.first().unwrap())
    }
}

fn name_of(person: usize) -> String {
    format!("P{person}")
}

// ---------------------------------------------------------------------------
// Steps.

#[derive(Clone, Debug)]
enum Step {
    Run {
        engine: String,
        model: Option<String>,
        system: TrackAnalysisSpec,
        microphone: TrackAnalysisSpec,
    },
    Fix(Fix),
    Transcript(Change),
}

#[derive(Clone, Debug, Default)]
struct TrackAnalysisSpec {
    spans: Vec<VoiceSpan>,
    voices: Vec<EngineVoice>,
    /// The engine's answer per line with the naming rules' evidence (clean
    /// speech, voiceprint match), so line fixes vote and can promote.
    lines: Vec<LineEvidence>,
}

/// A transcript change, by the line(s) it starts from.
#[derive(Clone, Debug)]
enum Change {
    /// Split at a fraction (per mille) of the line, not only the middle.
    Split(TranscriptEntryKey, u64),
    /// Join with the next line of the same track.
    Join(TranscriptEntryKey),
    /// Extend the end (and/or start) by up to these milliseconds, never
    /// into a neighbour.
    Extend(TranscriptEntryKey, u64, u64),
    /// Move the boundary between this line and the next one of its track
    /// to a point (per mille of the pair's whole span).
    Shift(TranscriptEntryKey, u64),
    Delete(TranscriptEntryKey),
    /// Put back the line deleted `n`-th most recently, when it fits.
    Return(usize),
    /// New words, same time.
    Rewrite(TranscriptEntryKey, u64),
}

/// A meeting held in memory.
#[derive(Clone, Debug)]
struct State {
    file: SpeakerFile,
    entries: Vec<TranscriptEntry>,
    deleted: Vec<TranscriptEntry>,
}

/// What the person sees, for comparing two states.
#[derive(Clone, Debug, PartialEq)]
struct View {
    labels: Vec<(TranscriptEntryKey, String)>,
    voices: Voices,
}

fn view(state: &State) -> View {
    let mut entries = state.entries.clone();
    let mut voices = project(&Loaded::Ready(state.file.clone()), &mut entries, false);
    voices.revision = 0;
    View {
        labels: entries
            .iter()
            .map(|entry| {
                (
                    TranscriptEntryKey::of(entry),
                    voices.label_of(entry).english(),
                )
            })
            .collect(),
        voices,
    }
}

/// Who a line shows, as the oracle reads the view: the speaker ids shown
/// as its speaker(s) (one for a line of one speaker; several for a line
/// shown as several), or none (source label, unclear, overlapping).
fn shown_ids(view: &View, key: &TranscriptEntryKey) -> Vec<u32> {
    display_of(view, key).0
}

/// The same, and whether the line shows one speaker as its only one.
fn display_of(view: &View, key: &TranscriptEntryKey) -> (Vec<u32>, bool) {
    let ids = shown_ids_inner(view, key);
    let sole = matches!(
        view.voices.attribution_at(*key).map(|found| found.voice),
        Some(Voice::Speaker(_))
    );
    (ids, sole)
}

fn shown_ids_inner(view: &View, key: &TranscriptEntryKey) -> Vec<u32> {
    match view.voices.attribution_at(*key) {
        Some(found) => match found.voice {
            Voice::Speaker(id) => vec![id],
            Voice::Multiple => found.candidates.clone(),
            _ => Vec::new(),
        },
        None => Vec::new(),
    }
}

fn sorted_insert(entries: &mut Vec<TranscriptEntry>, entry: TranscriptEntry) {
    entries.push(entry);
    entries.sort_by_key(|entry| (entry.start_ms, src(entry.source), entry.end_ms));
}

fn next_of(entries: &[TranscriptEntry], index: usize) -> Option<usize> {
    let entry = &entries[index];
    entries
        .iter()
        .enumerate()
        .filter(|(_, other)| other.source == entry.source && other.start_ms >= entry.end_ms)
        .min_by_key(|(_, other)| other.start_ms)
        .map(|(at, _)| at)
}

fn prev_end(entries: &[TranscriptEntry], index: usize) -> u64 {
    let entry = &entries[index];
    entries
        .iter()
        .filter(|other| other.source == entry.source && other.end_ms <= entry.start_ms)
        .map(|other| other.end_ms)
        .max()
        .unwrap_or(0)
}

fn fits(entries: &[TranscriptEntry], candidate: &TranscriptEntry) -> bool {
    entries.iter().all(|other| {
        other.source != candidate.source
            || other.end_ms <= candidate.start_ms
            || candidate.end_ms <= other.start_ms
    })
}

/// Applies a transcript change; `false` when it does not apply now.
fn change_transcript(state: &mut State, change: &Change) -> bool {
    let find = |entries: &[TranscriptEntry], key: &TranscriptEntryKey| {
        entries.iter().position(|entry| key.matches(entry))
    };
    match change {
        Change::Split(key, permille) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            let entry = state.entries[index].clone();
            let at = entry.start_ms + (entry.end_ms - entry.start_ms) * permille / 1000;
            if at <= entry.start_ms + 200 || at + 200 >= entry.end_ms {
                return false;
            }
            let words: Vec<&str> = entry.text.split(' ').collect();
            let cut =
                ((words.len() as u64 * permille / 1000) as usize).clamp(1, words.len().max(2) - 1);
            let mut first = entry.clone();
            first.end_ms = at;
            first.text = words[..cut.min(words.len())].join(" ");
            let mut second = entry.clone();
            second.start_ms = at;
            second.text = format!("{} …", words[cut.min(words.len())..].join(" "));
            state.entries.splice(index..=index, [first, second]);
            true
        }
        Change::Join(key) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            let Some(next) = next_of(&state.entries, index) else {
                return false;
            };
            let (a, b) = (state.entries[index].clone(), state.entries[next].clone());
            let joined = TranscriptEntry {
                source: a.source,
                start_ms: a.start_ms,
                end_ms: b.end_ms,
                text: format!("{} {}", a.text, b.text),
                voice: None,
            };
            let (low, high) = (index.min(next), index.max(next));
            state.entries.remove(high);
            state.entries.remove(low);
            sorted_insert(&mut state.entries, joined);
            true
        }
        Change::Extend(key, later, earlier) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            let limit = next_of(&state.entries, index)
                .map_or(u64::MAX, |next| state.entries[next].start_ms);
            let floor = prev_end(&state.entries, index);
            let entry = &mut state.entries[index];
            let end = (entry.end_ms + later).min(limit);
            let start = entry.start_ms.saturating_sub(*earlier).max(floor);
            if end == entry.end_ms && start == entry.start_ms {
                return false;
            }
            entry.end_ms = end;
            entry.start_ms = start;
            state
                .entries
                .sort_by_key(|entry| (entry.start_ms, src(entry.source), entry.end_ms));
            true
        }
        Change::Shift(key, permille) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            let Some(next) = next_of(&state.entries, index) else {
                return false;
            };
            let (start, end) = (state.entries[index].start_ms, state.entries[next].end_ms);
            let at = start + (end - start) * permille / 1000;
            if at < start + 300 || at + 300 > end {
                return false;
            }
            state.entries[index].end_ms = at;
            state.entries[next].start_ms = at;
            true
        }
        Change::Delete(key) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            if state.entries.len() <= 2 {
                return false;
            }
            let entry = state.entries.remove(index);
            state.deleted.push(entry);
            true
        }
        Change::Return(n) => {
            if state.deleted.is_empty() {
                return false;
            }
            let at = state.deleted.len() - 1 - (n % state.deleted.len());
            let entry = state.deleted[at].clone();
            if !fits(&state.entries, &entry) {
                return false;
            }
            state.deleted.remove(at);
            sorted_insert(&mut state.entries, entry);
            true
        }
        Change::Rewrite(key, salt) => {
            let Some(index) = find(&state.entries, key) else {
                return false;
            };
            state.entries[index].text = format!("{} (rewritten {salt})", state.entries[index].text);
            true
        }
    }
}

/// Applies one step; `Ok(false)` when the step was refused, which changes
/// nothing.
fn apply_step(state: &mut State, step: &Step, at: u64) -> Result<bool, String> {
    match step {
        Step::Run {
            engine,
            model,
            system,
            microphone,
        } => {
            let tracks = [(SYSTEM, system), (MIC, microphone)]
                .into_iter()
                .map(|(source, spec)| Track {
                    source,
                    shift_ms: 0,
                    spans: spec.spans.clone(),
                    voices: spec.voices.clone(),
                    extra: TrackExtra {
                        lines: spec.lines.clone(),
                        ..Default::default()
                    },
                })
                .collect::<Vec<_>>();
            let run = analysis_of(engine.clone(), &state.entries, &tracks, model.clone());
            let entries = state.entries.clone();
            store::change_in(&mut state.file, |file| {
                merge_result(file, run, &entries, "sha".into());
                Ok(())
            })
            .map_err(|error| format!("a run was refused: {error}"))?;
            Ok(true)
        }
        Step::Fix(fix) => {
            let entries = state.entries.clone();
            Ok(store::change_in(&mut state.file, |file| {
                apply(file, &entries, false, fix.clone(), at)
            })
            .is_ok())
        }
        Step::Transcript(change) => Ok(change_transcript(state, change)),
    }
}

// ---------------------------------------------------------------------------
// Generation.

/// A fresh meeting: utterances on the call (people 1..) and at the
/// microphone (person 0), sometimes two at once; lines over them, some
/// holding two people.
fn meeting(rng: &mut Rng) -> (State, Truth) {
    let people = 1 + rng.below(4);
    let count = 5 + rng.below(10);
    let mut at = 0;
    let mut utterances: Vec<(MeetingSource, u64, u64, usize)> = Vec::new();
    for _ in 0..count {
        let microphone = rng.chance(20);
        let (source, person) = if microphone {
            (MIC, 0)
        } else {
            (SYSTEM, 1 + rng.below(people))
        };
        let length = rng.range(1_500, 8_000);
        // Crosstalk: a call voice starts before the previous one ends.
        let start = match utterances.last() {
            Some(last) if last.0 == source && source == SYSTEM && people > 1 && rng.chance(12) => {
                last.2
                    .saturating_sub(rng.range(300, 1_500))
                    .max(last.1 + 200)
            }
            _ => at,
        };
        let person = match utterances.last() {
            Some(last) if start < last.2 && last.3 == person => 1 + (person % people),
            _ => person,
        };
        utterances.push((source, start, start + length, person));
        at = at.max(start + length) + rng.range(300, 2_000);
    }
    // Lines: per track, utterances in time order; overlapping or (sometimes)
    // close ones of different people share a line.
    let mut entries: Vec<TranscriptEntry> = Vec::new();
    for source in [SYSTEM, MIC] {
        let mut mine: Vec<&(MeetingSource, u64, u64, usize)> =
            utterances.iter().filter(|u| u.0 == source).collect();
        mine.sort_by_key(|u| u.1);
        let mut current: Option<(u64, u64)> = None;
        for u in mine {
            match current {
                Some((a, b)) if u.1 < b || (u.1 < b + 1_200 && rng.chance(15)) => {
                    current = Some((a, b.max(u.2)));
                }
                Some((a, b)) => {
                    entries.push(TranscriptEntry {
                        source,
                        start_ms: a,
                        end_ms: b,
                        text: String::new(),
                        voice: None,
                    });
                    current = Some((u.1, u.2));
                }
                None => current = Some((u.1, u.2)),
            }
        }
        if let Some((a, b)) = current {
            entries.push(TranscriptEntry {
                source,
                start_ms: a,
                end_ms: b,
                text: String::new(),
                voice: None,
            });
        }
    }
    entries.sort_by_key(|entry| (entry.start_ms, src(entry.source), entry.end_ms));
    for (index, entry) in entries.iter_mut().enumerate() {
        entry.text = format!("line {index} with some words here");
    }
    (
        State {
            file: SpeakerFile::default(),
            entries,
            deleted: Vec::new(),
        },
        Truth { utterances },
    )
}

/// One voice of a run: the people in it and their speech.
type Grouped = (Vec<usize>, Vec<(u64, u64)>);

/// How an engine draws its spans.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// One span per utterance, exactly.
    Exact,
    /// Spans reach past the speech on both sides.
    Padded,
    /// Utterances broken into short pieces with small gaps.
    Fragmented,
    /// A voice's utterances close together are one span.
    Coarse,
}

/// A run: each person's speech grouped into voices (split, merged with
/// other people's, sometimes cut mid-utterance, sometimes unheard), drawn
/// by one engine kind, with scores and embeddings; sometimes nothing, every
/// line two voices at once, or exactly the previous run again.
fn run(rng: &mut Rng, truth: &Truth, entries: &[TranscriptEntry], last: &Option<Step>) -> Step {
    if let Some(last) = last
        && rng.chance(15)
    {
        return last.clone();
    }
    let kind = match rng.below(4) {
        0 => Kind::Exact,
        1 => Kind::Padded,
        2 => Kind::Fragmented,
        _ => Kind::Coarse,
    };
    let engine = format!("engine-{kind:?}-{}", rng.below(2));
    let model = rng.chance(60).then(|| format!("model-{}", rng.below(2)));
    if rng.chance(6) {
        return Step::Run {
            engine,
            model,
            system: TrackAnalysisSpec::default(),
            microphone: TrackAnalysisSpec::default(),
        };
    }
    let all_overlap = rng.chance(3);
    let scored = rng.chance(60);
    let span_embeddings = model.is_some() && rng.chance(50);
    let evidence = rng.chance(30);
    let mut specs = [TrackAnalysisSpec::default(), TrackAnalysisSpec::default()];
    for (slot, source) in [SYSTEM, MIC].into_iter().enumerate() {
        // Each person's utterances, cut into 1-3 chunks of consecutive time
        // or at random; a chunk is (person, [(start, end)]).
        let mut by_person: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for (s, a, b, person) in &truth.utterances {
            if *s == source {
                by_person.entry(*person).or_default().push((*a, *b));
            }
        }
        let mut chunks: Vec<(usize, Vec<(u64, u64)>)> = Vec::new();
        for (person, mut pieces) in by_person {
            // Sometimes a voice change mid-utterance.
            if rng.chance(10) && !pieces.is_empty() {
                let index = rng.below(pieces.len());
                let (a, b) = pieces[index];
                if b > a + 1_000 {
                    let cut = rng.range(a + 300, b - 300);
                    pieces[index] = (a, cut);
                    pieces.insert(index + 1, (cut, b));
                }
            }
            if rng.chance(50) {
                rng.shuffle(&mut pieces);
            }
            let parts = 1 + rng.below(3.min(pieces.len()));
            let size = pieces.len().div_ceil(parts).max(1);
            for chunk in pieces.chunks(size) {
                chunks.push((person, chunk.to_vec()));
            }
        }
        let mut voices: Vec<Grouped> = Vec::new();
        for (person, pieces) in chunks {
            if rng.chance(5) {
                continue;
            }
            if !voices.is_empty() && rng.chance(25) {
                let index = rng.below(voices.len());
                voices[index].0.push(person);
                voices[index].1.extend(pieces);
            } else {
                voices.push((vec![person], pieces));
            }
        }
        let mut numbers: Vec<u32> = (1..=20).collect();
        rng.shuffle(&mut numbers);
        let embedding_of = |people: &[usize]| {
            let mut embedding = vec![0.0f32; 6];
            for person in people {
                embedding[*person % 6] += 1.0;
            }
            embedding
        };
        for ((people, pieces), number) in voices.iter().zip(&numbers) {
            let mut drawn: Vec<(u64, u64)> = Vec::new();
            let mut sorted = pieces.clone();
            sorted.sort();
            match kind {
                Kind::Exact => drawn = sorted,
                Kind::Padded => {
                    for (a, b) in sorted {
                        drawn.push((a.saturating_sub(rng.range(0, 400)), b + rng.range(0, 400)));
                    }
                }
                Kind::Fragmented => {
                    for (a, b) in sorted {
                        let mut at = a;
                        while at < b {
                            let end = (at + rng.range(400, 1_500)).min(b);
                            drawn.push((at, end));
                            at = end + rng.range(0, 200);
                        }
                    }
                }
                Kind::Coarse => {
                    for (a, b) in sorted {
                        match drawn.last_mut() {
                            Some(last) if a <= last.1 + 1_500 => last.1 = last.1.max(b),
                            _ => drawn.push((a, b)),
                        }
                    }
                }
            }
            for (a, b) in drawn {
                if b <= a {
                    continue;
                }
                let score = scored.then(|| {
                    if rng.chance(10) {
                        rng.range(15, 45) as f32 / 100.0
                    } else {
                        rng.range(60, 100) as f32 / 100.0
                    }
                });
                let embedding = span_embeddings.then(|| {
                    let mut vector = embedding_of(people);
                    vector[rng.below(6)] += rng.range(0, 30) as f32 / 100.0;
                    vector
                });
                specs[slot].spans.push(VoiceSpan {
                    start_ms: a,
                    end_ms: b,
                    voice: *number,
                    score,
                    embedding,
                });
            }
            if model.is_some() {
                specs[slot].voices.push(EngineVoice {
                    voice: *number,
                    embedding: Some(embedding_of(people)),
                });
            }
        }
        if all_overlap && !specs[slot].spans.is_empty() {
            // A second voice over everything.
            let extra = numbers[19];
            let copies: Vec<VoiceSpan> = specs[slot]
                .spans
                .iter()
                .map(|span| VoiceSpan {
                    voice: extra,
                    ..span.clone()
                })
                .collect();
            specs[slot].spans.extend(copies);
        }
        if evidence {
            // A voice that is one person's sounds like its clean speech; a
            // voice the engine made of several people does not (the naming
            // rules rest on the embedder for that).
            let mut pure: BTreeMap<u32, bool> = voices
                .iter()
                .zip(&numbers)
                .map(|((people, _), number)| {
                    (*number, people.iter().all(|person| *person == people[0]))
                })
                .collect();
            if all_overlap {
                pure.insert(numbers[19], false);
            }
            specs[slot].lines = line_answers(rng, entries, source, &specs[slot].spans, &pure);
        }
    }
    let [system, microphone] = specs;
    Step::Run {
        engine,
        model,
        system,
        microphone,
    }
}

/// The engine's answer for each line of `source` from `spans`, with the
/// naming rules' evidence: the voice holding at least 70 % of the line's
/// voiced time, its clean speech (no other voice talking), and how much
/// that sounds like the voice: mostly above the rules' 0.55 for a voice of
/// one person (`pure`), below it for a voice of several. Line fixes on such
/// a run vote, so two agreeing ones promote a voice.
fn line_answers(
    rng: &mut Rng,
    entries: &[TranscriptEntry],
    source: MeetingSource,
    spans: &[VoiceSpan],
    pure: &BTreeMap<u32, bool>,
) -> Vec<LineEvidence> {
    let mut by: BTreeMap<u32, Vec<Iv>> = BTreeMap::new();
    for span in spans {
        by.entry(span.voice)
            .or_default()
            .push(iv(source, span.start_ms, span.end_ms));
    }
    let mut out = Vec::new();
    for entry in entries.iter().filter(|entry| entry.source == source) {
        let line = [iv(source, entry.start_ms, entry.end_ms)];
        let breakdown: Vec<(u32, u64)> = by
            .iter()
            .map(|(voice, held)| (*voice, ms(&inter(held, &line))))
            .filter(|(_, held)| *held > 0)
            .collect();
        let total: u64 = breakdown.iter().map(|(_, held)| held).sum();
        let speaker = breakdown
            .iter()
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
            .filter(|(_, held)| *held as f32 >= 0.7 * total as f32)
            .map(|(voice, _)| *voice);
        let clean = speaker.map(|voice| {
            let others: Vec<Iv> = by
                .iter()
                .filter(|(other, _)| **other != voice)
                .flat_map(|(_, held)| held.iter().copied())
                .collect();
            ms(&minus(&inter(&by[&voice], &line), &others))
        });
        out.push(LineEvidence {
            start_ms: entry.start_ms,
            end_ms: entry.end_ms,
            speaker,
            reason: match (speaker, total) {
                (Some(_), _) => None,
                (None, 0) => Some("no_speech".into()),
                _ => Some("ambiguous".into()),
            },
            breakdown_ms: breakdown,
            speech_ms: total,
            clean_ms: clean,
            cosine: clean.and(speaker).map(|voice| {
                let sounds_like = pure.get(&voice) == Some(&true) && rng.chance(90);
                if sounds_like {
                    rng.range(56, 96) as f32 / 100.0
                } else {
                    rng.range(20, 55) as f32 / 100.0
                }
            }),
        });
    }
    out
}

fn transcript_change(rng: &mut Rng, state: &State) -> Option<Change> {
    let entry = rng.pick(&state.entries)?;
    let key = TranscriptEntryKey::of(entry);
    Some(match rng.below(7) {
        0 => Change::Split(key, rng.range(150, 850)),
        1 => Change::Join(key),
        2 => Change::Extend(key, rng.range(0, 2_500), rng.range(0, 1_500)),
        3 => Change::Shift(key, rng.range(100, 900)),
        4 => Change::Delete(key),
        5 => Change::Return(rng.below(4)),
        _ => Change::Rewrite(key, rng.range(1, 99)),
    })
}

/// The people a set of lines really holds.
fn people_in(
    truth: &Truth,
    entries: &[TranscriptEntry],
    keys: &[TranscriptEntryKey],
) -> BTreeSet<usize> {
    entries
        .iter()
        .filter(|entry| keys.contains(&TranscriptEntryKey::of(entry)))
        .flat_map(|entry| truth.people(entry.source, entry.start_ms, entry.end_ms))
        .collect()
}

fn lines_shown_as(view: &View, id: u32) -> Vec<TranscriptEntryKey> {
    view.labels
        .iter()
        .filter(|(key, _)| shown_ids(view, key) == vec![id])
        .map(|(key, _)| *key)
        .collect()
}

/// The one person whose speech everything shown as speaker `id` is (its
/// lines, and the run's spans of its voices outside lines given elsewhere):
/// what a person who listened would find. Hidden truth decides only
/// whether a truthful person acts; what they act on is what is shown.
fn pure(state: &State, shown: &View, truth: &Truth, id: u32) -> Option<usize> {
    let root = |id: u32| view_root(&state.file, id);
    let mut people = people_in(truth, &state.entries, &lines_shown_as(shown, id));
    let elsewhere: Vec<Iv> = given_lines(&state.file)
        .into_iter()
        .filter(|(_, speaker)| root(*speaker) != root(id))
        .map(|(line, _)| iv(line.source, line.start_ms, line.end_ms))
        .collect();
    for (speaker, stretch) in run_spans(&state.file) {
        if root(speaker) != root(id) {
            continue;
        }
        for piece in minus(&[stretch], &elsewhere) {
            let source = if piece.source == 0 { SYSTEM } else { MIC };
            people.extend(truth.people(source, piece.a, piece.b));
        }
    }
    (people.len() == 1).then(|| *people.first().unwrap())
}

/// The latest run's spans, by speaker, as stored.
fn run_spans(file: &SpeakerFile) -> Vec<(u32, Iv)> {
    file.analysis
        .iter()
        .flat_map(|analysis| &analysis.spans)
        .map(|span| (span.speaker, iv(span.source, span.start_ms, span.end_ms)))
        .collect()
}

/// The person a speaker really is, when everything vouched for as theirs
/// is one person's.
fn person_of(state: &State, truth: &Truth, speaker: u32) -> Option<usize> {
    let root = |id: u32| view_root(&state.file, id);
    let mut people = BTreeSet::new();
    for correction in &state.file.corrections {
        for vouch in &correction.heard {
            if root(vouch.speaker) == root(speaker) {
                for stretch in &vouch.stretches {
                    people.extend(truth.people(stretch.source, stretch.start_ms, stretch.end_ms));
                }
            }
        }
    }
    (people.len() == 1).then(|| *people.first().unwrap())
}

/// Whether the audio a question asks about is truly its person's.
fn question_is_true(state: &State, truth: &Truth, question: u64, person: usize) -> Option<bool> {
    let asked = state.file.questions.iter().find(|q| q.id == question)?;
    Some(asked.stretches.iter().all(|stretch| {
        truth
            .people(stretch.source, stretch.start_ms, stretch.end_ms)
            .iter()
            .all(|p| *p == person)
    }))
}

/// A correction a person would make now. Truthful people only name a voice
/// all of whose speech is one person's, give lines to that person, say two
/// speakers are one only when they are, and answer questions truly;
/// careless ones act at random.
fn correction(rng: &mut Rng, state: &State, truth: &Truth, truthful: bool) -> Option<Fix> {
    let shown = view(state);
    let voices = &shown.voices;
    let rows: Vec<_> = voices.speakers().to_vec();
    match rng.below(100) {
        0..=21 => {
            let row = rng.pick(&rows)?;
            let name = if truthful {
                name_of(pure(state, &shown, truth, row.id)?)
            } else {
                name_of(rng.below(5))
            };
            Some(Fix::Rename {
                speaker: row.id,
                name,
                remember: false,
            })
        }
        22..=41 => {
            let entry = rng.pick(&state.entries)?;
            let key = TranscriptEntryKey::of(entry);
            let person = truth.one(entry.source, entry.start_ms, entry.end_ms);
            let to = if truthful {
                let person = person?;
                rows.iter()
                    .find(|row| row.name.as_deref() == Some(name_of(person).as_str()))
                    .map_or(Target::New, |row| Target::Speaker(row.id))
            } else if rng.chance(30) || rows.is_empty() {
                Target::New
            } else {
                Target::Speaker(rng.pick(&rows)?.id)
            };
            Some(Fix::Assign {
                lines: vec![key],
                to,
            })
        }
        42..=51 => {
            let (a, b) = (rng.pick(&rows)?, rng.pick(&rows)?);
            if truthful {
                let (x, y) = (
                    pure(state, &shown, truth, a.id)?,
                    pure(state, &shown, truth, b.id)?,
                );
                if x != y {
                    return None;
                }
            }
            Some(Fix::Merge {
                from: a.id,
                into: b.id,
            })
        }
        52..=57 => {
            let row = rng.pick(&rows)?;
            let lines = lines_shown_as(&shown, row.id);
            let chosen: Vec<TranscriptEntryKey> = if truthful {
                let first = truth.one(lines.first()?.source, lines[0].start_ms, lines[0].end_ms)?;
                lines
                    .iter()
                    .filter(|key| truth.one(key.source, key.start_ms, key.end_ms) != Some(first))
                    .copied()
                    .collect()
            } else {
                lines.iter().filter(|_| rng.chance(50)).copied().collect()
            };
            Some(Fix::Split {
                speaker: row.id,
                lines: chosen,
            })
        }
        58..=61 => {
            let row = rng.pick(&rows)?;
            if truthful && pure(state, &shown, truth, row.id) != Some(0) {
                return None;
            }
            Some(Fix::Me {
                speaker: if rng.chance(85) { Some(row.id) } else { None },
            })
        }
        62..=65 => {
            let row = rows.iter().find(|row| row.name.is_some())?;
            Some(Fix::ClearName { speaker: row.id })
        }
        66..=83 => {
            let item = rng.pick(&voices.review)?.clone();
            let yes = if truthful {
                truthful_answer(state, &shown, truth, item.question)?
            } else {
                rng.chance(50)
            };
            Some(Fix::Answer {
                question: item.question,
                yes,
            })
        }
        84..=89 => {
            let orphan = rng.pick(&voices.orphans)?.clone();
            let lines = if rng.chance(70) {
                orphan.now.clone()
            } else {
                Vec::new()
            };
            Some(Fix::Settle {
                line: orphan.line,
                lines,
            })
        }
        90..=92 => {
            let questions: Vec<u64> = voices.review.iter().map(|item| item.question).collect();
            if questions.is_empty() {
                return None;
            }
            Some(Fix::Resolve { questions })
        }
        _ => Some(Fix::Undo),
    }
}

/// What a truthful person answers to an open question: whether the audio
/// the question presents (its own stretches, as the generation that raised
/// it heard them) is that person's. Never what the card does not show, such
/// as the other lines of the voice the latest run has there now.
fn truthful_answer(state: &State, shown: &View, truth: &Truth, question: u64) -> Option<bool> {
    let item = shown
        .voices
        .review
        .iter()
        .find(|item| item.question == question)?;
    let person = person_of(state, truth, item.speaker)?;
    question_is_true(state, truth, question, person)
}

/// Whether a truthful person would make `fix` now. Generation only makes
/// such fixes; replay (while shrinking) skips the ones that no longer are.
fn truthful_now(state: &State, truth: &Truth, fix: &Fix) -> bool {
    let shown = view(state);
    let person = |name: &str| name.strip_prefix('P').and_then(|n| n.parse::<usize>().ok());
    match fix {
        Fix::Rename { speaker, name, .. } => {
            pure(state, &shown, truth, *speaker).is_some()
                && pure(state, &shown, truth, *speaker) == person(name)
        }
        Fix::Merge { from, into } => {
            let (a, b) = (
                pure(state, &shown, truth, *from),
                pure(state, &shown, truth, *into),
            );
            a.is_some() && a == b
        }
        Fix::Me { speaker: Some(id) } => pure(state, &shown, truth, *id) == Some(0),
        Fix::Assign {
            lines,
            to: Target::Speaker(id),
        } => {
            let people = people_in(truth, &state.entries, lines);
            let named = shown.voices.speakers().iter().find(|row| row.id == *id);
            people.len() == 1
                && named.and_then(|row| row.name.as_deref()).and_then(person)
                    == people.first().copied()
        }
        Fix::Assign {
            lines,
            to: Target::New,
        } => people_in(truth, &state.entries, lines).len() == 1,
        Fix::Answer { question, yes } => {
            if !shown
                .voices
                .review
                .iter()
                .any(|item| item.question == *question)
            {
                return true;
            }
            truthful_answer(state, &shown, truth, *question) == Some(*yes)
        }
        // Giving the lines there now to the orphan's speaker only when they
        // are that person's (letting go is always truthful).
        Fix::Settle { line, lines } => {
            if lines.is_empty() {
                return true;
            }
            let Some(orphan) = shown
                .voices
                .orphans
                .iter()
                .find(|orphan| orphan.line == *line)
            else {
                return true;
            };
            let people = people_in(truth, &state.entries, lines);
            let named = shown
                .voices
                .speakers()
                .iter()
                .find(|row| row.id == orphan.speaker);
            people.len() == 1
                && named.and_then(|row| row.name.as_deref()).and_then(person)
                    == people.first().copied()
        }
        _ => true,
    }
}

// ---------------------------------------------------------------------------
// The oracle: the stored log replayed independently.

/// The root a speaker id reads as after the stored merges (and yes answers
/// with a voice), replayed here independently of the projection.
fn view_root(file: &SpeakerFile, id: u32) -> u32 {
    let merged = merges_until(file, file.corrections.len());
    root_in(&merged, id)
}

fn root_in(merged: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut guard = 0;
    while let Some(next) = merged.get(&id) {
        id = *next;
        guard += 1;
        if guard > 10_000 {
            break;
        }
    }
    id
}

/// The merges of the first `count` corrections.
fn merges_until(file: &SpeakerFile, count: usize) -> HashMap<u32, u32> {
    let mut merged: HashMap<u32, u32> = HashMap::new();
    for correction in file.corrections.iter().take(count) {
        let pair = match &correction.op {
            Op::Merge { from, into, .. } => Some((*from, *into)),
            Op::Answer {
                question,
                yes: true,
                candidate: Some(candidate),
            } => file
                .questions
                .iter()
                .find(|q| q.id == *question)
                .map(|q| (*candidate, q.speaker)),
            _ => None,
        };
        if let Some((from, into)) = pair {
            let (from, into) = (root_in(&merged, from), root_in(&merged, into));
            if from != into {
                merged.insert(from, into);
            }
        }
    }
    merged
}

/// Lines given to someone (Assign and Settle, latest wins; a settled line
/// is no longer given).
fn given_lines(file: &SpeakerFile) -> Vec<(LineRef, u32)> {
    let mut given: Vec<(LineRef, u32)> = Vec::new();
    for correction in &file.corrections {
        match &correction.op {
            Op::Assign { lines, speaker, .. } => {
                for line in lines {
                    given.retain(|(other, _)| other != line);
                    given.push((line.clone(), *speaker));
                }
            }
            Op::Settle {
                line,
                lines,
                speaker,
                ..
            } => {
                given.retain(|(other, _)| other != line);
                for line in lines {
                    given.retain(|(other, _)| other != line);
                    given.push((line.clone(), *speaker));
                }
            }
            _ => {}
        }
    }
    given
}

/// The speakers anything the person did still refers to.
fn touched(file: &SpeakerFile) -> BTreeSet<u32> {
    let mut touched = BTreeSet::new();
    for correction in &file.corrections {
        match &correction.op {
            Op::Name { speaker, .. } | Op::Assign { speaker, .. } => {
                touched.insert(*speaker);
            }
            Op::Merge { from, into, .. } => touched.extend([*from, *into]),
            Op::Me { speaker } => touched.extend(*speaker),
            Op::Answer { candidate, .. } => touched.extend(*candidate),
            Op::Settle { .. } | Op::Resolve { .. } => {}
        }
    }
    touched
}

/// Every person the log confirmed (by root).
fn confirmed_roots(file: &SpeakerFile) -> BTreeSet<u32> {
    touched(file)
        .into_iter()
        .map(|id| view_root(file, id))
        .collect()
}

/// Questions the log leaves open: never answered (nor settled by a merge),
/// about someone still confirmed.
fn oracle_open(file: &SpeakerFile) -> BTreeSet<u64> {
    let mut closed = BTreeSet::new();
    for correction in &file.corrections {
        match &correction.op {
            Op::Answer { question, .. } => {
                closed.insert(*question);
            }
            Op::Merge { answers, .. } => closed.extend(answers.iter().copied()),
            Op::Resolve { questions } => closed.extend(questions.iter().copied()),
            _ => {}
        }
    }
    let confirmed = confirmed_roots(file);
    file.questions
        .iter()
        .filter(|q| !closed.contains(&q.id) && confirmed.contains(&view_root(file, q.speaker)))
        .map(|q| q.id)
        .collect()
}

/// Each person's confirmed evidence: every vouch, a yes to a question
/// without a voice, minus the audio of every question answered no (taken
/// from that person as they were then), by final root.
fn oracle_evidence(file: &SpeakerFile) -> BTreeMap<u32, Vec<Iv>> {
    let mut by_id: BTreeMap<u32, Vec<Iv>> = BTreeMap::new();
    let stretches = |list: &[store::Stretch]| -> Vec<Iv> {
        list.iter()
            .map(|s| iv(s.source, s.start_ms, s.end_ms))
            .collect()
    };
    let in_force = oracle_promotions(file);
    for (index, correction) in file.corrections.iter().enumerate() {
        let promotion = matches!(
            correction.op,
            Op::Assign {
                promote: Some(_),
                ..
            }
        );
        for (at, vouch) in correction.heard.iter().enumerate() {
            // A promotion's vouch (the last) counts only while in force.
            if promotion && at + 1 == correction.heard.len() && !in_force.contains_key(&index) {
                continue;
            }
            let held = by_id.entry(vouch.speaker).or_default();
            *held = plus(held, &stretches(&vouch.stretches));
        }
        if let Op::Answer {
            question,
            yes,
            candidate,
        } = &correction.op
            && let Some(asked) = file.questions.iter().find(|q| q.id == *question)
        {
            if *yes {
                // The answer's own vouch (in `heard`, counted above, and
                // bounded by check 11); a speakers-core-4 answer without a
                // voice stored none and means the question's stretches.
                let own = correction.heard.iter().any(|vouch| {
                    vouch.speaker == asked.speaker || Some(vouch.speaker) == *candidate
                });
                if !own {
                    let held = by_id.entry(asked.speaker).or_default();
                    *held = plus(held, &stretches(&asked.stretches));
                }
            } else {
                let merged = merges_until(file, index);
                let root = root_in(&merged, asked.speaker);
                for (id, held) in by_id.iter_mut() {
                    if root_in(&merged, *id) == root {
                        *held = minus(held, &stretches(&asked.stretches));
                    }
                }
            }
        }
    }
    let mut by_root: BTreeMap<u32, Vec<Iv>> = BTreeMap::new();
    for (id, held) in by_id {
        let joined = by_root.entry(view_root(file, id)).or_default();
        *joined = plus(joined, &held);
    }
    by_root.retain(|_, held| !held.is_empty());
    by_root
}

/// The naming rules' vote of a line fix on `line` (V1-V3), recomputed here
/// from the stored line: its dominant voice (at least 60 % of its voiced
/// time), when no second voice holds 0.2 s, its clean speech is at least a
/// second and sounds like that voice (cosine at least 0.55).
fn oracle_vote(file: &SpeakerFile, line: &LineRef) -> Option<u32> {
    let found = file
        .analysis
        .as_ref()?
        .lines
        .iter()
        .find(|analyzed| analyzed.line == *line)?;
    let voiced = found.voiced_ms? as f32;
    let seconds: Vec<(u32, f32)> = found
        .scores
        .iter()
        .map(|score| (score.speaker, score.share * voiced))
        .collect();
    let total: f32 = seconds.iter().map(|(_, ms)| ms).sum();
    let (voice, most) =
        seconds
            .iter()
            .copied()
            .fold(None, |best: Option<(u32, f32)>, x| match best {
                Some(b) if b.1 > x.1 || (b.1 == x.1 && b.0 < x.0) => Some(b),
                _ => Some(x),
            })?;
    let second = seconds.iter().filter(|(_, ms)| *ms >= 200.0).count() > 1;
    (total > 0.0
        && most / total >= 0.6
        && !second
        && found.clean_ms.unwrap_or(0) >= 1_000
        && found.cosine.is_some_and(|cos| cos >= 0.55))
    .then_some(voice)
}

/// Each given line's vote as recorded with the fix that gave it (the
/// generation it was made against, the voice), latest wins; a settled line
/// and the lines settled onto have none. Check 13 holds every recorded vote
/// to the oracle's own rule when it is written.
fn recorded_votes(file: &SpeakerFile) -> Vec<(LineRef, Option<String>, u32)> {
    let mut votes: Vec<(LineRef, Option<String>, u32)> = Vec::new();
    for correction in &file.corrections {
        match &correction.op {
            Op::Assign {
                lines, votes: cast, ..
            } => {
                for (index, line) in lines.iter().enumerate() {
                    votes.retain(|(other, _, _)| other != line);
                    if let Some(Some(voice)) = cast.get(index) {
                        votes.push((line.clone(), correction.against.clone(), *voice));
                    }
                }
            }
            Op::Settle { line, lines, .. } => {
                votes.retain(|(other, _, _)| other != line && !lines.contains(other));
            }
            _ => {}
        }
    }
    votes
}

/// The promotions in force, by correction index, with the person and the
/// voice they named: a promotion rests on line fixes only, so it holds while
/// each of its lines is still given to that person and no line given to
/// another person voted for that voice (in the same generation).
fn oracle_promotions(file: &SpeakerFile) -> BTreeMap<usize, (u32, u32)> {
    let given = given_lines(file);
    let votes = recorded_votes(file);
    let root = |id: u32| view_root(file, id);
    let given_to = |line: &LineRef| {
        given
            .iter()
            .find(|(other, _)| other == line)
            .map(|(_, to)| root(*to))
    };
    let mut out = BTreeMap::new();
    for (index, correction) in file.corrections.iter().enumerate() {
        let Op::Assign {
            speaker,
            promote: Some(promotion),
            ..
        } = &correction.op
        else {
            continue;
        };
        let person = root(*speaker);
        let supported = promotion
            .lines
            .iter()
            .all(|line| given_to(line) == Some(person));
        let opposed = votes.iter().any(|(line, generation, voice)| {
            *generation == promotion.generation
                && *voice == promotion.voice
                && given_to(line).is_some_and(|to| to != person)
        });
        if supported && !opposed {
            out.insert(index, (*speaker, promotion.voice));
        }
    }
    out
}

fn overlaps_iv(stretch: &store::Stretch, piece: &Iv) -> bool {
    src(stretch.source) == piece.source && stretch.start_ms < piece.b && piece.a < stretch.end_ms
}

/// The speech of meeting speaker `voice` in the latest run.
fn voice_speech_of(file: &SpeakerFile, voice: u32) -> Vec<Iv> {
    run_spans(file)
        .into_iter()
        .filter(|(id, _)| *id == voice)
        .map(|(_, stretch)| stretch)
        .collect()
}

/// What a step is checked against.
struct Before<'a> {
    state: &'a State,
    view: &'a View,
    previous_correction: Option<&'a View>,
}

/// Every id the file uses.
fn ids(file: &SpeakerFile) -> BTreeSet<u32> {
    let mut ids = BTreeSet::new();
    if let Some(analysis) = &file.analysis {
        ids.extend(analysis.speakers.iter().map(|speaker| speaker.id));
    }
    for correction in &file.corrections {
        match &correction.op {
            Op::Name { speaker, .. } | Op::Assign { speaker, .. } | Op::Settle { speaker, .. } => {
                ids.insert(*speaker);
            }
            Op::Merge { from, into, .. } => {
                ids.extend([*from, *into]);
            }
            Op::Me { speaker } => ids.extend(*speaker),
            Op::Answer { candidate, .. } => ids.extend(*candidate),
            Op::Resolve { .. } => {}
        }
        ids.extend(correction.heard.iter().map(|vouch| vouch.speaker));
    }
    ids.extend(file.questions.iter().map(|question| question.speaker));
    ids
}

/// Checks every invariant after step `index`.
fn check(
    index: usize,
    step: &Step,
    accepted: bool,
    before: Before,
    state: &State,
    (truth, truthful): (&Truth, bool),
) -> Result<View, String> {
    let Before {
        state: before,
        view: before_view,
        previous_correction,
    } = before;
    let fail = |what: String| Err(format!("step {index}: {what}"));
    // 1. Readable, identical.
    let bytes = serde_json::to_vec(&state.file).unwrap();
    match store::parse(&bytes) {
        Loaded::Ready(read) if read == state.file => {}
        Loaded::Ready(read) => {
            return fail(format!("the file reads back different: {read:?}"));
        }
        other => return fail(format!("the file is not readable: {other:?}")),
    }
    let shown = view(state);
    let voices = &shown.voices;
    let root = |id: u32| view_root(&state.file, id);

    // 2. Given lines show their speaker, or are orphans.
    let given = given_lines(&state.file);
    let current: HashSet<LineRef> = state.entries.iter().map(LineRef::of).collect();
    let mut ever_given: Vec<LineRef> = Vec::new();
    let mut settled: HashSet<LineRef> = HashSet::new();
    for correction in &state.file.corrections {
        match &correction.op {
            Op::Assign { lines, .. } => {
                for line in lines {
                    ever_given.push(line.clone());
                    settled.remove(line);
                }
            }
            Op::Settle { line, lines, .. } => {
                settled.insert(line.clone());
                for line in lines {
                    ever_given.push(line.clone());
                    settled.remove(line);
                }
            }
            _ => {}
        }
    }
    for (line, speaker) in &given {
        if current.contains(line) {
            let found = voices.attribution_at(line.key());
            if found.map(|found| (found.voice, found.provenance))
                != Some((Voice::Speaker(root(*speaker)), Provenance::User))
            {
                return fail(format!(
                    "line {line:?} was given to {speaker} but shows {found:?}"
                ));
            }
        }
    }
    for line in &ever_given {
        if !current.contains(line)
            && !settled.contains(line)
            && !voices.orphans.iter().any(|orphan| orphan.line == *line)
        {
            return fail(format!(
                "line {line:?} given to someone vanished without an orphan"
            ));
        }
    }
    let given_now: HashMap<TranscriptEntryKey, u32> = given
        .iter()
        .filter(|(line, _)| current.contains(line))
        .map(|(line, speaker)| (line.key(), *speaker))
        .collect();

    // The oracle's evidence and the run's speech.
    let evidence = oracle_evidence(&state.file);
    let confirmed = confirmed_roots(&state.file);
    let speech: Vec<Iv> = norm(run_spans(&state.file).into_iter().map(|(_, s)| s).collect());
    let open = oracle_open(&state.file);

    // 9. Every open question is visible.
    let visible: BTreeSet<u64> = voices.review.iter().map(|item| item.question).collect();
    if open != visible {
        return fail(format!(
            "open questions {open:?} but the pane shows {visible:?}"
        ));
    }

    // Each voice of the latest run, by the person it reads as.
    let mut voice_speech: BTreeMap<u32, Vec<Iv>> = BTreeMap::new();
    for (speaker, stretch) in run_spans(&state.file) {
        voice_speech.entry(root(speaker)).or_default().push(stretch);
    }

    // 3. Authority.
    for (key, label) in &shown.labels {
        let (ids, sole) = display_of(&shown, key);
        let line = line_iv(key);
        let in_line = inter(&speech, &[line]);
        let user = voices
            .attribution_at(*key)
            .is_some_and(|found| found.provenance == Provenance::User);
        for id in &ids {
            let person = root(*id);
            if !confirmed.contains(&person) {
                continue;
            }
            if user && given_now.get(key).map(|given| root(*given)) == Some(person) {
                continue;
            }
            let held = evidence.get(&person).map_or(&[][..], Vec::as_slice);
            if ms(&inter(held, &[line])) == 0 {
                return fail(format!(
                    "{label} shown on {key:?} with no confirmed evidence there (open questions {open:?})"
                ));
            }
            let uncovered = minus(&in_line, held);
            if sole && ms(&uncovered) > 0 {
                return fail(format!(
                    "{label} shown on {key:?}, but {} ms of the speech heard there is not theirs by anything the person confirmed: {uncovered:?}",
                    ms(&uncovered)
                ));
            }
            if sole {
                // Named coverage against each concurrent voice separately:
                // two voices at once are not one person alone.
                for (other, own) in &voice_speech {
                    if *other == person {
                        continue;
                    }
                    let rest: Vec<Iv> = voice_speech
                        .iter()
                        .filter(|(id, _)| *id != other)
                        .flat_map(|(_, held)| held.iter().copied())
                        .collect();
                    let over = ms(&inter(&inter(own, &[line]), &rest));
                    if over >= 400 {
                        return fail(format!(
                            "{label} shown alone on {key:?}, but voice {other} is talking over another voice there for {over} ms"
                        ));
                    }
                }
                for (other, other_held) in &evidence {
                    if *other != person
                        && confirmed.contains(other)
                        && ms(&inter(other_held, &[line])) > 0
                    {
                        return fail(format!(
                            "{label} shown alone on {key:?}, which also holds speech confirmed as speaker {other}"
                        ));
                    }
                }
            }
            if truthful
                && !user
                && let Some(name) = voices.speaker(person).and_then(|row| row.name.clone())
                && let Some(p) = name.strip_prefix('P').and_then(|n| n.parse::<usize>().ok())
                && !truth
                    .people(key.source, key.start_ms, key.end_ms)
                    .is_empty()
                && !truth
                    .people(key.source, key.start_ms, key.end_ms)
                    .contains(&p)
            {
                return fail(format!(
                    "{name} shown on {key:?}, which {name} did not speak in ({:?})",
                    truth.people(key.source, key.start_ms, key.end_ms)
                ));
            }
        }
    }

    // 8. Conservation of confirmed speech.
    for (key, label) in &shown.labels {
        if given_now.contains_key(key) {
            continue;
        }
        let line = line_iv(key);
        let shown_people: BTreeSet<u32> = shown_ids(&shown, key).into_iter().map(root).collect();
        for (person, held) in &evidence {
            if !confirmed.contains(person) {
                continue;
            }
            let here = inter(held, &[line]);
            if ms(&here) == 0 || shown_people.contains(person) {
                continue;
            }
            let asked = state.file.questions.iter().any(|q| {
                open.contains(&q.id)
                    && root(q.speaker) == *person
                    && here
                        .iter()
                        .any(|piece| q.stretches.iter().any(|s| overlaps_iv(s, piece)))
            });
            if !asked {
                return fail(format!(
                    "speech confirmed as speaker {person} in {key:?} ({here:?}) now shows {label} with no question about it"
                ));
            }
        }
    }

    // 10. Confirmed speech in a line the latest run gave no voice (silent,
    // unclear, overlapping) is asked about ("is it still them?"), unless it
    // was already asked, answered or resolved: right after the run.
    if let (Step::Run { .. }, true) = (step, accepted) {
        let decided: HashMap<&LineRef, bool> = state
            .file
            .analysis
            .iter()
            .flat_map(|analysis| &analysis.lines)
            .map(|line| {
                (
                    &line.line,
                    matches!(line.decision, store::Decision::Speaker { .. }),
                )
            })
            .collect();
        for entry in &state.entries {
            let line = LineRef::of(entry);
            if given.iter().any(|(other, _)| *other == line) || decided.get(&line) == Some(&true) {
                continue;
            }
            let piece = iv(
                entry.source,
                entry.start_ms,
                entry.end_ms.max(entry.start_ms + 1),
            );
            for (person, held) in &evidence {
                let here = inter(held, &[piece]);
                if ms(&here) == 0 || !confirmed.contains(person) {
                    continue;
                }
                let asked = state.file.questions.iter().any(|q| {
                    q.kind == store::QuestionKind::Unheard
                        && root(q.speaker) == *person
                        && ms(&minus(
                            &here,
                            &q.stretches
                                .iter()
                                .map(|s| iv(s.source, s.start_ms, s.end_ms))
                                .collect::<Vec<_>>(),
                        )) == 0
                });
                if !asked {
                    return fail(format!(
                        "speech confirmed as speaker {person} in {:?} ({here:?}) has no voice in the latest run and no Unheard question about it",
                        LineRef::of(entry).key()
                    ));
                }
            }
        }
    }

    // 11. A yes vouches at most for what its question presented: the
    // question's own stretches (as the generation that raised it heard
    // them), besides what the person had already confirmed or been given.
    // Derived from the question as displayed, never from what the
    // production code wrote.
    if let (
        Step::Fix(Fix::Answer {
            question,
            yes: true,
        }),
        true,
    ) = (step, accepted)
        && let Some(asked) = before.file.questions.iter().find(|q| q.id == *question)
        && before_view
            .voices
            .review
            .iter()
            .any(|item| item.question == *question)
    {
        let before_root = |id: u32| view_root(&before.file, id);
        let person = before_root(asked.speaker);
        let presented: Vec<Iv> = asked
            .stretches
            .iter()
            .map(|s| iv(s.source, s.start_ms, s.end_ms))
            .collect();
        let mut bound = presented.clone();
        for (line, to) in given_lines(&before.file) {
            if before_root(to) == person {
                bound.push(iv(line.source, line.start_ms, line.end_ms));
            }
        }
        let had = oracle_evidence(&before.file)
            .remove(&person)
            .unwrap_or_default();
        let now = evidence
            .get(&root(asked.speaker))
            .cloned()
            .unwrap_or_default();
        let beyond = minus(&minus(&now, &had), &bound);
        if ms(&beyond) > 0 {
            return fail(format!(
                "a yes to question {question} vouched for {beyond:?}, beyond what its question presented ({presented:?})"
            ));
        }
        // The voice the card named, where it holds speech the question did
        // not present (nor anything the person had): it does not join the
        // person, and that rest is asked about again.
        if let Some((candidate, _)) = before_view
            .voices
            .review
            .iter()
            .find(|item| item.question == *question)
            .and_then(|item| item.candidate.clone())
        {
            let spoken: Vec<Iv> = run_spans(&before.file)
                .into_iter()
                .filter(|(id, _)| before_root(*id) == candidate)
                .map(|(_, stretch)| stretch)
                .collect();
            let rest = minus(&minus(&spoken, &bound), &had);
            if ms(&rest) >= 1_000 {
                if candidate != person && root(candidate) == root(asked.speaker) {
                    return fail(format!(
                        "a yes to question {question} joined voice {candidate} to the person, though it holds {rest:?} the question did not present"
                    ));
                }
                let asked_again = state.file.questions.iter().any(|q| {
                    root(q.speaker) == root(asked.speaker)
                        && q.stretches
                            .iter()
                            .any(|s| rest.iter().any(|piece| overlaps_iv(s, piece)))
                });
                if !asked_again {
                    return fail(format!(
                        "a yes to question {question} left {rest:?} of its voice unpresented and never asked about again"
                    ));
                }
            }
        }
    }

    // 12. A promotion a correction or a run withdraws (its line fixes no
    // longer agree) leaves a question about that voice.
    if accepted && !matches!(step, Step::Fix(Fix::Undo) | Step::Transcript(_)) {
        let after = oracle_promotions(&state.file);
        for (index, (speaker, voice)) in oracle_promotions(&before.file) {
            if after.contains_key(&index) || index >= state.file.corrections.len() {
                continue;
            }
            // That voice: its speech under the same id, and what the
            // promotion vouched for (after a run renumbers voices).
            let mut voice_now = voice_speech_of(&state.file, voice);
            let speech = ms(&voice_now);
            voice_now.extend(
                state.file.corrections[index]
                    .heard
                    .last()
                    .iter()
                    .flat_map(|vouch| &vouch.stretches)
                    .map(|s| iv(s.source, s.start_ms, s.end_ms)),
            );
            // Asked now, or asked before (open, refused or resolved).
            let asked = state.file.questions.iter().any(|q| {
                root(q.speaker) == root(speaker)
                    && q.stretches
                        .iter()
                        .any(|s| voice_now.iter().any(|piece| overlaps_iv(s, piece)))
            });
            if !asked && speech >= 1_000 {
                return fail(format!(
                    "the promotion of correction {index} (voice {voice} as speaker {speaker}) was withdrawn with no question about that voice"
                ));
            }
        }
    }

    // 13. The vote recorded with a line fix is the naming rules' vote of
    // that line on the analysis it was made over (the oracle's own rule).
    if let (Step::Fix(Fix::Assign { .. } | Fix::Split { .. }), true) = (step, accepted)
        && let Some(Op::Assign { lines, votes, .. }) = state
            .file
            .corrections
            .last()
            .map(|correction| &correction.op)
    {
        let expected: Vec<Option<u32>> = lines
            .iter()
            .map(|line| oracle_vote(&before.file, line))
            .collect();
        let expected = if expected.iter().all(Option::is_none) {
            Vec::new()
        } else {
            expected
        };
        if *votes != expected {
            return fail(format!(
                "a line fix recorded votes {votes:?}, but its lines vote {expected:?}"
            ));
        }
    }

    // 4. Undo right after a correction restores the view exactly.
    if let (Step::Fix(Fix::Undo), true, Some(expected)) = (step, accepted, previous_correction)
        && shown != *expected
    {
        return fail(format!(
            "Undo did not restore the view:\nexpected {:?}\ngot {:?}",
            expected.labels, shown.labels
        ));
    }

    // 5. Ids never reused.
    let (old_ids, new_ids) = (ids(&before.file), ids(&state.file));
    for id in new_ids.difference(&old_ids) {
        if *id < before.file.next_speaker {
            return fail(format!("speaker id {id} was handed out again"));
        }
    }
    let old_questions: BTreeSet<u64> = before.file.questions.iter().map(|q| q.id).collect();
    for question in &state.file.questions {
        if !old_questions.contains(&question.id) && question.id < before.file.next_question {
            return fail(format!("question id {} was handed out again", question.id));
        }
    }
    if state.file.next_speaker < before.file.next_speaker
        || state.file.next_question < before.file.next_question
    {
        return fail("a high-water mark went down".into());
    }

    // 6. Open questions only go when answered or their subject is gone.
    let open_after: BTreeSet<u64> = voices.review.iter().map(|item| item.question).collect();
    let still_touched: BTreeSet<u32> = touched(&state.file).into_iter().map(root).collect();
    let closed_by_log = |id: u64| {
        state
            .file
            .corrections
            .iter()
            .any(|correction| match &correction.op {
                Op::Answer { question, .. } => *question == id,
                Op::Merge { answers, .. } => answers.contains(&id),
                Op::Resolve { questions } => questions.contains(&id),
                _ => false,
            })
    };
    for item in &before_view.voices.review {
        if open_after.contains(&item.question) || closed_by_log(item.question) {
            continue;
        }
        let stored = state
            .file
            .questions
            .iter()
            .find(|question| question.id == item.question)
            .map_or(item.speaker, |question| question.speaker);
        let undo = matches!(step, Step::Fix(Fix::Undo));
        let subject_gone = undo && !still_touched.contains(&root(stored));
        // A question the undone correction raised goes with it.
        let raised_by_undone = undo
            && before
                .file
                .corrections
                .last()
                .is_some_and(|undone| undone.raised.contains(&item.question));
        if !subject_gone && !raised_by_undone {
            return fail(format!(
                "question {} about {} disappeared unanswered",
                item.question, item.speaker
            ));
        }
    }
    Ok(shown)
}

/// Runs `steps` from a fresh `start`; the first failure, if any.
fn replay(start: &State, steps: &[Step], truth: &Truth, truthful: bool) -> Result<State, String> {
    let mut state = start.clone();
    let mut shown = view(&state);
    let mut previous_correction: Option<View> = None;
    for (index, step) in steps.iter().enumerate() {
        if let Step::Fix(fix) = step
            && truthful
            && !truthful_now(&state, truth, fix)
        {
            continue;
        }
        let before = state.clone();
        let accepted = apply_step(&mut state, step, index as u64)?;
        let after = check(
            index,
            step,
            accepted,
            Before {
                state: &before,
                view: &shown,
                previous_correction: previous_correction.as_ref(),
            },
            &state,
            (truth, truthful),
        )?;
        previous_correction = match step {
            Step::Fix(Fix::Undo) => None,
            Step::Fix(_) if accepted => Some(shown.clone()),
            _ if !accepted => previous_correction,
            _ => None,
        };
        shown = after;
    }
    Ok(state)
}

/// Prints what each step of a (shrunk) history did, for diagnosis.
fn trace(start: &State, steps: &[Step], truth: &Truth, truthful: bool) {
    let mut state = start.clone();
    for (index, step) in steps.iter().enumerate() {
        if let Step::Fix(fix) = step
            && truthful
            && !truthful_now(&state, truth, fix)
        {
            eprintln!("trace {index}: skipped {fix:?}");
            continue;
        }
        let accepted = apply_step(&mut state, step, index as u64);
        let shown = view(&state);
        eprintln!(
            "trace {index}: {} accepted {accepted:?}\n  corrections {:?}\n  questions {:?}\n  open {:?}\n  evidence {:?}\n  labels {:?}",
            match step {
                Step::Run { .. } => "run".to_string(),
                other => format!("{other:?}"),
            },
            state
                .file
                .corrections
                .iter()
                .map(|c| &c.op)
                .collect::<Vec<_>>(),
            state
                .file
                .questions
                .iter()
                .map(|q| (q.id, q.speaker))
                .collect::<Vec<_>>(),
            shown
                .voices
                .review
                .iter()
                .map(|item| (item.question, item.speaker, item.candidate.clone()))
                .collect::<Vec<_>>(),
            oracle_evidence(&state.file),
            shown
                .labels
                .iter()
                .map(|(key, label)| format!("{}-{} {label}", key.start_ms, key.end_ms))
                .collect::<Vec<_>>(),
        );
    }
}

/// Removes steps while the history still fails, then returns it.
fn shrink(
    start: &State,
    mut steps: Vec<Step>,
    truth: &Truth,
    truthful: bool,
) -> Option<(Vec<Step>, String)> {
    let mut failure = replay(start, &steps, truth, truthful).err()?;
    let failing = |error: &str| {
        error
            .strip_prefix("step ")
            .and_then(|rest| rest.split(':').next())
            .and_then(|index| index.parse::<usize>().ok())
    };
    if let Some(index) = failing(&failure) {
        steps.truncate(index + 1);
    }
    let mut size = steps.len().div_ceil(2).max(1);
    loop {
        let mut smaller = false;
        let mut index = steps.len();
        while index > 0 {
            let from = index.saturating_sub(size);
            let mut fewer = steps.clone();
            fewer.drain(from..index);
            if let Err(error) = replay(start, &fewer, truth, truthful) {
                if let Some(at) = failing(&error) {
                    fewer.truncate(at + 1);
                }
                steps = fewer;
                failure = error;
                smaller = true;
                index = from.min(steps.len());
            } else {
                index = from;
            }
        }
        if size == 1 && !smaller {
            return Some((steps, failure));
        }
        if !smaller {
            size = (size / 2).max(1);
        }
    }
}

/// The class of a failure message, for counting what a long run found.
fn class(failure: &str) -> &'static str {
    if failure.contains("with no question about it") {
        "conservation"
    } else if failure.contains("not theirs by anything")
        || failure.contains("no confirmed evidence")
    {
        "authority: uncovered"
    } else if failure.contains("is talking over") {
        "authority: concurrent voice"
    } else if failure.contains("no Unheard question") {
        "unheard"
    } else if failure.contains("beyond what its question presented")
        || failure.contains("did not present")
        || failure.contains("never asked about again")
    {
        "yes scope"
    } else if failure.contains("was withdrawn") || failure.contains("recorded votes") {
        "promotion"
    } else if failure.contains("shown alone") {
        "authority: second person"
    } else if failure.contains("did not speak in") {
        "truth"
    } else if failure.contains("pane shows") {
        "visibility"
    } else if failure.contains("Undo") {
        "undo"
    } else if failure.contains("disappeared") {
        "question vanished"
    } else if failure.contains("given to") {
        "given line"
    } else if failure.contains("reads back") || failure.contains("not readable") {
        "readable"
    } else {
        "other"
    }
}

/// One generated history; `Err` holds the shrunk failure.
fn history(seed: u64, length: usize) -> Result<usize, String> {
    let mut rng = Rng::new(seed);
    let truthful = rng.chance(60);
    let (start, truth) = meeting(&mut rng);
    let mut state = start.clone();
    let mut shown = view(&state);
    let mut steps: Vec<Step> = Vec::new();
    let mut previous_correction: Option<View> = None;
    let mut last_run: Option<Step> = None;
    let mut applied = 0;
    let mut attempts = 0;
    while steps.len() < length && attempts < length * 20 {
        attempts += 1;
        let step = if state.file.analysis.is_none() || rng.chance(22) {
            let step = run(&mut rng, &truth, &state.entries, &last_run);
            last_run = Some(step.clone());
            step
        } else if rng.chance(7) {
            match transcript_change(&mut rng, &state) {
                Some(change) => Step::Transcript(change),
                None => continue,
            }
        } else {
            match correction(&mut rng, &state, &truth, truthful) {
                Some(fix) if !truthful || truthful_now(&state, &truth, &fix) => Step::Fix(fix),
                _ => continue,
            }
        };
        let index = steps.len();
        steps.push(step.clone());
        let before = state.clone();
        let outcome = apply_step(&mut state, &step, index as u64).and_then(|accepted| {
            check(
                index,
                &step,
                accepted,
                Before {
                    state: &before,
                    view: &shown,
                    previous_correction: previous_correction.as_ref(),
                },
                &state,
                (&truth, truthful),
            )
            .map(|after| (accepted, after))
        });
        match outcome {
            Ok((accepted, after)) => {
                applied += usize::from(accepted);
                previous_correction = match &step {
                    Step::Fix(Fix::Undo) => None,
                    Step::Fix(_) if accepted => Some(shown.clone()),
                    _ if !accepted => previous_correction,
                    _ => None,
                };
                shown = after;
            }
            Err(online) => {
                let Some((steps, failure)) = shrink(&start, steps.clone(), &truth, truthful) else {
                    return Err(format!(
                        "seed {seed}: failed, but not again when replayed (nondeterminism):\n{online}"
                    ));
                };
                if std::env::var_os("HEX_SPEAKERS_HISTORY_TRACE").is_some() {
                    trace(&start, &steps, &truth, truthful);
                }
                return Err(format!(
                    "seed {seed} length {length} (truthful: {truthful}) [{}] fails after shrinking to {} steps:\n{failure}\nmeeting: {:?}\ntruth: {:?}\nsteps:\n{}",
                    class(&failure),
                    steps.len(),
                    start
                        .entries
                        .iter()
                        .map(|e| (e.source, e.start_ms, e.end_ms))
                        .collect::<Vec<_>>(),
                    truth.utterances,
                    steps
                        .iter()
                        .enumerate()
                        .map(|(index, step)| format!("  {index}: {step:?}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                ));
            }
        }
    }
    // 7. The stored history, replayed from scratch, gives the same view.
    let again = replay(&start, &steps, &truth, truthful)?;
    if view(&again) != shown {
        return Err(format!(
            "seed {seed}: replaying from scratch gave another view"
        ));
    }
    Ok(applied)
}

#[test]
fn generated_histories_keep_every_identity_invariant() {
    let total: usize = std::env::var("HEX_SPEAKERS_HISTORY_STEPS")
        .ok()
        .and_then(|steps| steps.parse().ok())
        .unwrap_or(800);
    let seed: u64 = std::env::var("HEX_SPEAKERS_HISTORY_SEED")
        .ok()
        .and_then(|seed| seed.parse().ok())
        .unwrap_or(0x5eed_5eed);
    let keep_going = std::env::var_os("HEX_SPEAKERS_HISTORY_ALL").is_some();
    let mut rng = Rng::new(seed);
    let (mut steps, mut histories, mut applied) = (0, 0, 0);
    let mut failures = Vec::new();
    let mut classes: BTreeMap<&'static str, usize> = BTreeMap::new();
    if let Some((one, length)) = std::env::var("HEX_SPEAKERS_HISTORY_ONE")
        .ok()
        .and_then(|one| {
            let (seed, length) = one.split_once(':')?;
            Some((seed.parse::<u64>().ok()?, length.parse::<usize>().ok()?))
        })
    {
        if let Err(failure) = history(one, length) {
            panic!("{failure}");
        }
        return;
    }
    while steps < total {
        let length = 20 + rng.below(60);
        let history_seed = rng.next();
        match history(history_seed, length) {
            Ok(accepted) => applied += accepted,
            Err(failure) => {
                *classes.entry(class(&failure)).or_default() += 1;
                eprintln!("{failure}\n");
                failures.push(failure);
                if failures.len() >= 5 && !keep_going {
                    break;
                }
            }
        }
        steps += length;
        histories += 1;
    }
    eprintln!(
        "generated histories: seed {seed}, {histories} histories, {steps} steps ({applied} accepted), {} failures {classes:?}",
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

// ---------------------------------------------------------------------------
// Fixed histories: the reviews' sequences, through every invariant.

fn line(index: u64) -> TranscriptEntry {
    TranscriptEntry {
        source: SYSTEM,
        start_ms: index * 10_000,
        end_ms: index * 10_000 + 9_000,
        text: format!("line {index}"),
        voice: None,
    }
}

fn key(index: u64) -> TranscriptEntryKey {
    TranscriptEntryKey::of(&line(index))
}

fn heard(voices: &[u32]) -> Step {
    Step::Run {
        engine: "fixed".into(),
        model: None,
        system: TrackAnalysisSpec {
            spans: voices
                .iter()
                .enumerate()
                .map(|(index, voice)| VoiceSpan {
                    start_ms: index as u64 * 10_000,
                    end_ms: index as u64 * 10_000 + 9_000,
                    voice: *voice,
                    score: None,
                    embedding: None,
                })
                .collect(),
            ..Default::default()
        },
        microphone: TrackAnalysisSpec::default(),
    }
}

fn spans(list: &[(u64, u64, u32)], model: Option<&str>, embedding: Option<Vec<f32>>) -> Step {
    Step::Run {
        engine: "fixed-2".into(),
        model: model.map(str::to_string),
        system: TrackAnalysisSpec {
            spans: list
                .iter()
                .map(|(start_ms, end_ms, voice)| VoiceSpan {
                    start_ms: *start_ms,
                    end_ms: *end_ms,
                    voice: *voice,
                    score: None,
                    embedding: embedding.clone(),
                })
                .collect(),
            ..Default::default()
        },
        microphone: TrackAnalysisSpec::default(),
    }
}

/// `heard`, with the engine's answer for each line and the naming rules'
/// evidence (5 s of clean speech sounding like its voice): a line fix on
/// such a run votes for its voice.
fn heard_with_evidence(voices: &[u32]) -> Step {
    let Step::Run {
        engine,
        model,
        mut system,
        microphone,
    } = heard(voices)
    else {
        unreachable!()
    };
    system.lines = voices
        .iter()
        .enumerate()
        .map(|(index, voice)| LineEvidence {
            start_ms: index as u64 * 10_000,
            end_ms: index as u64 * 10_000 + 9_000,
            speaker: Some(*voice),
            reason: None,
            breakdown_ms: vec![(*voice, 9_000)],
            speech_ms: 9_000,
            clean_ms: Some(5_000),
            cosine: Some(0.8),
        })
        .collect();
    Step::Run {
        engine,
        model,
        system,
        microphone,
    }
}

fn rename(speaker: u32, name: &str) -> Step {
    Step::Fix(Fix::Rename {
        speaker,
        name: name.into(),
        remember: false,
    })
}

fn check_fixed(name: &str, lines: u64, steps: Vec<Step>) -> Result<(), String> {
    let start = State {
        file: SpeakerFile::default(),
        entries: (0..lines).map(line).collect(),
        deleted: Vec::new(),
    };
    let truth = Truth {
        utterances: Vec::new(),
    };
    let end =
        replay(&start, &steps, &truth, false).map_err(|failure| format!("{name}: {failure}"))?;
    let again =
        replay(&start, &steps, &truth, false).map_err(|failure| format!("{name}: {failure}"))?;
    if view(&again) != view(&end) {
        return Err(format!("{name}: replays differently"));
    }
    Ok(())
}

/// The reviews' sequences, each through every invariant: the first review's
/// B1, the second review's N1 A/B, N2, N3, and the third review's F1 (a
/// join with no new time, a join extended with new speech), F2 (an empty
/// run and an all-overlap run over confirmed speech) and F3 (a line named
/// by embedding similarity alone), and the fourth review's findings 1-3 (a
/// yes about a voice that grew since, a voice talking over a confirmed line,
/// and line fixes that contradict a promotion, with real line evidence).
#[test]
fn the_reviews_sequences_keep_every_invariant() {
    let mut failures = Vec::new();
    let cases: Vec<(&str, u64, Vec<Step>)> = vec![
        (
            "B1 merge",
            2,
            vec![
                heard(&[1, 2]),
                rename(1, "Alice"),
                Step::Fix(Fix::Merge { from: 2, into: 1 }),
                heard(&[1, 2]),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "B1 split",
            3,
            vec![
                heard(&[1, 1, 1]),
                Step::Fix(Fix::Split {
                    speaker: 1,
                    lines: vec![key(0), key(1)],
                }),
                heard(&[1, 1, 1]),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "N1 A",
            5,
            vec![
                heard(&[1, 1, 1, 1, 1]),
                rename(1, "Alice"),
                Step::Fix(Fix::Assign {
                    lines: vec![key(0)],
                    to: Target::Speaker(1),
                }),
                heard(&[2, 3, 3, 3, 3]),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "N1 B",
            2,
            vec![
                heard(&[1, 1]),
                rename(1, "Alice"),
                heard(&[1, 2]),
                heard(&[]),
                heard(&[1, 1]),
                Step::Fix(Fix::Answer {
                    question: 1,
                    yes: true,
                }),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "N2",
            2,
            vec![
                heard(&[1, 2]),
                Step::Fix(Fix::Merge { from: 1, into: 2 }),
                Step::Fix(Fix::Merge { from: 2, into: 1 }),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "N3",
            2,
            vec![
                heard(&[1, 1]),
                Step::Fix(Fix::Assign {
                    lines: vec![key(1)],
                    to: Target::New,
                }),
                rename(2, "Guest"),
                Step::Transcript(Change::Split(key(1), 500)),
                heard(&[1, 1]),
            ],
        ),
        (
            "F1 join without new time",
            2,
            vec![
                heard(&[1, 2]),
                rename(1, "Alice"),
                rename(2, "Bob"),
                Step::Transcript(Change::Join(key(0))),
                spans(&[(0, 9_000, 9), (10_000, 19_000, 9)], None, None),
            ],
        ),
        (
            "F1 join extended with new speech",
            2,
            vec![
                heard(&[1, 2]),
                rename(1, "Alice"),
                rename(2, "Bob"),
                Step::Transcript(Change::Join(key(0))),
                Step::Transcript(Change::Extend(
                    TranscriptEntryKey {
                        source: SYSTEM,
                        start_ms: 0,
                        end_ms: 19_000,
                    },
                    41_000,
                    0,
                )),
                spans(&[(0, 60_000, 9)], None, None),
            ],
        ),
        (
            "F1 shifted boundary",
            2,
            vec![
                heard(&[1, 2]),
                rename(1, "Alice"),
                rename(2, "Bob"),
                Step::Transcript(Change::Shift(key(0), 700)),
                spans(&[(0, 19_000, 4)], None, None),
            ],
        ),
        (
            "F2 empty run",
            2,
            vec![heard(&[1, 1]), rename(1, "Alice"), heard(&[])],
        ),
        (
            "F2 all-overlap run",
            1,
            vec![
                heard(&[1]),
                rename(1, "Alice"),
                spans(&[(0, 9_000, 1), (0, 9_000, 2)], None, None),
            ],
        ),
        (
            "F3 embedding similarity names no line",
            2,
            vec![
                heard(&[1]),
                rename(1, "Alice"),
                Step::Fix(Fix::Assign {
                    lines: vec![key(0)],
                    to: Target::Speaker(1),
                }),
                spans(
                    &[(0, 9_000, 7), (10_000, 15_000, 7), (15_000, 19_000, 8)],
                    Some("embedder"),
                    Some(vec![1.0, 0.0]),
                ),
            ],
        ),
        (
            "review 4: a yes about a voice that grew since its question",
            3,
            vec![
                heard(&[1, 1, 2]),
                rename(1, "P1"),
                heard(&[1, 2, 3]),
                heard(&[1, 2, 2]),
                Step::Fix(Fix::Answer {
                    question: 1,
                    yes: true,
                }),
                Step::Fix(Fix::Undo),
            ],
        ),
        (
            "review 4: a voice talking over a confirmed line",
            2,
            vec![
                heard(&[1, 2]),
                rename(1, "P1"),
                spans(
                    &[(0, 9_000, 1), (4_000, 5_500, 2), (10_000, 19_000, 2)],
                    None,
                    None,
                ),
            ],
        ),
        (
            "review 4: line fixes that contradict a promotion",
            4,
            vec![
                heard_with_evidence(&[1, 1, 1, 1]),
                Step::Fix(Fix::Assign {
                    lines: vec![key(0)],
                    to: Target::New,
                }),
                rename(2, "P1"),
                Step::Fix(Fix::Assign {
                    lines: vec![key(1)],
                    to: Target::Speaker(2),
                }),
                Step::Fix(Fix::Assign {
                    lines: vec![key(2)],
                    to: Target::New,
                }),
                rename(3, "P2"),
                Step::Fix(Fix::Undo),
                Step::Fix(Fix::Undo),
            ],
        ),
    ];
    for (name, lines, steps) in cases {
        if let Err(failure) = check_fixed(name, lines, steps) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
