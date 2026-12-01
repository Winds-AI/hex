//! From an engine's voice spans to a verdict per transcript line. Which
//! meeting speaker each voice is, is decided in [`super::identity`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::super::{MeetingSource, TranscriptEntry};
use super::engine::{EngineVoice, LineEvidence, TrackExtra, VoiceSpan};
use super::store::{AnalyzedLine, Decision, LineRef, ModelSpeaker, Score, StoredSpan};

/// A line no span covers takes the nearest voice this close; farther, its
/// speaker is unclear.
const NEAREST_MS: u64 = 300;
/// A voice is a line's only speaker when it spoke at least this share of
/// the line's voiced time; otherwise the line is unclear.
const DECIDED_SHARE: f32 = 0.7;
/// Two voices at once for at least this share of the voiced time, the
/// second holding at least [`SECOND_SHARE`], is overlapping speech.
const OVERLAP_SHARE: f32 = 0.5;
const SECOND_SHARE: f32 = 0.3;
/// A microphone voice with less decided speech than this, over fewer than
/// [`MINOR_LINES`] lines, is not counted as a second person at the Mac: its
/// lines become unclear (and are listed to check) rather than guessed.
const MINOR_VOICE_MS: u64 = 8_000;
const MINOR_LINES: usize = 3;
/// Scores below this share are left out of the file.
const SCORE_FLOOR: f32 = 0.05;
/// A voice the engine itself is less sure of than this, over the line,
/// does not decide it: the line is unclear (with that voice first).
const MIN_CONFIDENCE: f32 = 0.5;

/// One analyzed track: its spans and how far its audio starts after the
/// transcript's timeline.
pub(super) struct Track {
    pub source: MeetingSource,
    pub shift_ms: u64,
    pub spans: Vec<VoiceSpan>,
    /// What the engine said about each voice as a whole (its embedding).
    pub voices: Vec<EngineVoice>,
    /// What a protocol 3 engine adds.
    pub extra: TrackExtra,
}

impl Track {
    pub fn new(source: MeetingSource, shift_ms: u64, spans: Vec<VoiceSpan>) -> Self {
        Self {
            source,
            shift_ms,
            spans,
            voices: Vec::new(),
            extra: TrackExtra::default(),
        }
    }
}

/// One run's result before it is reconciled with the meeting: speakers are
/// numbered from 1 in the order they were first heard.
pub(super) struct Heard {
    pub speakers: Vec<ModelSpeaker>,
    pub lines: Vec<AnalyzedLine>,
    pub spans: Vec<StoredSpan>,
}

/// Each line of an analyzed track gets the voice heard most while it was
/// said, or the nearest one within [`NEAREST_MS`]. Speakers are numbered
/// from 1 in order of their first line, across both tracks.
pub(super) fn attribute_lines(entries: &[TranscriptEntry], tracks: &[Track]) -> Heard {
    let mut order: Vec<&TranscriptEntry> = entries.iter().collect();
    order.sort_by_key(|entry| (entry.start_ms, entry.end_ms));
    let mut verdicts: Vec<(&TranscriptEntry, &Track, Line, VoiceDecision)> = Vec::new();
    let mut silent = Vec::new();
    for entry in order {
        let Some(track) = tracks.iter().find(|track| track.source == entry.source) else {
            continue;
        };
        let heard = Line::of(entry, track);
        // An engine that answered who said the line (protocol 3's
        // `attribute`) decides it; its spans still say whether it was
        // overlapping speech. Otherwise the spans decide.
        let decision = match engine_answer(entry, track) {
            Some(answer) => match (answer.speaker, answer.reason.as_deref()) {
                (Some(voice), _) => Some(VoiceDecision::Voice(voice)),
                // Nothing heard inside the line (often a fragment of a
                // tenth of a second): the spans decide, so it takes the
                // one voice right beside it ([`NEAREST_MS`]) or none.
                (None, Some("no_speech" | "empty_range")) => match heard.decide() {
                    Some(VoiceDecision::Voice(_)) if heard.between_voices() => None,
                    decision => decision,
                },
                (None, Some("out_of_range")) => None,
                (None, _) => Some(match heard.decide() {
                    Some(VoiceDecision::Overlap) => VoiceDecision::Overlap,
                    _ => VoiceDecision::Unclear,
                }),
            },
            None => heard.decide(),
        };
        match decision {
            Some(decision) => verdicts.push((entry, track, heard, decision)),
            None => silent.push(entry),
        }
    }
    quiet_minor_microphone_voices(&mut verdicts);
    let mut ids: HashMap<(MeetingSource, u32), u32> = HashMap::new();
    let mut speakers: Vec<ModelSpeaker> = Vec::new();
    let mut id_of = |source: MeetingSource, voice: u32| {
        *ids.entry((source, voice)).or_insert_with(|| {
            let id = speakers.len() as u32 + 1;
            speakers.push(ModelSpeaker::new(id, source));
            id
        })
    };
    // The call's voices are numbered first, so a lone microphone voice
    // (which reads "You") never leaves a gap in Speaker 1, 2, 3.
    for source in [MeetingSource::System, MeetingSource::Microphone] {
        for (entry, _, _, decision) in &verdicts {
            if let VoiceDecision::Voice(voice) = decision
                && entry.source == source
            {
                id_of(entry.source, *voice);
            }
        }
    }
    let mut lines = Vec::with_capacity(verdicts.len());
    for (entry, track, heard, decision) in verdicts {
        let answer = engine_answer(entry, track);
        let shares = match answer {
            Some(answer) if !answer.breakdown_ms.is_empty() => {
                let total: u64 = answer.breakdown_ms.iter().map(|(_, ms)| ms).sum();
                let mut shares: Vec<(u32, f32)> = answer
                    .breakdown_ms
                    .iter()
                    .map(|(voice, ms)| (*voice, *ms as f32 / total.max(1) as f32))
                    .collect();
                shares.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                shares
            }
            _ => heard.shares(),
        };
        let scores = shares
            .into_iter()
            .filter(|(_, share)| *share >= SCORE_FLOOR)
            .map(|(voice, share)| Score {
                speaker: id_of(entry.source, voice),
                share,
            })
            .collect();
        let (decision, voice) = match decision {
            VoiceDecision::Voice(voice) => (
                Decision::Speaker {
                    speaker: id_of(entry.source, voice),
                },
                Some(voice),
            ),
            VoiceDecision::Unclear => (Decision::Unclear, None),
            VoiceDecision::Overlap => (Decision::Overlap, None),
        };
        lines.push(AnalyzedLine {
            line: LineRef::of(entry),
            // No line embeddings: a line is never named by how it sounds.
            embedding: None,
            confidence: voice.and_then(|voice| heard.confidence(voice)),
            decision,
            scores,
            // With the engine's answer, its breakdown: each voice's active
            // time, so a share of this is that voice's seconds.
            voiced_ms: Some(answer.map_or(heard.voiced_ms, |answer| {
                match answer.breakdown_ms.iter().map(|(_, ms)| ms).sum::<u64>() {
                    0 => answer.speech_ms,
                    total => total,
                }
            })),
            clean_ms: answer.and_then(|answer| answer.clean_ms),
            cosine: answer.and_then(|answer| answer.cosine),
        });
    }
    for entry in silent {
        lines.push(AnalyzedLine {
            line: LineRef::of(entry),
            decision: Decision::Silent,
            scores: Vec::new(),
            embedding: None,
            confidence: None,
            voiced_ms: None,
            clean_ms: None,
            cosine: None,
        });
    }
    // The timed evidence and each voice's own embedding and speech, for
    // the next run's reconciliation and for remembering voices later.
    let mut spans = Vec::new();
    for track in tracks {
        for span in &track.spans {
            let Some(speaker) = ids.get(&(track.source, span.voice)).copied() else {
                continue;
            };
            spans.push(StoredSpan {
                source: track.source,
                start_ms: span.start_ms + track.shift_ms,
                end_ms: span.end_ms + track.shift_ms,
                speaker,
                score: span.score,
            });
        }
    }
    spans.sort_by_key(|span| (span.start_ms, span.end_ms, span.speaker));
    for speaker in &mut speakers {
        let Some(track) = tracks.iter().find(|track| track.source == speaker.source) else {
            continue;
        };
        let voice = ids
            .iter()
            .find(|(_, id)| **id == speaker.id)
            .map(|((_, voice), _)| *voice);
        speaker.engine_voice = voice;
        speaker.speech_ms = track
            .spans
            .iter()
            .filter(|span| Some(span.voice) == voice)
            .map(|span| span.end_ms.saturating_sub(span.start_ms))
            .sum();
        speaker.embedding = track
            .voices
            .iter()
            .find(|engine| Some(engine.voice) == voice)
            .and_then(|engine| engine.embedding.clone())
            .filter(|embedding| !embedding.is_empty());
    }
    Heard {
        speakers,
        lines,
        spans,
    }
}

/// The engine's own answer for `entry`, when it gave one (protocol 3).
fn engine_answer<'a>(entry: &TranscriptEntry, track: &'a Track) -> Option<&'a LineEvidence> {
    let (start, end) = (
        entry.start_ms.saturating_sub(track.shift_ms),
        entry.end_ms.saturating_sub(track.shift_ms),
    );
    track
        .extra
        .lines
        .iter()
        .find(|line| line.start_ms == start && line.end_ms == end)
}

/// What the engine heard while one line was said.
pub(super) struct Line {
    /// Milliseconds each voice spoke during the line.
    voices: BTreeMap<u32, u64>,
    /// Each voice's score-weighted milliseconds, and the milliseconds that
    /// carried a score, for its mean confidence over the line.
    scored: BTreeMap<u32, (f32, u64)>,
    /// The nearest voice, when none spoke during the line.
    nearest: Option<(u64, u32)>,
    /// Every voice within [`NEAREST_MS`] of the line (or in it).
    near: BTreeSet<u32>,
    /// Milliseconds any voice spoke during the line.
    voiced_ms: u64,
    /// Milliseconds two or more voices spoke at once.
    overlap_ms: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum VoiceDecision {
    Voice(u32),
    Unclear,
    Overlap,
}

impl Line {
    pub(super) fn of(entry: &TranscriptEntry, track: &Track) -> Self {
        let mut voices: BTreeMap<u32, u64> = BTreeMap::new();
        let mut scored: BTreeMap<u32, (f32, u64)> = BTreeMap::new();
        let mut nearest: Option<(u64, u32)> = None;
        let mut near = BTreeSet::new();
        // Each voice's start (+1) and end (-1) inside the line, for how long
        // any voice and how long several voices spoke.
        let mut edges: Vec<(u64, i32)> = Vec::new();
        for span in &track.spans {
            let (start, end) = (span.start_ms + track.shift_ms, span.end_ms + track.shift_ms);
            let (from, to) = (start.max(entry.start_ms), end.min(entry.end_ms));
            if to > from {
                *voices.entry(span.voice).or_default() += to - from;
                if let Some(score) = span.score.filter(|score| score.is_finite()) {
                    let total = scored.entry(span.voice).or_default();
                    total.0 += score.clamp(0.0, 1.0) * (to - from) as f32;
                    total.1 += to - from;
                }
                edges.push((from, 1));
                edges.push((to, -1));
            }
            let gap = start
                .saturating_sub(entry.end_ms)
                .max(entry.start_ms.saturating_sub(end));
            if gap <= NEAREST_MS {
                near.insert(span.voice);
            }
            if gap <= NEAREST_MS && nearest.is_none_or(|(best, _)| gap < best) {
                nearest = Some((gap, span.voice));
                if to <= from
                    && let Some(score) = span.score.filter(|score| score.is_finite())
                {
                    scored.insert(span.voice, (score.clamp(0.0, 1.0), 1));
                }
            }
        }
        edges.sort_unstable();
        let (mut voiced_ms, mut overlap_ms, mut active, mut at) = (0, 0, 0, 0);
        for (time, change) in edges {
            if active >= 1 {
                voiced_ms += time - at;
            }
            if active >= 2 {
                overlap_ms += time - at;
            }
            active += change;
            at = time;
        }
        Self {
            voices,
            scored,
            nearest,
            near,
            voiced_ms,
            overlap_ms,
        }
    }

    /// One voice when it clearly spoke the line (or, with nobody heard
    /// during it, spoke right beside it); overlapping speech when two spoke
    /// over each other for most of it; otherwise unclear. `None` when no
    /// voice was heard anywhere near: the line keeps its source label.
    pub(super) fn decide(&self) -> Option<VoiceDecision> {
        if self.voices.is_empty() {
            return self.nearest.map(|(_, voice)| {
                if self
                    .confidence(voice)
                    .is_none_or(|score| score >= MIN_CONFIDENCE)
                {
                    VoiceDecision::Voice(voice)
                } else {
                    VoiceDecision::Unclear
                }
            });
        }
        let shares = self.shares();
        let (top, top_share) = shares[0];
        let second = shares.get(1).map_or(0.0, |(_, share)| *share);
        let overlapping = self.voiced_ms > 0
            && self.overlap_ms as f32 >= OVERLAP_SHARE * self.voiced_ms as f32
            && second >= SECOND_SHARE;
        // Coverage says who spoke the most of the line; the engine's own
        // confidence, when it gives one, must back that voice too.
        let sure = self
            .confidence(top)
            .is_none_or(|score| score >= MIN_CONFIDENCE);
        Some(if overlapping {
            VoiceDecision::Overlap
        } else if top_share >= DECIDED_SHARE && sure {
            VoiceDecision::Voice(top)
        } else {
            VoiceDecision::Unclear
        })
    }

    /// Nobody spoke during the line and more than one voice spoke right
    /// beside it: which of them said it is a guess.
    pub(super) fn between_voices(&self) -> bool {
        self.voices.is_empty() && self.near.len() > 1
    }

    /// The engine's mean confidence in `voice` over the line, when its
    /// spans there carry scores.
    pub(super) fn confidence(&self, voice: u32) -> Option<f32> {
        self.scored
            .get(&voice)
            .filter(|(_, ms)| *ms > 0)
            .map(|(sum, ms)| sum / *ms as f32)
    }

    /// Each voice's share of the time any voice spoke, largest first.
    pub(super) fn shares(&self) -> Vec<(u32, f32)> {
        let total: u64 = self.voices.values().sum();
        let mut shares: Vec<(u32, f32)> = if total == 0 {
            self.nearest
                .iter()
                .map(|(_, voice)| (*voice, 1.0))
                .collect()
        } else {
            self.voices
                .iter()
                .map(|(voice, ms)| (*voice, *ms as f32 / total as f32))
                .collect()
        };
        shares.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        shares
    }
}

/// A microphone voice with only a little decided speech is more likely
/// noise (a cough, a door, the room) than another person, but it may be a
/// short real contribution: its lines become unclear rather than a second
/// voice, so the microphone keeps reading "You" for its main voice while
/// those lines stay listed as worth checking, with that voice a candidate.
fn quiet_minor_microphone_voices(verdicts: &mut [(&TranscriptEntry, &Track, Line, VoiceDecision)]) {
    let mut spoken: BTreeMap<u32, (u64, usize)> = BTreeMap::new();
    for (entry, _, _, decision) in verdicts.iter() {
        if let (MeetingSource::Microphone, VoiceDecision::Voice(voice)) = (entry.source, decision) {
            let total = spoken.entry(*voice).or_default();
            total.0 += entry.end_ms.saturating_sub(entry.start_ms);
            total.1 += 1;
        }
    }
    let minor: BTreeSet<u32> = spoken
        .into_iter()
        .filter(|(_, (ms, lines))| *ms < MINOR_VOICE_MS && *lines < MINOR_LINES)
        .map(|(voice, _)| voice)
        .collect();
    for (entry, _, _, decision) in verdicts.iter_mut() {
        if let (MeetingSource::Microphone, VoiceDecision::Voice(voice)) = (entry.source, *decision)
            && minor.contains(&voice)
        {
            *decision = VoiceDecision::Unclear;
        }
    }
}
