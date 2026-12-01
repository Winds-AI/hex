//! A meeting's speakers built in memory, for the pane's fixture scenes and
//! tests: the same projection as a real meeting, from a made-up analysis.

use super::super::TranscriptEntry;
use super::projection::{Voices, project};
use super::store::{
    Analysis, AnalyzedLine, Correction, Decision, LineRef, Loaded, ModelSpeaker, Op, Score,
    SpeakerFile,
};

/// What the made-up engine heard on one line.
#[derive(Clone, Copy, Debug)]
pub enum Heard {
    Speaker(u32),
    Unclear(u32, u32),
    Overlap(u32, u32),
}

/// Attributes `entries` as if an engine heard `heard(index)` on each and
/// the user gave `names`, and returns the labels they read with.
pub fn preview(
    entries: &mut [TranscriptEntry],
    imported: bool,
    heard: impl Fn(usize, &TranscriptEntry) -> Option<Heard>,
    names: &[(u32, &str)],
) -> Voices {
    let mut speakers: Vec<ModelSpeaker> = Vec::new();
    let mut lines = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let Some(heard) = heard(index, entry) else {
            continue;
        };
        let (decision, scores) = match heard {
            Heard::Speaker(id) => (Decision::Speaker { speaker: id }, vec![score(id, 1.0)]),
            Heard::Unclear(a, b) => (Decision::Unclear, vec![score(a, 0.55), score(b, 0.45)]),
            Heard::Overlap(a, b) => (Decision::Overlap, vec![score(a, 0.5), score(b, 0.5)]),
        };
        for score in &scores {
            if !speakers.iter().any(|speaker| speaker.id == score.speaker) {
                speakers.push(ModelSpeaker::new(score.speaker, entry.source));
            }
        }
        lines.push(AnalyzedLine {
            line: LineRef::of(entry),
            decision,
            scores,
            embedding: None,
            confidence: None,
            voiced_ms: None,
            clean_ms: None,
            cosine: None,
        });
    }
    let next_speaker = speakers.iter().map(|speaker| speaker.id).max().unwrap_or(0) + 1;
    let mut file = SpeakerFile {
        revision: 1,
        next_speaker,
        analysis: Some(Analysis {
            engine: "preview".into(),
            transcript_sha256: String::new(),
            finished_at_ms: 0,
            speakers,
            lines,
            spans: Vec::new(),
            embedding_model: None,
            review: Vec::new(),
        }),
        corrections: names
            .iter()
            .map(|(speaker, name)| Correction {
                at_ms: 0,
                op: Op::Name {
                    speaker: *speaker,
                    name: (*name).into(),
                },
                heard: Vec::new(),
                against: None,
                legacy: false,
                raised: Vec::new(),
            })
            .collect(),
        ..SpeakerFile::default()
    };
    // Each name vouches for the lines its voice was heard in, as a name
    // given in the pane would.
    super::store::upgrade(&mut file);
    project(&Loaded::Ready(file), entries, imported)
}

/// Puts remembered people on preview `voices` as reading a meeting does:
/// each `(speaker, person id, name)` of `remembered` reads as them, and
/// each of `suggested` is offered them.
pub fn recognize_preview(
    voices: &mut Voices,
    remembered: &[(u32, &str, &str)],
    suggested: &[(u32, &str, &str)],
) {
    let people = |list: &[(u32, &str, &str)]| {
        list.iter()
            .map(|(speaker, id, name)| {
                (
                    *speaker,
                    super::people::SuggestedPerson {
                        person_id: (*id).into(),
                        name: (*name).into(),
                    },
                )
            })
            .collect()
    };
    voices.recognize(people(remembered), people(suggested));
}

fn score(speaker: u32, share: f32) -> Score {
    Score { speaker, share }
}
