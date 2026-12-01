use super::super::projection::{Label, Provenance, Voice, project};
use super::super::store::{
    Analysis, AnalyzedLine, Correction, Decision, LineRef, Loaded, ModelSpeaker, Op, Score,
    SpeakerFile,
};
use super::entry;
use crate::meeting::{MeetingSource, TranscriptEntry};

struct Line {
    entry: TranscriptEntry,
    decision: Decision,
    scores: Vec<(u32, f32)>,
    embedding: Option<Vec<f32>>,
}

fn line(source: MeetingSource, start_s: u64, decision: Decision, scores: &[(u32, f32)]) -> Line {
    Line {
        entry: entry(
            source,
            start_s * 1_000,
            start_s * 1_000 + 900,
            &format!("line {start_s}"),
        ),
        decision,
        scores: scores.to_vec(),
        embedding: None,
    }
}

fn said(speaker: u32) -> Decision {
    Decision::Speaker { speaker }
}

fn file(lines: &[Line], speakers: &[(u32, MeetingSource)], ops: Vec<Op>) -> SpeakerFile {
    let mut file = SpeakerFile {
        revision: 1,
        next_speaker: 10,
        analysis: Some(Analysis {
            engine: "test".into(),
            transcript_sha256: String::new(),
            finished_at_ms: 0,
            speakers: speakers
                .iter()
                .map(|(id, source)| ModelSpeaker::new(*id, *source))
                .collect(),
            lines: lines
                .iter()
                .map(|line| AnalyzedLine {
                    line: LineRef::of(&line.entry),
                    decision: line.decision,
                    scores: line
                        .scores
                        .iter()
                        .map(|(speaker, share)| Score {
                            speaker: *speaker,
                            share: *share,
                        })
                        .collect(),
                    embedding: line.embedding.clone(),
                    confidence: None,
                    voiced_ms: None,
                    clean_ms: None,
                    cosine: None,
                })
                .collect(),
            spans: Vec::new(),
            embedding_model: None,
            review: Vec::new(),
        }),
        corrections: ops
            .into_iter()
            .map(|op| Correction {
                at_ms: 0,
                op,
                heard: Vec::new(),
                against: None,
                legacy: false,
                raised: Vec::new(),
            })
            .collect(),
        ..SpeakerFile::default()
    };
    // Each correction vouches for what it was made over, as one made in the
    // pane does (`store::upgrade` records it for a hand-built file).
    super::super::store::upgrade(&mut file);
    file
}

fn labels(lines: &[Line], file: SpeakerFile) -> Vec<String> {
    let mut entries: Vec<TranscriptEntry> = lines.iter().map(|line| line.entry.clone()).collect();
    let voices = project(&Loaded::Ready(file), &mut entries, false);
    entries
        .iter()
        .map(|entry| voices.label_of(entry).english())
        .collect()
}

const SYSTEM: MeetingSource = MeetingSource::System;
const MICROPHONE: MeetingSource = MeetingSource::Microphone;

fn unclear_call() -> Vec<Line> {
    vec![
        line(SYSTEM, 0, said(1), &[(1, 1.0)]),
        line(SYSTEM, 5, said(2), &[(2, 1.0)]),
        line(SYSTEM, 10, Decision::Unclear, &[(1, 0.55), (2, 0.45)]),
        line(SYSTEM, 15, Decision::Overlap, &[(1, 0.5), (3, 0.5)]),
        line(SYSTEM, 20, said(3), &[(3, 1.0)]),
    ]
}

#[test]
fn unclear_and_overlapping_lines_say_so_instead_of_guessing() {
    let lines = unclear_call();
    let speakers = [(1, SYSTEM), (2, SYSTEM), (3, SYSTEM)];
    assert_eq!(
        labels(&lines, file(&lines, &speakers, Vec::new())),
        [
            "Speaker 1",
            "Speaker 2",
            "Speaker unclear",
            "Overlapping speech",
            "Speaker 3"
        ]
    );
    let mut entries: Vec<TranscriptEntry> = lines.iter().map(|line| line.entry.clone()).collect();
    let voices = project(
        &Loaded::Ready(file(&lines, &speakers, Vec::new())),
        &mut entries,
        false,
    );
    assert_eq!(voices.to_check(), 2);
    assert_eq!(
        voices.attribution(&entries[2]).unwrap().candidates,
        [1, 2],
        "the voices it could be, most likely first"
    );
}

#[test]
fn merging_the_voices_an_unclear_line_was_torn_between_does_not_name_it() {
    let lines = unclear_call();
    let speakers = [(1, SYSTEM), (2, SYSTEM), (3, SYSTEM)];
    let merged = file(
        &lines,
        &speakers,
        vec![Op::Merge {
            from: 2,
            into: 1,
            answers: Vec::new(),
        }],
    );
    assert_eq!(
        labels(&lines, merged.clone()),
        [
            "Speaker 1",
            "Speaker 1",
            "Speaker unclear",
            "Overlapping speech",
            "Speaker 3"
        ],
        "a merge names the voices the person saw, never a line nobody \
         confirmed: the unclear line stays unclear, with the person as candidate"
    );
    let mut entries: Vec<TranscriptEntry> = lines.iter().map(|line| line.entry.clone()).collect();
    let voices = project(&Loaded::Ready(merged), &mut entries, false);
    assert_eq!(
        voices.attribution(&entries[2]).unwrap().provenance,
        Provenance::Model
    );
    assert_eq!(voices.attribution(&entries[2]).unwrap().candidates, [1]);
    assert_eq!(
        voices.speakers().len(),
        2,
        "speaker 2 is gone into speaker 1"
    );
    // The overlap was between 1 and 3: merging those does not settle it.
    let both = file(
        &lines,
        &speakers,
        vec![
            Op::Merge {
                from: 2,
                into: 1,
                answers: Vec::new(),
            },
            Op::Merge {
                from: 3,
                into: 1,
                answers: Vec::new(),
            },
        ],
    );
    assert_eq!(labels(&lines, both)[3], "Overlapping speech");
}

#[test]
fn a_merged_speaker_passes_its_name_on_unless_the_other_has_one() {
    let lines = unclear_call();
    let speakers = [(1, SYSTEM), (2, SYSTEM), (3, SYSTEM)];
    let named = |ops| labels(&lines, file(&lines, &speakers, ops));
    let ana = || Op::Name {
        speaker: 2,
        name: "Ana".into(),
    };
    assert_eq!(
        named(vec![
            ana(),
            Op::Merge {
                from: 2,
                into: 1,
                answers: Vec::new(),
            }
        ])[0],
        "Ana"
    );
    assert_eq!(
        named(vec![
            ana(),
            Op::Name {
                speaker: 1,
                name: "Bo".into()
            },
            Op::Merge {
                from: 2,
                into: 1,
                answers: Vec::new(),
            },
        ])[1],
        "Bo"
    );
}

#[test]
fn the_microphone_stays_you_while_it_has_one_voice() {
    let lines = vec![
        line(MICROPHONE, 0, said(1), &[(1, 1.0)]),
        line(SYSTEM, 5, said(2), &[(2, 1.0)]),
        line(MICROPHONE, 10, Decision::Unclear, &[(1, 0.6), (3, 0.4)]),
    ];
    let speakers = [(1, MICROPHONE), (2, SYSTEM)];
    assert_eq!(
        labels(&lines, file(&lines, &speakers, Vec::new())),
        ["You", "Speaker 1", "Speaker unclear"],
        "You is a default label over the attribution: an unclear line stays \
         unclear (and is counted to check), and the call's voice is Speaker 1"
    );
}

#[test]
fn with_two_voices_at_the_microphone_only_the_one_marked_as_me_is_you() {
    let lines = vec![
        line(MICROPHONE, 0, said(1), &[(1, 1.0)]),
        line(MICROPHONE, 5, said(3), &[(3, 1.0)]),
        line(SYSTEM, 10, said(2), &[(2, 1.0)]),
    ];
    let speakers = [(1, MICROPHONE), (2, SYSTEM), (3, MICROPHONE)];
    assert_eq!(
        labels(&lines, file(&lines, &speakers, Vec::new())),
        ["Speaker 1", "Speaker 3", "Speaker 2"],
        "nobody is guessed to be the user"
    );
    assert_eq!(
        labels(
            &lines,
            file(&lines, &speakers, vec![Op::Me { speaker: Some(3) }])
        ),
        ["Speaker 1", "You", "Speaker 2"]
    );
    let mut entries: Vec<TranscriptEntry> = lines.iter().map(|line| line.entry.clone()).collect();
    let voices = project(
        &Loaded::Ready(file(&lines, &speakers, vec![Op::Me { speaker: Some(3) }])),
        &mut entries,
        false,
    );
    assert!(voices.speaker(3).unwrap().me);
    assert_eq!(voices.speaker(3).unwrap().label, Label::You);
}

fn with_embedding(mut line: Line, embedding: [f32; 3]) -> Line {
    line.embedding = Some(embedding.to_vec());
    line
}

fn sounding_call() -> Vec<Line> {
    vec![
        with_embedding(line(SYSTEM, 0, said(1), &[(1, 1.0)]), [1.0, 0.0, 0.0]),
        with_embedding(line(SYSTEM, 5, said(2), &[(2, 1.0)]), [0.0, 1.0, 0.0]),
        with_embedding(
            line(SYSTEM, 10, Decision::Unclear, &[(1, 0.5), (2, 0.5)]),
            [0.1, 0.95, 0.0],
        ),
        with_embedding(
            line(SYSTEM, 15, Decision::Unclear, &[(1, 0.5), (2, 0.5)]),
            [0.05, 0.98, 0.1],
        ),
        with_embedding(
            line(SYSTEM, 20, Decision::Unclear, &[(1, 0.5), (2, 0.5)]),
            [0.7, 0.7, 0.0],
        ),
    ]
}

#[test]
fn embeddings_never_second_guess_the_engine_before_a_correction() {
    let lines = sounding_call();
    let speakers = [(1, SYSTEM), (2, SYSTEM)];
    assert_eq!(
        labels(&lines, file(&lines, &speakers, Vec::new())),
        [
            "Speaker 1",
            "Speaker 2",
            "Speaker unclear",
            "Speaker unclear",
            "Speaker unclear"
        ]
    );
}

#[test]
fn a_correction_never_names_unclear_lines_by_how_they_sound() {
    let lines = sounding_call();
    let speakers = [(1, SYSTEM), (2, SYSTEM)];
    // The user says the first unclear line is speaker 2's.
    let assigned = Op::Assign {
        lines: vec![LineRef::of(&lines[2].entry)],
        speaker: 2,
        created: false,
        words: Vec::new(),
        promote: None,
        votes: Vec::new(),
    };
    let corrected = file(&lines, &speakers, vec![assigned]);
    assert_eq!(
        labels(&lines, corrected.clone()),
        [
            "Speaker 1",
            "Speaker 2",
            "Speaker 2",
            "Speaker unclear",
            "Speaker unclear"
        ],
        "only the line the person gave is theirs; a similar-sounding unclear \
         line stays unclear (embeddings are evidence, never authority)"
    );
    let mut entries: Vec<TranscriptEntry> = lines.iter().map(|line| line.entry.clone()).collect();
    let voices = project(&Loaded::Ready(corrected), &mut entries, false);
    assert_eq!(
        voices.attribution(&entries[2]).unwrap().provenance,
        Provenance::User
    );
    assert_eq!(
        voices.attribution(&entries[3]).unwrap().provenance,
        Provenance::Model
    );
    assert_eq!(entries[3].voice, Some(Voice::Unclear));
}
