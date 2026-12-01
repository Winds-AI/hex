//! Schema 4: immutable generations with the authoritative pointer, the
//! provenance of corrections and questions, "keep what I confirmed", older
//! development formats not read, and newer files read-only.

use super::super::corrections::Fix;
use super::super::store::{self, GENERATIONS_KEPT, Loaded, Op, QuestionKind, SCHEMA_VERSION};
use super::{FakeEngine, Meeting, entry, span};
use crate::meeting::{MeetingSource, TranscriptEntry};

const SYSTEM: MeetingSource = MeetingSource::System;

fn lines(count: u64) -> Vec<TranscriptEntry> {
    (0..count)
        .map(|index| {
            entry(
                SYSTEM,
                index * 10_000,
                index * 10_000 + 9_000,
                &format!("line {index}"),
            )
        })
        .collect()
}

fn hearing(voices: &[u32]) -> FakeEngine {
    FakeEngine::hearing(
        voices
            .iter()
            .enumerate()
            .map(|(index, voice)| {
                let start = index as u64 * 10_000;
                span(start, start + 9_000, *voice)
            })
            .collect(),
    )
}

fn stored(meeting: &Meeting) -> store::SpeakerFile {
    match store::load(&meeting.directory) {
        Loaded::Ready(file) => file,
        other => panic!("{other:?}"),
    }
}

/// Versions 1-3 were internal development formats that never shipped: such
/// a file is not read, not guessed at and not overwritten, like a damaged
/// one.
#[test]
fn a_file_from_before_version_4_is_left_as_it_is_and_never_read() {
    let entries = lines(2);
    let meeting = Meeting::new(&entries);
    for version in 1..SCHEMA_VERSION {
        let old = format!(
            r#"{{"schema_version":{version},"revision":2,"next_speaker":2,
"analysis":{{"engine":"sortformer","transcript_sha256":"abc","finished_at_ms":1,
 "speakers":[{{"id":1,"source":"system","speech_ms":9000}}],"lines":[]}},
"corrections":[{{"at_ms":2,"op":"name","speaker":1,"name":"Alice"}}]}}"#
        );
        std::fs::write(meeting.directory.join(store::FILE), &old).unwrap();
        let Loaded::Unreadable(why) = store::load(&meeting.directory) else {
            panic!("version {version} should not be read");
        };
        assert!(why.contains(&format!("format {version}")), "{why}");
        assert_eq!(meeting.labels(), ["Them", "Them"], "no name from it");
        assert!(matches!(
            meeting.read().1.state,
            super::super::projection::State::Ignored(_)
        ));
        assert!(
            meeting
                .fix(Fix::Rename {
                    speaker: 1,
                    name: "Bo".into(),
                    remember: false,
                })
                .is_err()
        );
        meeting.analyze(&mut hearing(&[1, 2]));
        assert_eq!(
            meeting.file_bytes(store::FILE),
            old.as_bytes(),
            "version {version} never overwritten"
        );
    }
}

#[test]
fn a_file_from_a_newer_hex_is_read_only() {
    let entries = lines(1);
    let meeting = Meeting::new(&entries);
    std::fs::write(
        meeting.directory.join(store::FILE),
        format!(
            r#"{{"schema_version":{},"revision":1,"next_speaker":1}}"#,
            SCHEMA_VERSION + 1
        ),
    )
    .unwrap();
    assert!(matches!(store::load(&meeting.directory), Loaded::Newer(5)));
    let before = meeting.file_bytes(store::FILE);
    assert!(
        meeting
            .fix(Fix::Rename {
                speaker: 1,
                name: "Alice".into(),
                remember: false,
            })
            .is_err()
    );
    assert_eq!(meeting.file_bytes(store::FILE), before, "never overwritten");
}

#[test]
fn every_run_is_an_immutable_generation_and_facts_say_what_they_saw() {
    let meeting = Meeting::new(&lines(3));
    meeting.analyze(&mut hearing(&[1, 2, 1]));
    let first = stored(&meeting);
    let id = first.current.clone().unwrap();
    assert_eq!(first.generations.len(), 1);
    let generation = &first.generations[0];
    assert_eq!(generation.id, id);
    // The raw proposal keeps the engine's own voice numbers and span ids.
    assert_eq!(
        generation.tracks[0]
            .spans
            .iter()
            .map(|span| (span.sid, span.voice))
            .collect::<Vec<_>>(),
        [(1, 1), (2, 2), (3, 1)]
    );
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(
        stored(&meeting).corrections[0].against.as_deref(),
        Some(id.as_str())
    );
    // A rerun that divides Alice: a new generation; the earlier one is kept
    // unchanged; the question says which generation and voice it is about.
    meeting.analyze(&mut hearing(&[7, 8, 9]));
    let second = stored(&meeting);
    assert_eq!(second.generations.len(), 2);
    assert_eq!(second.generations[0], *generation, "never changed");
    let now = second.current.clone().unwrap();
    assert_ne!(now, id);
    let question = second.questions.last().unwrap();
    assert_eq!(question.generation.as_deref(), Some(now.as_str()));
    assert_eq!(question.kind, QuestionKind::Voice);
    assert!(question.voice.is_some_and(|voice| voice.voice == 9));
    // Only the latest few are kept.
    for _ in 0..GENERATIONS_KEPT + 2 {
        meeting.analyze(&mut hearing(&[1, 2, 1]));
    }
    let file = stored(&meeting);
    assert_eq!(file.generations.len(), GENERATIONS_KEPT);
    assert_eq!(file.generations.last().unwrap().id, file.current.unwrap());
}

#[test]
fn keep_what_i_confirmed_closes_exactly_the_questions_seen_and_undo_reopens_them() {
    let meeting = Meeting::new(&lines(6));
    meeting.analyze(&mut hearing(&[1, 1, 1, 1, 1, 1]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    // A run that divides her three ways: two questions.
    meeting.analyze(&mut hearing(&[2, 3, 4, 2, 3, 4]));
    let (_, voices) = meeting.read();
    let seen: Vec<u64> = voices.review.iter().map(|q| q.question).collect();
    assert_eq!(seen.len(), 2, "{:?}", voices.review);
    let labels = meeting.labels();
    meeting
        .fix(Fix::Resolve {
            questions: seen.clone(),
        })
        .unwrap();
    assert!(meeting.read().1.review.is_empty());
    assert_eq!(meeting.labels(), labels, "nothing confirmed changes");
    let file = stored(&meeting);
    assert!(matches!(
        &file.corrections.last().unwrap().op,
        Op::Resolve { questions } if *questions == seen
    ));
    // The same division again asks nothing new.
    meeting.analyze(&mut hearing(&[2, 3, 4, 2, 3, 4]));
    assert!(meeting.read().1.review.is_empty());
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting
            .read()
            .1
            .review
            .iter()
            .map(|q| q.question)
            .collect::<Vec<_>>(),
        seen,
        "Undo reopens exactly those questions"
    );
    // A question that is no longer open can't be closed in a batch.
    meeting
        .fix(Fix::Answer {
            question: seen[0],
            yes: true,
        })
        .unwrap();
    assert!(meeting.fix(Fix::Resolve { questions: seen }).is_err());
}

/// Writes a small version 4 file through the real code, as a worked
/// example: `HEX_SPEAKERS_EXAMPLE=<path> cargo test schema_worked_example
/// -- --ignored`. A run; Alice named; a line given to her; a second run that
/// divides her and hears nothing in one of her lines; one question answered
/// no, the rest closed with "keep what I confirmed".
#[test]
#[ignore = "writes a worked example where HEX_SPEAKERS_EXAMPLE says"]
fn schema_worked_example() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 1, 2, 1]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![super::key(&entries[0])],
            to: super::super::corrections::Target::Speaker(1),
        })
        .unwrap();
    meeting.analyze(&mut FakeEngine::hearing(vec![
        span(0, 9_000, 4),
        span(10_000, 19_000, 5),
        span(20_000, 29_000, 6),
    ]));
    let (_, voices) = meeting.read();
    let questions: Vec<u64> = voices.review.iter().map(|q| q.question).collect();
    meeting
        .fix(Fix::Answer {
            question: questions[0],
            yes: false,
        })
        .unwrap();
    let rest: Vec<u64> = meeting.read().1.review.iter().map(|q| q.question).collect();
    if !rest.is_empty() {
        meeting.fix(Fix::Resolve { questions: rest }).unwrap();
    }
    let path = std::env::var("HEX_SPEAKERS_EXAMPLE").unwrap();
    let value: serde_json::Value =
        serde_json::from_slice(&meeting.file_bytes(store::FILE)).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
    std::fs::write(
        format!("{path}.labels.txt"),
        format!("{:?}\n", meeting.labels()),
    )
    .unwrap();
}
