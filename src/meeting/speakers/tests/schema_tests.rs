//! Schema 4: immutable generations with the authoritative pointer, the
//! provenance of corrections and questions, "keep what I confirmed", and
//! the migration from versions 1 to 3 (every confirmed fact and the whole
//! Undo history kept, provenance marked legacy, newer files read-only).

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

/// A file speakers-core-3 wrote: an analysis, a name with its evidence, a
/// line given to a new speaker, a question answered no and one still open.
const VERSION_3: &str = r#"{"schema_version":3,"revision":6,"next_speaker":4,"exported_revision":6,
"analysis":{"engine":"sortformer","transcript_sha256":"abc","finished_at_ms":1,
 "speakers":[{"id":1,"source":"system","speech_ms":18000},{"id":2,"source":"system","speech_ms":9000}],
 "lines":[{"source":"system","start_ms":0,"end_ms":9000,"text":"%L0%","decision":{"state":"speaker","speaker":1},"scores":[{"speaker":1,"share":1.0}]},
          {"source":"system","start_ms":10000,"end_ms":19000,"text":"%L1%","decision":{"state":"speaker","speaker":2},"scores":[{"speaker":2,"share":1.0}]},
          {"source":"system","start_ms":20000,"end_ms":29000,"text":"%L2%","decision":{"state":"speaker","speaker":1},"scores":[{"speaker":1,"share":1.0}]}],
 "spans":[{"source":"system","start_ms":0,"end_ms":9000,"speaker":1},{"source":"system","start_ms":10000,"end_ms":19000,"speaker":2},{"source":"system","start_ms":20000,"end_ms":29000,"speaker":1}]},
"job":{"state":"complete","at_ms":1},
"corrections":[
 {"at_ms":2,"op":"name","speaker":1,"name":"Alice","heard":[{"speaker":1,"stretches":[{"source":"system","start_ms":0,"end_ms":9000},{"source":"system","start_ms":20000,"end_ms":29000}]}]},
 {"at_ms":3,"op":"assign","lines":[{"source":"system","start_ms":10000,"end_ms":19000,"text":"%L1%"}],"speaker":3,"created":true,"words":["line 1"]},
 {"at_ms":4,"op":"answer","question":1,"yes":false}],
"questions":[{"id":1,"speaker":1,"stretches":[{"source":"system","start_ms":10000,"end_ms":19000}]},
             {"id":2,"speaker":1,"stretches":[{"source":"system","start_ms":20000,"end_ms":29000}]}],
"next_question":3}"#;

fn version_3(entries: &[TranscriptEntry]) -> String {
    let mut text = VERSION_3.to_string();
    for (index, entry) in entries.iter().enumerate() {
        text = text.replace(&format!("%L{index}%"), &store::LineRef::of(entry).text);
    }
    text
}

#[test]
fn a_version_3_file_reads_as_version_4_with_every_fact_and_undo_kept() {
    let entries = lines(3);
    let meeting = Meeting::new(&entries);
    std::fs::write(meeting.directory.join(store::FILE), version_3(&entries)).unwrap();
    let file = stored(&meeting);
    assert_eq!(file.corrections.len(), 3, "every correction kept");
    assert!(
        file.corrections
            .iter()
            .all(|c| c.legacy && c.against.is_none())
    );
    assert!(
        file.questions
            .iter()
            .all(|q| q.legacy && q.generation.is_none())
    );
    assert!(file.generations.is_empty() && file.current.is_none());
    assert_eq!(
        file.corrections[0].heard[0].stretches.len(),
        2,
        "the evidence a name carried is kept as it was"
    );
    assert_eq!(meeting.labels(), ["Alice", "Speaker 3", "Alice"]);
    // Question 2 is still open, question 1 was answered.
    let (_, voices) = meeting.read();
    assert_eq!(
        voices.review.iter().map(|q| q.question).collect::<Vec<_>>(),
        [2]
    );
    // The first write stores version 4, with the legacy marks.
    meeting
        .fix(Fix::Rename {
            speaker: 3,
            name: "Bo".into(),
            remember: false,
        })
        .unwrap();
    let written: serde_json::Value =
        serde_json::from_slice(&meeting.file_bytes(store::FILE)).unwrap();
    assert_eq!(written["schema_version"], SCHEMA_VERSION);
    assert_eq!(written["corrections"][0]["legacy"], true);
    assert!(written["corrections"][3].get("legacy").is_none());
    assert_eq!(meeting.labels(), ["Alice", "Bo", "Alice"]);
    // The whole Undo history still works, back past the migration.
    for _ in 0..4 {
        meeting.fix(Fix::Undo).unwrap();
    }
    assert_eq!(meeting.labels(), ["Speaker 1", "Speaker 2", "Speaker 1"]);
    assert!(meeting.fix(Fix::Undo).is_err());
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
    assert!(!question.legacy);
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
