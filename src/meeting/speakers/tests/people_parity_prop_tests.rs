//! Randomized histories of remembered people and corrections: `people.json`
//! stays readable and finite, names stay unique, a cleared name beats the
//! remembered person, turned-down people survive reruns, and every reader of
//! a meeting agrees (`attribute`, the export's Markdown, the copy, and
//! whether the notes are out of date). Seeded: `HEX_SPEAKERS_PROP_SEED=<n>
//! cargo test --bin hex people_parity_prop`.

use super::super::corrections::Fix;
use super::super::export;
use super::super::people::{self, Learned, Who};
use super::super::store::Verdict;
use super::algebra_worker_prop_tests::{Rng, seed};
use super::people_tests::{EMB, PeopleFile, alice, bo, engine, links};
use super::{Meeting, call, span};
use crate::meeting::freshness::notes_freshness;
use crate::meeting::query::NotesFreshness;
use crate::meeting::{read_manifest, write_manifest};

const CASES: u64 = 150;

/// How often each property was really exercised, so a passing run is not vacuous.
#[derive(Default, Debug)]
struct Checked {
    undone: u32,
    cleared: u32,
    rejected_kept: u32,
    stale: u32,
    duplicates_refused: u32,
}

fn float(rng: &mut Rng) -> f32 {
    match rng.below(9) {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => -0.0,
        4 => 0.0,
        _ => (rng.unit() as f32) * 2.0 - 1.0,
    }
}

fn voice(rng: &mut Rng) -> Learned {
    let length = [0, 1, 4, 4, 4][rng.below(5) as usize];
    Learned {
        embedding: (0..length).map(|_| float(rng)).collect(),
        sec: if rng.chance(30) {
            float(rng) * 500.0
        } else {
            rng.below(200) as f32
        },
        model: if rng.chance(85) { EMB } else { "other" }.into(),
    }
}

/// (a) `people.json` parses as written and holds nothing but finite numbers.
fn assert_readable(file: &PeopleFile, case: u64, script: &[String]) {
    let bytes = std::fs::read(&file.store_path()).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("case {case} {script:?}: unreadable people.json: {error}"));
    for person in parsed["people"].as_array().expect("people") {
        let numbers = person["embedding"].as_array().expect("an embedding");
        assert!(
            numbers
                .iter()
                .all(|n| n.as_f64().is_some_and(f64::is_finite)),
            "case {case} {script:?}: {person}"
        );
        assert!(
            person["total_sec"].as_f64().is_some_and(f64::is_finite),
            "case {case} {script:?}: {person}"
        );
    }
    assert_eq!(
        file.store().list().len(),
        parsed["people"].as_array().unwrap().len()
    );
}

/// The transcript as the Markdown export, the copy, and `attribute` show it.
fn assert_parity(meeting: &Meeting, case: u64, script: &[String]) {
    export::refresh(&meeting.directory);
    let manifest = read_manifest(&meeting.directory).unwrap();
    let (entries, voices) = meeting.read();
    let section = crate::meeting::markdown::render_transcript_section(&entries, &voices);
    let tail = |text: &str| {
        text[text.find("## Transcript").unwrap_or(0)..]
            .trim()
            .to_string()
    };
    let copy = crate::meeting::delta::speakers_copy(&meeting.directory, &manifest).unwrap();
    assert_eq!(
        tail(&copy),
        section.trim(),
        "case {case} {script:?}: copy vs attribute"
    );
    assert_eq!(
        tail(&meeting.export()),
        section.trim(),
        "case {case} {script:?}: export vs attribute"
    );
}

fn run(rng: &mut Rng, case: u64, checked: &mut Checked) {
    let people = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    let first = || engine(&[("a", 0.81), ("b", 0.40)], &[("b", 0.66), ("a", 0.45)]);
    meeting.analyze(&mut first());
    let write_notes = || {
        let mut manifest = read_manifest(&meeting.directory).unwrap();
        let (_, voices) = meeting.read();
        manifest.notes = Some(crate::meeting::notes::MeetingNotes {
            title: "Planning".into(),
            summary: "Alice will send the numbers.".into(),
            generated_at_ms: 1_760_000_200_000,
            speakers_revision: Some(voices.revision),
            people_sha256: voices.people_sha256.clone(),
            ..Default::default()
        });
        write_manifest(&meeting.directory, &manifest).unwrap();
        meeting.labels()
    };
    let mut noted = write_notes();
    let mut script: Vec<String> = Vec::new();
    let mut cleared: Option<u32> = None;
    let mut before_clear: Option<Vec<String>> = None;
    for _ in 0..4 + rng.below(7) {
        let ids: Vec<u32> = meeting
            .read()
            .1
            .speakers()
            .iter()
            .map(|row| row.id)
            .collect();
        let seven = ids.first().copied().unwrap_or(1);
        let three = ids.last().copied().unwrap_or(2);
        let someone = if rng.chance(50) { seven } else { three };
        let action = rng.below(12);
        script.push(format!("{action}@{someone}"));
        let labels_before = meeting.labels();
        let rejected_before: Vec<String> = links(&meeting)
            .iter()
            .filter(|link| link.verdict == Verdict::Rejected)
            .map(|link| link.person.clone())
            .collect();
        let store = people.store();
        if !matches!(action, 6 | 9) {
            // The people moved or a correction came between: Undo restores the state before it, not this.
            before_clear = None;
        }
        match action {
            0 | 1 => {
                let who = ["a", "b"][rng.below(2) as usize];
                let _ = store.learn(Who::Person(who), &voice(rng), 100 + case);
            }
            2 => {
                let name = ["Cy", "Di", "Alice", "bo"][rng.below(4) as usize];
                let _ = store.learn(Who::Named(name), &voice(rng), 100 + case);
            }
            3 => {
                // (b) A name another person has is refused, in any case.
                let (me, other) = if rng.chance(50) {
                    ("a", "Bo")
                } else {
                    ("b", "ALICE")
                };
                let names: Vec<String> = store.list().iter().map(|p| p.name.clone()).collect();
                if store.list().iter().any(|p| p.id == me)
                    && names.iter().any(|n| n.eq_ignore_ascii_case(other))
                {
                    assert!(
                        store.rename(me, other).is_err(),
                        "case {case} {script:?}: duplicate accepted"
                    );
                    checked.duplicates_refused += 1;
                }
                let _ = store.rename(me, ["Zed", "Ana"][rng.below(2) as usize]);
            }
            4 => {
                let _ = store.forget(["a", "b"][rng.below(2) as usize]);
            }
            5 => {
                if super::super::reject_in(&meeting.directory, someone).is_ok() {
                    script.push("rejected".into());
                }
            }
            6 => {
                before_clear = meeting
                    .fix(Fix::ClearName { speaker: someone })
                    .ok()
                    .map(|_| labels_before.clone());
                cleared = Some(someone);
            }
            7 => {
                let _ = meeting.fix(Fix::Rename {
                    speaker: someone,
                    name: "Eve".into(),
                    remember: false,
                });
                cleared = None;
            }
            8 => {
                let _ = meeting.fix(Fix::Merge {
                    from: seven,
                    into: three,
                });
                cleared = None;
            }
            9 => {
                let _ = meeting.fix(Fix::Undo);
                cleared = None;
            }
            10 => {
                // A rerun that numbers the voices otherwise, hearing the same time.
                let mut again = first();
                again.system = vec![
                    span(0, 2_000, 5),
                    span(4_000, 6_000, 4),
                    span(10_000, 12_000, 5),
                ];
                again.voices[0].voice = 5;
                again.voices[1].voice = 4;
                again.extra.voices[0].voice = 5;
                again.extra.voices[1].voice = 4;
                meeting.analyze(&mut again);
                // (d) A turned-down person is still turned down: the voice kept its time.
                let after: Vec<String> = links(&meeting)
                    .iter()
                    .filter(|link| link.verdict == Verdict::Rejected)
                    .map(|link| link.person.clone())
                    .collect();
                for person in &rejected_before {
                    assert!(
                        after.contains(person),
                        "case {case} {script:?}: {person} lost its Not them"
                    );
                    checked.rejected_kept += 1;
                }
            }
            _ => noted = write_notes(),
        }
        assert_readable(&people, case, &script);
        let (_, voices) = meeting.read();
        // (c) A cleared name beats the remembered person, whatever people.json does.
        if let Some(speaker) = cleared {
            if let Some(row) = voices.speaker(speaker) {
                assert!(
                    row.name.is_none(),
                    "case {case} {script:?}: overlay beat ClearName: {:?}",
                    row.name
                );
                checked.cleared += 1;
            }
        }
        // (c) Undo of a ClearName restores what was there.
        if action == 9 {
            if let Some(labels) = before_clear.take() {
                assert_eq!(
                    meeting.labels(),
                    labels,
                    "case {case} {script:?}: Undo of ClearName"
                );
                checked.undone += 1;
            }
        }
        // (e) Every reader agrees, and the notes know when who said what moved.
        assert_parity(&meeting, case, &script);
        if meeting.labels() != noted
            || voices.people_sha256
                != read_manifest(&meeting.directory)
                    .unwrap()
                    .notes
                    .unwrap()
                    .people_sha256
        {
            let manifest = read_manifest(&meeting.directory).unwrap();
            assert_eq!(
                notes_freshness(&voices, manifest.notes.as_ref().unwrap()),
                NotesFreshness::Stale,
                "case {case} {script:?}: notes still current after the speakers moved"
            );
            checked.stale += 1;
        }
    }
    let _ = people::FILE;
}

#[test]
fn people_corrections_reruns_and_every_reader_agree_over_random_histories() {
    let mut rng = Rng::new(seed() ^ 0x2);
    let mut checked = Checked::default();
    for case in 0..CASES {
        run(&mut rng, case, &mut checked);
    }
    eprintln!("{checked:?}");
    assert!(
        checked.undone > 0
            && checked.cleared > 0
            && checked.rejected_kept > 0
            && checked.stale > 0
            && checked.duplicates_refused > 0,
        "{checked:?}"
    );
}
