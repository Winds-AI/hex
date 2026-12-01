//! Randomized histories of speaker updates against the exported Markdown and
//! its separate notes file: the user's own edits, paths that go missing, and
//! a crash between replacing a file and recording its checksum. Seeded:
//! `HEX_SPEAKERS_PROP_SEED=<n> cargo test --bin hex export_crash_prop`.

use super::super::corrections::Fix;
use super::super::export;
use super::algebra_worker_prop_tests::{Rng, seed};
use super::repair_tests::{speakers_file, with_notes};
use super::{Meeting, call, two_voices};
use crate::meeting::{read_manifest, text_sha256, write_manifest};

const CASES: u64 = 100;

fn rename(meeting: &Meeting, names: &mut u32) -> String {
    *names += 1;
    let name = format!("Name{names}x");
    meeting
        .fix(Fix::Rename {
            speaker: 1 + (*names % 2),
            name: name.clone(),
            remember: false,
        })
        .unwrap();
    name
}

fn read(path: &std::path::Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// How often each property was really exercised, so a passing run is not vacuous.
#[derive(Default, Debug)]
struct Checked {
    crashed: u32,
    away: u32,
    primary_edits: u32,
    notes_edits: u32,
    notes_crashes: u32,
    followed: u32,
}

fn run(rng: &mut Rng, case: u64, checked: &mut Checked) {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    with_notes(&meeting, "Zephyrine will send the numbers.");
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    crate::meeting::notes_file::write_after_notes(&mut manifest, &meeting.directory, true);
    write_manifest(&meeting.directory, &manifest).unwrap();
    let primary = manifest.export_path.clone().unwrap();
    let notes = manifest.notes_export_path.clone().expect("a notes file");
    let away = meeting.directory.join("away.md");

    let (mut names, mut script) = (0_u32, Vec::new());
    let mut edited_primary: Option<String> = None;
    let mut edited_notes: Option<String> = None;
    let mut notes_gone = false;
    let mut primary_away = false;
    let mut renamed_after_notes = false;
    for step in 0..2 + rng.below(6) {
        let action = rng.below(7);
        script.push(action);
        let current = |directory| speakers_file_current(directory);
        match action {
            2 if !primary_away => {
                let text = format!("{}\nMy annotation {step}.\n", read(&primary));
                std::fs::write(&primary, &text).unwrap();
                edited_primary = Some(text);
                checked.primary_edits += 1;
            }
            3 if !notes_gone && edited_notes.is_none() => {
                let text = format!("# My own notes {step}\n");
                std::fs::write(&notes, &text).unwrap();
                edited_notes = Some(text);
                checked.notes_edits += 1;
            }
            4 if !notes_gone && edited_notes.is_none() && !primary_away => {
                // Crash between the notes file's replace and its checksum.
                let mut manifest = read_manifest(&meeting.directory).unwrap();
                let text = format!("{}\n<!-- Hex wrote this {step} -->\n", read(&notes));
                manifest.notes_export_pending = Some(text_sha256(text.as_bytes()));
                std::fs::write(&notes, &text).unwrap();
                write_manifest(&meeting.directory, &manifest).unwrap();
                checked.notes_crashes += 1;
            }
            5 if !primary_away => {
                std::fs::rename(&primary, &away).unwrap();
                primary_away = true;
            }
            6 if !notes_gone && edited_notes.is_none() => {
                std::fs::remove_file(&notes).unwrap();
                notes_gone = true;
            }
            _ => {}
        }
        if primary_away && action != 5 && rng.chance(60) {
            std::fs::rename(&away, &primary).unwrap();
            primary_away = false;
        }
        let name = rename(&meeting, &mut names);
        renamed_after_notes = true;
        export::CRASH_AFTER_REPLACE.with(|crash| crash.set(action == 1));
        export::refresh(&meeting.directory);
        export::CRASH_AFTER_REPLACE.with(|crash| crash.set(false));
        let file = current(&meeting.directory);
        if action == 1 && file.export_pending.is_some() {
            checked.crashed += 1;
        }
        // (c) A path that is away is never an export that is current.
        if primary_away {
            checked.away += 1;
            assert!(
                file.exported_revision < file.revision && file.export_error.is_some(),
                "case {case} {script:?}: marked current while missing"
            );
        }
        // (a) The user's edits stay as they are, at every step.
        if !primary_away && let Some(text) = &edited_primary {
            assert_eq!(
                &read(&primary),
                text,
                "case {case} {script:?}: primary overwritten"
            );
        }
        if let Some(text) = &edited_notes {
            assert_eq!(
                &read(&notes),
                text,
                "case {case} {script:?}: notes overwritten"
            );
        }
        if notes_gone && !primary_away {
            assert!(
                !notes.exists(),
                "case {case} {script:?}: a deleted notes file came back"
            );
        }
        let _ = name;
    }

    // Everything back, a last update, and refreshes with no crash: nothing is frozen.
    if primary_away {
        std::fs::rename(&away, &primary).unwrap();
    }
    let last = rename(&meeting, &mut names);
    export::refresh(&meeting.directory);
    export::refresh(&meeting.directory);
    let file = speakers_file(&meeting);
    assert_eq!(
        file.exported_revision, file.revision,
        "case {case} {script:?}"
    );
    assert_eq!(file.export_pending, None, "case {case} {script:?}");
    assert_eq!(file.export_error, None, "case {case} {script:?}");
    match &edited_primary {
        Some(text) => assert_eq!(&read(&primary), text, "case {case} {script:?}"),
        None => assert!(
            read(&primary).contains(&last),
            "case {case} {script:?}: Hex's own Markdown was frozen:\n{}",
            read(&primary)
        ),
    }
    match (&edited_notes, notes_gone) {
        (Some(text), _) => assert_eq!(&read(&notes), text, "case {case} {script:?}"),
        (None, true) => assert!(!notes.exists(), "case {case} {script:?}"),
        (None, false) => assert!(
            renamed_after_notes && read(&notes).contains("out of date"),
            "case {case} {script:?}: Hex's own notes file was frozen:\n{}",
            read(&notes)
        ),
    }
    if edited_primary.is_none() {
        checked.followed += 1;
    }
}

fn speakers_file_current(directory: &std::path::Path) -> super::super::store::SpeakerFile {
    super::super::store::load(directory)
        .file()
        .cloned()
        .unwrap()
}

#[test]
fn the_export_and_its_notes_file_follow_the_speakers_through_edits_missing_paths_and_crashes() {
    let mut rng = Rng::new(seed() ^ 0x4);
    let mut checked = Checked::default();
    for case in 0..CASES {
        run(&mut rng, case, &mut checked);
    }
    eprintln!("{checked:?}");
    assert!(
        checked.crashed > 0
            && checked.away > 0
            && checked.primary_edits > 0
            && checked.notes_edits > 0
            && checked.notes_crashes > 0
            && checked.followed > 0,
        "{checked:?}"
    );
}
