//! The identity model under reruns: the review's sequences (B1), run through
//! the real corrections, store, job, and projection, with Undo of each step.

use super::super::corrections::{Fix, Target};
use super::super::store::{self, Loaded, QuestionKind};
use super::{FakeEngine, Meeting, entry, key, span};
use crate::meeting::{MeetingSource, TranscriptEntry};

const SYSTEM: MeetingSource = MeetingSource::System;

/// `count` call lines, ten seconds apart.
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

/// An engine that hears voice `voices[i]` on line `i`.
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

fn next_speaker(meeting: &Meeting) -> u32 {
    match store::load(&meeting.directory) {
        Loaded::Ready(file) => file.next_speaker,
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_identical_rerun_keeps_a_merge_and_undo_still_takes_it_back() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 2]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 1 }).unwrap();
    assert_eq!(meeting.labels(), ["Alice", "Alice"]);
    meeting.analyze(&mut hearing(&[1, 2]));
    assert_eq!(
        meeting.labels(),
        ["Alice", "Alice"],
        "the rerun changes nothing"
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Alice", "Speaker 2"],
        "Undo takes the merge back"
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "Speaker 2"],
        "and then the name"
    );
}

#[test]
fn an_identical_rerun_keeps_a_split_to_its_lines_and_undo_restores_them() {
    let meeting = Meeting::new(&lines(3));
    meeting.analyze(&mut hearing(&[1, 1, 1]));
    let entries = meeting.entries();
    meeting
        .fix(Fix::Split {
            speaker: 1,
            lines: entries[..2].iter().map(key).collect(),
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Speaker 2", "Speaker 2", "Speaker 1"]);
    meeting.analyze(&mut hearing(&[1, 1, 1]));
    assert_eq!(
        meeting.labels(),
        ["Speaker 2", "Speaker 2", "Speaker 1"],
        "the split keeps exactly the lines the user chose"
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "Speaker 1", "Speaker 1"]);
}

#[test]
fn a_rename_merge_and_new_speaker_survive_a_rerun_and_undo_one_by_one() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 2, 3, 1]));
    let entries = meeting.entries();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Sarah".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 3, into: 2 }).unwrap();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[3])],
            to: Target::New,
        })
        .unwrap();
    let corrected = ["Sarah", "Speaker 2", "Speaker 2", "Speaker 4"];
    assert_eq!(meeting.labels(), corrected);
    meeting.analyze(&mut hearing(&[1, 2, 3, 1]));
    assert_eq!(
        meeting.labels(),
        corrected,
        "a rerun changes nothing the user did"
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Sarah", "Speaker 2", "Speaker 2", "Sarah"]
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Sarah", "Speaker 2", "Speaker 3", "Sarah"]
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 1"]
    );
}

#[test]
fn the_id_high_water_mark_never_goes_down_across_undo_and_rerun() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 1]));
    let entries = meeting.entries();
    let made = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::New,
        })
        .unwrap();
    assert_eq!(made.created, Some(2));
    meeting.fix(Fix::Undo).unwrap();
    // The log is empty again; the rerun must not hand id 2 out.
    meeting.analyze(&mut hearing(&[1, 1]));
    assert_eq!(next_speaker(&meeting), 3);
    let again = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::New,
        })
        .unwrap();
    assert_eq!(again.created, Some(3));
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "Speaker 2"],
        "labels don't skip"
    );
}

#[test]
fn a_rerun_numbering_the_voices_the_other_way_round_keeps_every_name() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 2, 1, 2]));
    for (speaker, name) in [(1, "Ana"), (2, "Bo")] {
        meeting
            .fix(Fix::Rename {
                speaker,
                name: name.into(),
                remember: false,
            })
            .unwrap();
    }
    meeting.analyze(&mut hearing(&[7, 3, 7, 3]));
    assert_eq!(meeting.labels(), ["Ana", "Bo", "Ana", "Bo"]);
}

/// A named voice that another engine hears as two voices: everything the
/// person confirmed as Alice keeps showing Alice (it is her confirmed
/// speech, whatever the run says), and the division is asked about, never
/// silently accepted or hidden.
#[test]
fn a_rerun_that_splits_a_named_voice_keeps_alice_and_asks_about_the_division() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 1, 1, 1]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    meeting.analyze(&mut hearing(&[5, 6, 5, 6]));
    assert_eq!(meeting.labels(), ["Alice", "Alice", "Alice", "Alice"]);
    let (_, voices) = meeting.read();
    assert_eq!(voices.review.len(), 1, "{:?}", voices.review);
    assert_eq!(voices.review[0].speaker, 1);
    let question = voices.review[0].question;
    // No: that voice is not Alice. Its speech stops being hers.
    meeting
        .fix(Fix::Answer {
            question,
            yes: false,
        })
        .unwrap();
    let labels = meeting.labels();
    assert_eq!(labels[0], "Alice");
    assert_eq!(labels[2], "Alice");
    assert!(labels[1] != "Alice" && labels[3] != "Alice", "{labels:?}");
    assert!(meeting.read().1.review.is_empty());
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Alice", "Alice", "Alice", "Alice"]);
    assert_eq!(meeting.read().1.review.len(), 1, "Undo asks again");
}

/// Two named people a new engine hears as one voice: each line keeps the
/// person confirmed there, and that voice is asked about for both.
#[test]
fn a_rerun_that_merges_two_named_voices_keeps_both_and_asks_about_both() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 2, 1, 2]));
    for (speaker, name) in [(1, "Ana"), (2, "Bo")] {
        meeting
            .fix(Fix::Rename {
                speaker,
                name: name.into(),
                remember: false,
            })
            .unwrap();
    }
    meeting.analyze(&mut hearing(&[4, 4, 4, 4]));
    assert_eq!(meeting.labels(), ["Ana", "Bo", "Ana", "Bo"]);
    let (_, voices) = meeting.read();
    let asked: Vec<u32> = voices.review.iter().map(|review| review.speaker).collect();
    assert_eq!(asked, [1, 2]);
    // "Is this voice Ana?" No: the voice's speech stops counting as Ana's.
    let question = voices.review[0].question;
    meeting
        .fix(Fix::Answer {
            question,
            yes: false,
        })
        .unwrap();
    let labels = meeting.labels();
    assert_eq!(meeting.read().1.review.len(), 1);
    assert_eq!(labels[1], "Bo");
    assert_eq!(labels[3], "Bo");
    assert!(labels[0] != "Ana" && labels[2] != "Ana", "{labels:?}");
}

/// The second review's N1, sequence A: one old voice named Alice, its first
/// line explicitly confirmed; a better engine hears that line as another
/// voice than the rest (20 / 80). Nothing she confirmed changes; the voice
/// holding the line she confirmed is hers, and the other one is asked
/// about, never silently taken from her or silently given to her.
#[test]
fn a_minority_voice_holding_the_confirmed_line_is_hers_and_the_rest_is_asked() {
    let meeting = Meeting::new(&lines(5));
    meeting.analyze(&mut hearing(&[1, 1, 1, 1, 1]));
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
            lines: vec![key(&entries[0])],
            to: Target::Speaker(1),
        })
        .unwrap();
    meeting.analyze(&mut hearing(&[2, 3, 3, 3, 3]));
    assert_eq!(meeting.labels(), ["Alice"; 5]);
    let (_, voices) = meeting.read();
    assert_eq!(voices.review.len(), 1, "{:?}", voices.review);
    assert_eq!(voices.review[0].speaker, 1);
    let (candidate, _) = voices.review[0].candidate.clone().unwrap();
    assert_ne!(
        voices.root_of(candidate),
        1,
        "asked about the majority voice"
    );
    // The minority voice took Alice's id.
    let analysis = stored(&meeting).analysis.unwrap();
    let first = analysis
        .spans
        .iter()
        .find(|span| span.start_ms == 0)
        .unwrap();
    assert_eq!(first.speaker, 1);
}

/// The same with the confirmed line far below any share threshold: one
/// line in twenty.
#[test]
fn a_confirmed_line_decides_even_when_its_voice_is_tiny() {
    let meeting = Meeting::new(&lines(20));
    meeting.analyze(&mut hearing(&[1; 20]));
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
            lines: vec![key(&entries[7])],
            to: Target::Speaker(1),
        })
        .unwrap();
    let mut voices = [3; 20];
    voices[7] = 2;
    meeting.analyze(&mut hearing(&voices));
    assert_eq!(meeting.labels(), ["Alice"; 20]);
    let (_, read) = meeting.read();
    assert_eq!(read.review.len(), 1);
    let analysis = stored(&meeting).analysis.unwrap();
    let seventh = analysis
        .spans
        .iter()
        .find(|span| span.start_ms == 70_000)
        .unwrap();
    assert_eq!(
        seventh.speaker, 1,
        "the voice of the confirmed line is hers"
    );
}

/// N1, sequence B, and the third review's F2: an unanswered question
/// survives a run that hears nothing; that run does not take Alice off her
/// confirmed lines, it asks whether the speech it did not hear is still
/// hers; a later run that hears the original voice again neither forgets
/// Alice nor drops a question.
#[test]
fn an_empty_run_keeps_alice_on_her_lines_asks_and_drops_no_question() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 1]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    meeting.analyze(&mut hearing(&[1, 2]));
    assert_eq!(meeting.labels(), ["Alice", "Alice"]);
    let asked: Vec<u64> = meeting.read().1.review.iter().map(|q| q.question).collect();
    assert_eq!(asked.len(), 1, "the divided voice is asked about");
    meeting.analyze(&mut FakeEngine::hearing(Vec::new()));
    assert_eq!(
        meeting.labels(),
        ["Alice", "Alice"],
        "F2: nothing silently lost"
    );
    let (_, voices) = meeting.read();
    let still: Vec<u64> = voices.review.iter().map(|q| q.question).collect();
    assert_eq!(still.len(), 2, "{:?}", voices.review);
    assert_eq!(
        still[0], asked[0],
        "a run that hears nothing drops no question"
    );
    assert_eq!(voices.review[1].kind, QuestionKind::Unheard);
    assert!(voices.review.iter().all(|q| q.candidate.is_none()));
    // Yes: it is still Alice; nothing changes.
    meeting
        .fix(Fix::Answer {
            question: still[1],
            yes: true,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Alice", "Alice"]);
    meeting.analyze(&mut hearing(&[1, 1]));
    let (_, voices) = meeting.read();
    assert_eq!(
        voices.review.iter().map(|q| q.question).collect::<Vec<_>>(),
        [asked[0]],
        "still asked until answered"
    );
    meeting
        .fix(Fix::Answer {
            question: asked[0],
            yes: true,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Alice", "Alice"]);
}

/// N2: two accepted merges in opposite directions. The second is refused
/// (they are already one person), so the file stays readable and Undo
/// works; a file an older build wrote with both still loads and undoes.
#[test]
fn a_merge_back_the_other_way_is_refused_and_the_file_stays_readable() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 2]));
    meeting.fix(Fix::Merge { from: 1, into: 2 }).unwrap();
    let error = meeting.fix(Fix::Merge { from: 2, into: 1 }).unwrap_err();
    assert!(
        error.to_string().contains("already the same person"),
        "{error}"
    );
    assert!(matches!(store::load(&meeting.directory), Loaded::Ready(_)));
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "Speaker 2"]);
    // The history the round-2 build accepted, written straight to disk as
    // that build wrote it (format 2).
    let Loaded::Ready(mut file) = store::load(&meeting.directory) else {
        panic!()
    };
    file.schema_version = 2;
    for correction in &mut file.corrections {
        correction.heard.clear();
    }
    for (from, into) in [(1, 2), (2, 1)] {
        file.corrections.push(store::Correction {
            at_ms: 0,
            op: store::Op::Merge {
                from,
                into,
                answers: Vec::new(),
            },
            heard: Vec::new(),
            against: None,
            legacy: false,
            raised: Vec::new(),
        });
    }
    std::fs::write(
        meeting.directory.join(store::FILE),
        serde_json::to_vec(&file).unwrap(),
    )
    .unwrap();
    assert!(matches!(store::load(&meeting.directory), Loaded::Ready(_)));
    assert_eq!(meeting.labels(), ["Speaker 2", "Speaker 2"]);
    meeting.fix(Fix::Undo).unwrap();
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "Speaker 2"]);
}

/// N3: a line given to a new speaker, then split in two by a transcript
/// edit, and the meeting told apart again: the assignment is not applied by
/// timing, and not dropped either; it is listed with its words until the
/// person gives the new lines to that speaker or lets it go.
#[test]
fn a_given_line_the_transcript_splits_is_asked_about_not_dropped() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 1]));
    let entries = meeting.entries();
    let made = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::New,
        })
        .unwrap()
        .created
        .unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: made,
            name: "Guest".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "Guest"]);
    let resplit = [
        entries[0].clone(),
        entry(SYSTEM, 10_000, 14_000, "line"),
        entry(SYSTEM, 14_000, 19_000, "1"),
    ];
    meeting.rewrite_transcript(&resplit);
    meeting.analyze(&mut hearing(&[1, 1]));
    let (_, voices) = meeting.read();
    assert_eq!(voices.orphans.len(), 1, "{:?}", voices.orphans);
    let orphan = &voices.orphans[0];
    assert_eq!(orphan.words.as_deref(), Some("line 1"));
    assert_eq!(orphan.label.english(), "Guest");
    assert_eq!(orphan.now.len(), 2);
    meeting
        .fix(Fix::Settle {
            line: orphan.line.clone(),
            lines: orphan.now.clone(),
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "Guest", "Guest"]);
    assert!(meeting.read().1.orphans.is_empty());
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.read().1.orphans.len(), 1, "Undo asks again");
}

#[test]
fn an_unconfirmed_voice_follows_the_new_grouping_without_asking() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 1, 2, 2]));
    meeting.analyze(&mut hearing(&[1, 1, 1, 2]));
    let (_, voices) = meeting.read();
    assert!(voices.review.is_empty(), "nobody confirmed anything");
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "Speaker 1", "Speaker 1", "Speaker 2"]
    );
}

#[test]
fn a_speaker_the_user_made_is_never_taken_over_by_a_voice() {
    let meeting = Meeting::new(&lines(3));
    meeting.analyze(&mut hearing(&[1, 1, 1]));
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0]), key(&entries[1])],
            to: Target::New,
        })
        .unwrap();
    // A rerun hears all three as one voice, which overlaps the user's new
    // speaker most: the voice stays speaker 1, line 3 stays theirs.
    meeting.analyze(&mut hearing(&[9, 9, 9]));
    assert_eq!(meeting.labels(), ["Speaker 2", "Speaker 2", "Speaker 1"]);
}

/// The naming rules' promotion: one line fix names only its line (the
/// second review's N3); a second distinct line fix that agrees (one person
/// speaking, enough clean speech, sounding like that voice) names the whole
/// voice, recorded with the two fixes, and undoing it takes back only that.
#[test]
fn two_agreeing_line_fixes_name_a_voice_and_undo_takes_back_only_that() {
    let meeting = Meeting::new(&lines(5));
    meeting.analyze(&mut hearing(&[1, 1, 1, 2, 2]));
    // The evidence a protocol 3 engine gives each line: clean speech of its
    // voice, and how much it sounds like that voice.
    store::update(&meeting.directory, |file| {
        for line in &mut file.analysis.as_mut().unwrap().lines {
            line.clean_ms = Some(5_000);
            line.cosine = Some(0.8);
        }
        Ok(())
    })
    .unwrap();
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::New,
        })
        .unwrap();
    let ann = next_speaker(&meeting) - 1;
    meeting
        .fix(Fix::Rename {
            speaker: ann,
            name: "Ann".into(),
            remember: false,
        })
        .unwrap();
    let one = meeting.labels();
    assert_eq!(one[0], "Ann");
    assert!(one[1..].iter().all(|label| label != "Ann"), "{one:?}");
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::Speaker(ann),
        })
        .unwrap();
    let two = meeting.labels();
    assert_eq!(two[..3], ["Ann", "Ann", "Ann"], "{two:?}");
    assert!(two[3..].iter().all(|label| label != "Ann"), "{two:?}");
    let file = stored(&meeting);
    match &file.corrections.last().unwrap().op {
        store::Op::Assign {
            promote: Some(promotion),
            ..
        } => assert_eq!(promotion.lines.len(), 2),
        other => panic!("{other:?}"),
    }
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), one, "Undo takes back only the promotion");
}

/// A line fix that does not sound like its voice (a reply inside someone
/// else's turn) never promotes it.
#[test]
fn a_line_fix_that_does_not_sound_like_its_voice_names_nothing_more() {
    let meeting = Meeting::new(&lines(4));
    meeting.analyze(&mut hearing(&[1, 1, 1, 1]));
    store::update(&meeting.directory, |file| {
        for (index, line) in file.analysis.as_mut().unwrap().lines.iter_mut().enumerate() {
            line.clean_ms = Some(5_000);
            line.cosine = Some(if index == 1 { 0.3 } else { 0.8 });
        }
        Ok(())
    })
    .unwrap();
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::New,
        })
        .unwrap();
    let ann = next_speaker(&meeting) - 1;
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::Speaker(ann),
        })
        .unwrap();
    let labels = meeting.labels();
    assert_eq!(labels[0], labels[1]);
    assert_ne!(labels[2], labels[0], "{labels:?}");
}

/// Found on real audio (dxbbt through hexspk-worker): a voice's speech in
/// lines it does not decide (an unclear line it shares, a neighbour's line
/// its span edge reaches into) must not stop an identical rerun from
/// keeping every id, nor raise questions. A voice is judged by the lines
/// the run gives it.
#[test]
fn an_identical_rerun_of_voices_sharing_an_unclear_line_asks_nothing() {
    let meeting = Meeting::new(&lines(3));
    let engine = || {
        FakeEngine::hearing(vec![
            span(0, 9_000, 1),
            span(10_000, 15_500, 1),
            span(15_500, 19_000, 2),
            span(20_000, 29_000, 2),
            // Voice 2's edge reaching into Alice's line.
            span(7_500, 9_000, 2),
        ])
    };
    meeting.analyze(&mut engine());
    let first = meeting.labels();
    assert_eq!(first[1], "Speaker unclear", "{first:?}");
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 1 }).ok();
    meeting.fix(Fix::Undo).unwrap();
    let named = meeting.labels();
    let before = stored(&meeting).analysis.unwrap();
    meeting.analyze(&mut engine());
    assert_eq!(meeting.labels(), named);
    assert!(
        meeting.read().1.review.is_empty(),
        "{:?}",
        meeting.read().1.review
    );
    let after = stored(&meeting).analysis.unwrap();
    assert_eq!(
        before.speakers.iter().map(|s| s.id).collect::<Vec<_>>(),
        after.speakers.iter().map(|s| s.id).collect::<Vec<_>>(),
        "every id kept"
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), first, "Undo back to the start");
}

/// Found on real audio (dxbbt): after "same person" on two voices that
/// sound different (embeddings from one model, far apart), an identical
/// rerun keeps both voices with their own ids and asks nothing: one
/// voiceprint of the person must not veto the person's other voice.
#[test]
fn a_person_made_of_two_different_sounding_voices_survives_an_identical_rerun() {
    let meeting = Meeting::new(&lines(4));
    let engine = || {
        let mut engine = hearing(&[1, 2, 1, 2]);
        engine.voices = vec![
            super::super::engine::EngineVoice {
                voice: 1,
                embedding: Some(vec![1.0, 0.0]),
            },
            super::super::engine::EngineVoice {
                voice: 2,
                embedding: Some(vec![0.0, 1.0]),
            },
        ];
        engine.embedding_model = Some("embedder".into());
        engine
    };
    meeting.analyze(&mut engine());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Sarah".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 1 }).unwrap();
    let before = stored(&meeting).analysis.unwrap();
    meeting.analyze(&mut engine());
    assert_eq!(meeting.labels(), ["Sarah"; 4]);
    assert!(
        meeting.read().1.review.is_empty(),
        "{:?}",
        meeting.read().1.review
    );
    let after = stored(&meeting).analysis.unwrap();
    assert_eq!(
        before.speakers.iter().map(|s| s.id).collect::<Vec<_>>(),
        after.speakers.iter().map(|s| s.id).collect::<Vec<_>>()
    );
    meeting.fix(Fix::Undo).unwrap();
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    );
}

/// Found on real audio (IS1009c): two transcript lines of one track that
/// overlap (by 80 ms). Naming the voices of both and saying they are the
/// same person vouches for the shared time too, so an identical rerun keeps
/// every id, asks nothing, and both lines read the person alone.
#[test]
fn overlapping_lines_of_one_person_are_wholly_theirs_across_a_rerun() {
    let entries = vec![
        entry(SYSTEM, 0, 9_080, "line zero"),
        entry(SYSTEM, 9_000, 18_000, "line one"),
    ];
    let meeting = Meeting::new(&entries);
    let engine = || FakeEngine::hearing(vec![span(0, 9_080, 1), span(8_950, 18_000, 2)]);
    meeting.analyze(&mut engine());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Sarah".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 1 }).unwrap();
    assert_eq!(meeting.labels(), ["Sarah", "Sarah"]);
    let before = stored(&meeting).analysis.unwrap();
    meeting.analyze(&mut engine());
    assert_eq!(meeting.labels(), ["Sarah", "Sarah"]);
    assert!(
        meeting.read().1.review.is_empty(),
        "{:?}",
        meeting.read().1.review
    );
    let after = stored(&meeting).analysis.unwrap();
    assert_eq!(
        before.speakers.iter().map(|s| s.id).collect::<Vec<_>>(),
        after.speakers.iter().map(|s| s.id).collect::<Vec<_>>()
    );
}
