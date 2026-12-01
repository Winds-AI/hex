//! What a correction vouches for, after review 4: a yes covers what the
//! question presented, a confirmed line still shows a voice talking over it,
//! and a name promoted from line fixes holds only while those fixes agree.

use super::super::corrections::{Fix, Target};
use super::super::store;
use super::{FakeEngine, Meeting, entry, key, span};
use crate::meeting::{MeetingSource, TranscriptEntry};

const SYSTEM: MeetingSource = MeetingSource::System;

/// `count` call lines, ten seconds apart.
pub(super) fn lines(count: u64) -> Vec<TranscriptEntry> {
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
pub(super) fn hearing(voices: &[u32]) -> FakeEngine {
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

pub(super) fn name(meeting: &Meeting, speaker: u32, name: &str) {
    meeting
        .fix(Fix::Rename {
            speaker,
            name: name.into(),
            remember: false,
        })
        .unwrap();
}

/// Review 4, finding 1: a question raised about one line's voice is found
/// again after a rerun grew that voice over someone else's line. The card
/// still plays and links only the first line; a yes vouches for exactly
/// that, never the line it never presented, which is asked about again.
/// Undo takes the answer and that new question back together.
#[test]
fn a_yes_covers_only_what_the_question_presented_and_asks_about_the_rest() {
    let meeting = Meeting::new(&lines(3));
    meeting.analyze(&mut hearing(&[1, 1, 2]));
    name(&meeting, 1, "P1");
    meeting.analyze(&mut hearing(&[1, 2, 3]));
    let old = meeting
        .read()
        .1
        .review
        .into_iter()
        .find(|item| item.sample.iter().any(|s| s.start_ms >= 10_000))
        .unwrap();
    assert!(
        old.sample
            .iter()
            .all(|s| s.start_ms >= 10_000 && s.end_ms <= 19_000)
    );
    meeting.analyze(&mut hearing(&[1, 2, 2]));
    let (_, view) = meeting.read();
    let current = view
        .review
        .iter()
        .find(|item| item.question == old.question)
        .unwrap();
    assert_eq!(current.sample, old.sample);
    assert!(current.lines.iter().all(|line| line.start_ms < 20_000));
    let before = meeting.labels();
    let before_review = view.review.clone();
    assert_ne!(before[2], "P1");
    meeting
        .fix(Fix::Answer {
            question: old.question,
            yes: true,
        })
        .unwrap();
    let after = meeting.labels();
    assert_ne!(
        after[2], "P1",
        "the answer is scoped to what the card presented"
    );
    assert_eq!(after[..2], ["P1", "P1"]);
    let review = meeting.read().1.review;
    assert_eq!(
        review.len(),
        1,
        "the rest of the voice is asked about again"
    );
    assert_ne!(review[0].question, old.question);
    assert!(review[0].sample.iter().all(|s| s.start_ms >= 20_000));
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), before);
    assert_eq!(meeting.read().1.review, before_review);
}

/// Review 4, finding 2: P1 is confirmed on a nine-second line; a rerun hears
/// P1 throughout and a distinct voice from 4.0 to 5.5 s, also heard on the
/// next line. The line keeps P1 and shows that voice beside it (never P1
/// alone); a backchannel shorter than the naming rules' 0.2 s is not a
/// second speaker; a line the person gave P1 stays exactly P1.
#[test]
fn a_confirmed_line_still_shows_a_voice_talking_over_it() {
    let meeting = Meeting::new(&lines(2));
    meeting.analyze(&mut hearing(&[1, 2]));
    name(&meeting, 1, "P1");
    let crosstalk = |until: u64| {
        FakeEngine::hearing(vec![
            span(0, 9_000, 1),
            span(4_000, until, 2),
            span(10_000, 19_000, 2),
        ])
    };
    meeting.analyze(&mut crosstalk(5_500));
    assert_eq!(meeting.labels(), ["P1 and Speaker 2", "Speaker 2"]);
    meeting.analyze(&mut crosstalk(4_150));
    assert_eq!(meeting.labels(), ["P1", "Speaker 2"]);
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::Speaker(1),
        })
        .unwrap();
    meeting.analyze(&mut crosstalk(5_500));
    assert_eq!(meeting.labels(), ["P1", "Speaker 2"]);
}

/// One voice over `count` lines, each with the clean speech and voiceprint
/// match the naming rules need for a line fix to vote for it.
fn one_voice_with_evidence(count: u64) -> Meeting {
    let meeting = Meeting::new(&lines(count));
    meeting.analyze(&mut hearing(&vec![1; count as usize]));
    store::update(&meeting.directory, |file| {
        for line in &mut file.analysis.as_mut().unwrap().lines {
            line.clean_ms = Some(5_000);
            line.cosine = Some(0.8);
        }
        Ok(())
    })
    .unwrap();
    meeting
}

/// Review 4, finding 3: two clean line fixes promote the voice to P1; a
/// third clean line of the same voice is given to P2. The votes on that
/// voice now disagree: it names nobody (the unchecked line is not P1's),
/// a question about it is raised, the given lines stay as given, and Undo
/// restores the earlier state exactly. A third agreeing fix in between does
/// not make the promotion durable.
#[test]
fn a_promoted_name_is_withdrawn_when_later_line_fixes_contradict_it() {
    for agreeing in [2, 3] {
        let count = agreeing + 2;
        let meeting = one_voice_with_evidence(count as u64);
        let entries = meeting.entries();
        let give = |index: usize, to| {
            meeting
                .fix(Fix::Assign {
                    lines: vec![key(&entries[index])],
                    to,
                })
                .unwrap()
        };
        let p1 = give(0, Target::New).created.unwrap();
        name(&meeting, p1, "P1");
        for index in 1..agreeing {
            give(index, Target::Speaker(p1));
        }
        assert_eq!(meeting.labels(), vec!["P1"; count]);
        let promoted = meeting.read();
        let p2 = give(agreeing, Target::New).created.unwrap();
        name(&meeting, p2, "P2");
        let labels = meeting.labels();
        let questions = meeting.read().1.review;
        let mut expected = vec!["P1"; agreeing];
        expected.push("P2");
        assert_eq!(labels[..=agreeing], expected, "given lines stay as given");
        assert_ne!(labels[count - 1], "P1", "{labels:?}");
        assert_eq!(questions.len(), 1, "{questions:?}");
        assert_eq!(questions[0].speaker, p1);
        assert_eq!(
            questions[0].candidate.as_ref().map(|(voice, _)| *voice),
            Some(1),
            "the question is about that voice"
        );
        meeting.fix(Fix::Undo).unwrap();
        meeting.fix(Fix::Undo).unwrap();
        let restored = meeting.read();
        assert_eq!(
            restored.0, promoted.0,
            "Undo restores the promotion exactly"
        );
        assert_eq!(restored.1.review, promoted.1.review);
        assert_eq!(restored.1.speakers(), promoted.1.speakers());
    }
}

/// Embeds every span as `vector` by model `model`, counting its calls.
struct FixedEmbedder {
    model: &'static str,
    vector: Vec<f32>,
    calls: std::rc::Rc<std::cell::Cell<usize>>,
}

impl super::super::evidence::LineEmbedder for FixedEmbedder {
    fn embed(
        &mut self,
        _track: &std::path::Path,
        spans: &[(f64, f64)],
    ) -> color_eyre::Result<super::super::evidence::Embedded> {
        self.calls.set(self.calls.get() + 1);
        Ok((
            Some(self.model.into()),
            vec![Some(self.vector.clone()); spans.len()],
        ))
    }
}

/// Line fixes embed with `FixedEmbedder` on this thread, or with nothing.
fn embedding_with(model: Option<&'static str>) -> std::rc::Rc<std::cell::Cell<usize>> {
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let counted = calls.clone();
    super::super::evidence::use_embedder_in_tests(model.map(|model| {
        Box::new(move || {
            Some(Box::new(FixedEmbedder {
                model,
                vector: vec![0.8, 0.6],
                calls: counted.clone(),
            })
                as Box<dyn super::super::evidence::LineEmbedder>)
        }) as Box<dyn Fn() -> Option<Box<dyn super::super::evidence::LineEmbedder>>>
    }));
    calls
}

/// One voice (embedding `[1, 0]` of model "emb") over `count` lines, each
/// with the clean speech a vote needs and, as an after-call run leaves it,
/// no cosine yet.
pub(super) fn one_voice_without_cosines(count: u64) -> Meeting {
    let meeting = Meeting::new(&lines(count));
    let mut engine = hearing(&vec![1; count as usize]);
    engine.embedding_model = Some("emb".into());
    engine.voices = vec![super::super::engine::EngineVoice {
        voice: 1,
        embedding: Some(vec![1.0, 0.0]),
    }];
    meeting.analyze(&mut engine);
    store::update(&meeting.directory, |file| {
        for line in &mut file.analysis.as_mut().unwrap().lines {
            assert_eq!(line.cosine, None);
            line.clean_ms = Some(5_000);
        }
        Ok(())
    })
    .unwrap();
    meeting
}

pub(super) fn cosines(meeting: &Meeting) -> Vec<Option<f32>> {
    store::load(&meeting.directory)
        .file()
        .unwrap()
        .analysis
        .as_ref()
        .unwrap()
        .lines
        .iter()
        .map(|line| line.cosine)
        .collect()
}

/// The after-call run embeds no line; a line fix computes just its own
/// lines' cosine (their clean speech against the dominant voice, one
/// embedder) and keeps it, so two agreeing fixes still promote the voice.
/// Without an embedder, another embedder's vectors, or the audio, a fix
/// still gives its lines and only casts no vote.
#[test]
fn a_line_fix_computes_only_its_own_lines_cosine_when_made() {
    let meeting = one_voice_without_cosines(3);
    let calls = embedding_with(Some("emb"));
    let entries = meeting.entries();
    let give = |index: usize, to| {
        meeting
            .fix(Fix::Assign {
                lines: vec![key(&entries[index])],
                to,
            })
            .unwrap()
    };
    let p1 = give(0, Target::New).created.unwrap();
    assert_eq!(calls.get(), 1);
    let first = cosines(&meeting);
    assert!((first[0].unwrap() - 0.8).abs() < 1e-5, "{first:?}");
    assert_eq!(first[1..], [None, None], "only the corrected line");
    name(&meeting, p1, "P1");
    give(1, Target::Speaker(p1));
    assert_eq!(calls.get(), 2);
    assert_eq!(meeting.labels(), ["P1", "P1", "P1"], "promoted");
    // A line that already has its cosine is not embedded again.
    give(0, Target::Speaker(p1));
    assert_eq!(calls.get(), 2);

    for (model, expire) in [(None, false), (Some("other"), false), (Some("emb"), true)] {
        let meeting = one_voice_without_cosines(3);
        let calls = embedding_with(model);
        if expire {
            let mut manifest = super::super::super::read_manifest(&meeting.directory).unwrap();
            manifest.audio_removed_at_ms = Some(1);
            super::super::super::write_manifest(&meeting.directory, &manifest).unwrap();
        }
        let entries = meeting.entries();
        let give = |index: usize, to| {
            meeting
                .fix(Fix::Assign {
                    lines: vec![key(&entries[index])],
                    to,
                })
                .unwrap()
        };
        let p1 = give(0, Target::New).created.unwrap();
        name(&meeting, p1, "P1");
        give(1, Target::Speaker(p1));
        assert_eq!(cosines(&meeting), [None, None, None], "{model:?} {expire}");
        let labels = meeting.labels();
        assert_eq!(labels[..2], ["P1", "P1"], "the lines are given");
        assert_ne!(labels[2], "P1", "but cast no vote: {model:?} {expire}");
        if expire {
            assert_eq!(calls.get(), 0, "expired audio is never embedded");
        }
    }
    super::super::evidence::use_embedder_in_tests(None);
}

/// Embeds only once the test lets it (`release`), so a fix can be seen
/// saved while its embedding is still under way.
struct Held {
    release: std::sync::mpsc::Receiver<()>,
}

impl super::super::evidence::LineEmbedder for Held {
    fn embed(
        &mut self,
        _track: &std::path::Path,
        spans: &[(f64, f64)],
    ) -> color_eyre::Result<super::super::evidence::Embedded> {
        let _ = self.release.recv();
        Ok((Some("emb".into()), vec![Some(vec![0.8, 0.6]); spans.len()]))
    }
}

/// Gives line `index` to `to` the way the pane does (`correct`): returns
/// what it did, the thread weighing its cosine, and what lets that
/// thread's embedding finish.
fn give_later(
    meeting: &Meeting,
    index: usize,
    to: Target,
) -> (
    super::super::Applied,
    std::thread::JoinHandle<()>,
    std::sync::mpsc::Sender<()>,
) {
    let (release, held) = std::sync::mpsc::channel();
    let mut held = Some(held);
    let (applied, weighing) = super::super::corrections::correct_later(
        &meeting.directory,
        Fix::Assign {
            lines: vec![key(&meeting.entries()[index])],
            to,
        },
        Box::new(move || {
            Some(Box::new(Held {
                release: held.take()?,
            })
                as Box<dyn super::super::evidence::LineEmbedder>)
        }),
    )
    .unwrap();
    (
        applied,
        weighing.expect("a line without its cosine is weighed after"),
        release,
    )
}

/// A line fix is saved and shown at once, before any speaker worker
/// answers (the pane never waits for one); its cosine is stored when it
/// arrives and the fix weighed again with it, so two agreeing fixes still
/// promote the voice. A cosine for an analysis replaced meanwhile is
/// dropped.
#[test]
fn a_line_fix_is_saved_at_once_and_weighed_when_its_cosine_arrives() {
    let meeting = one_voice_without_cosines(3);
    let (applied, weighing, release) = give_later(&meeting, 0, Target::New);
    let p1 = applied.created.unwrap();
    assert_eq!(cosines(&meeting), [None, None, None], "still embedding");
    assert_eq!(
        store::load(&meeting.directory)
            .file()
            .unwrap()
            .corrections
            .len(),
        1,
        "but the fix is saved"
    );
    release.send(()).unwrap();
    weighing.join().unwrap();
    let first = cosines(&meeting);
    assert!((first[0].unwrap() - 0.8).abs() < 1e-5, "{first:?}");
    assert_eq!(first[1..], [None, None]);
    name(&meeting, p1, "P1");

    let (_, weighing, release) = give_later(&meeting, 1, Target::Speaker(p1));
    let labels = meeting.labels();
    assert_eq!(labels[..2], ["P1", "P1"], "the lines are given at once");
    assert_ne!(labels[2], "P1", "no promotion before the cosine");
    release.send(()).unwrap();
    weighing.join().unwrap();
    assert_eq!(
        meeting.labels(),
        ["P1", "P1", "P1"],
        "promoted once it came"
    );
    let undone = meeting.fix(Fix::Undo).unwrap();
    assert!(undone.message.starts_with("Undid"), "{undone:?}");
    assert_eq!(
        meeting.labels(),
        ["P1", "Speaker 1", "Speaker 1"],
        "Undo takes the fix and its promotion back together"
    );

    let meeting = one_voice_without_cosines(3);
    let (_, weighing, release) = give_later(&meeting, 0, Target::New);
    let mut engine = hearing(&[1, 1, 1]);
    engine.embedding_model = Some("emb".into());
    meeting.analyze(&mut engine);
    release.send(()).unwrap();
    weighing.join().unwrap();
    assert_eq!(
        cosines(&meeting),
        [None, None, None],
        "analysed again meanwhile"
    );
}
