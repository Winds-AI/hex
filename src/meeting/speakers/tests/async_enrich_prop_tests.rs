//! Randomized interleavings of a line fix saved at once (no cosine yet), the
//! user's later edits, and the cosine arriving late (`weigh_again`), against
//! the same edits made synchronously with the cosine already there
//! (`correct_in`). Seeded: `HEX_SPEAKERS_PROP_SEED=<n> cargo test --bin hex
//! async_enrich_prop`.

use std::sync::mpsc::{Receiver, Sender, channel};

use super::super::corrections::{Fix, Target, correct_in, correct_later};
use super::super::evidence::{Embedded, LineEmbedder, use_embedder_in_tests};
use super::algebra_worker_prop_tests::{Rng, seed};
use super::evidence_tests::{hearing, lines, name, one_voice_without_cosines};
use super::{Meeting, key};

const CASES: u64 = 150;

/// Embeds every span as the unit vector whose cosine to `[1, 0]` is `cosine`,
/// once released (`gate`), or at once when there is none.
struct Embedding {
    cosine: f32,
    gate: Option<Receiver<()>>,
}

impl LineEmbedder for Embedding {
    fn embed(
        &mut self,
        _track: &std::path::Path,
        spans: &[(f64, f64)],
    ) -> color_eyre::Result<Embedded> {
        if let Some(gate) = &self.gate {
            let _ = gate.recv();
        }
        let vector = vec![self.cosine, (1.0 - self.cosine * self.cosine).sqrt()];
        Ok((Some("emb".into()), vec![Some(vector); spans.len()]))
    }
}

/// What every reader shows: labels, open questions, listed speakers.
fn view(meeting: &Meeting) -> (Vec<String>, Vec<(u32, Option<u32>)>, Vec<u32>) {
    let (_, voices) = meeting.read();
    (
        meeting.labels(),
        voices
            .review
            .iter()
            .map(|item| {
                (
                    item.speaker,
                    item.candidate.as_ref().map(|(voice, _)| *voice),
                )
            })
            .collect(),
        voices.speakers().iter().map(|speaker| speaker.id).collect(),
    )
}

fn random_fix(rng: &mut Rng, meeting: &Meeting, count: usize, made: u32) -> Fix {
    let someone = |rng: &mut Rng| 1 + rng.below(made.max(1) as u64) as u32;
    match rng.below(10) {
        0..=3 => Fix::Assign {
            lines: vec![key(&meeting.entries()[rng.below(count as u64) as usize])],
            to: if rng.chance(30) {
                Target::New
            } else {
                Target::Speaker(someone(rng))
            },
        },
        4 | 5 => Fix::Rename {
            speaker: someone(rng),
            name: ["P1", "P2", "P3"][rng.below(3) as usize].into(),
            remember: false,
        },
        6 => Fix::ClearName {
            speaker: someone(rng),
        },
        7 => Fix::Merge {
            from: someone(rng),
            into: someone(rng),
        },
        _ => Fix::Undo,
    }
}

/// One history, made twice: with the cosine at hand, and with it late.
fn run(rng: &mut Rng, case: u64, scripted: bool) {
    let count = 3 + rng.below(3) as usize;
    let cosine = [0.9_f32, 0.8, 0.8, 0.1, -0.2][rng.below(5) as usize];
    let sync = one_voice_without_cosines(count as u64);
    let late = one_voice_without_cosines(count as u64);
    let entries = sync.entries();
    assert_eq!(entries, late.entries(), "same lines");
    use_embedder_in_tests(Some(Box::new(move || {
        Some(Box::new(Embedding { cosine, gate: None }) as Box<dyn LineEmbedder>)
    })));

    // Finding 3's own script, then random edits; or random edits throughout.
    let mut script: Vec<Fix> = Vec::new();
    let mut gates: Vec<Sender<()>> = Vec::new();
    let mut weighing = Vec::new();
    let mut made = 0_u32;
    let steps = if scripted {
        if rng.chance(50) { 5 } else { 6 + rng.below(2) }
    } else {
        2 + rng.below(4)
    };
    let mut history = Vec::new();
    for step in 0..steps {
        let fix = if scripted {
            let p1 = 2;
            match step {
                0 => Fix::Assign {
                    lines: vec![key(&entries[0])],
                    to: Target::New,
                },
                1 => Fix::Rename {
                    speaker: p1,
                    name: "P1".into(),
                    remember: false,
                },
                2 => Fix::Assign {
                    lines: vec![key(&entries[1])],
                    to: Target::Speaker(p1),
                },
                3 => Fix::Assign {
                    lines: vec![key(&entries[2])],
                    to: Target::New,
                },
                4 => Fix::Rename {
                    speaker: 3,
                    name: "P2".into(),
                    remember: false,
                },
                _ => random_fix(rng, &sync, count, made),
            }
        } else {
            match step {
                0 => Fix::Assign {
                    lines: vec![key(&entries[0])],
                    to: Target::New,
                },
                _ => random_fix(rng, &sync, count, made),
            }
        };
        script.push(fix.clone());
        let now = correct_in(&sync.directory, fix.clone());
        let (release, gate) = channel();
        let mut gate = Some(gate);
        let delayed = correct_later(
            &late.directory,
            fix,
            Box::new(move || {
                Some(Box::new(Embedding {
                    cosine,
                    gate: Some(gate.take()?),
                }) as Box<dyn LineEmbedder>)
            }),
        );
        assert_eq!(now.is_ok(), delayed.is_ok(), "case {case}: {script:?}");
        if let (Ok(now), Ok((later, thread))) = (now, delayed) {
            assert_eq!(now.created, later.created, "case {case}: {script:?}");
            made = made.max(now.created.unwrap_or(0));
            history.push(now.message);
            gates.push(release);
            weighing.extend(thread);
        }
    }
    // The cosines arrive now, in the order the fixes were made.
    for gate in gates {
        let _ = gate.send(());
    }
    for thread in weighing {
        thread.join().unwrap();
    }
    use_embedder_in_tests(None);

    // (a) The same promotions, withdrawals and questions as with the cosine at hand.
    assert_eq!(
        view(&sync),
        view(&late),
        "case {case} (seed {}): {script:?}",
        seed()
    );
    // (b) Review 4, finding 3: a line of the voice given to P2 after P1's promotion
    // withdraws it, whatever landed before the cosine did.
    if scripted && script.len() == 5 && cosine >= 0.8 && history.len() == 5 {
        let labels = late.labels();
        let (_, voices) = late.read();
        {
            assert!(
                labels[3..].iter().all(|label| label != "P1"),
                "case {case}: an unchecked line was named P1 after P2 contradicted it: {labels:?}"
            );
            assert_eq!(voices.review.len(), 1, "case {case}: {labels:?}");
            assert_eq!(labels[..3], ["P1", "P1", "P2"], "case {case}: {labels:?}");
        }
    }
}

#[test]
fn a_late_cosine_weighs_a_fix_as_if_it_had_been_there_whatever_landed_meanwhile() {
    let mut rng = Rng::new(seed() ^ 0x3);
    for case in 0..CASES {
        let scripted = case % 3 == 0;
        run(&mut rng, case, scripted);
    }
}

#[test]
fn finding_three_holds_when_another_edit_lands_before_the_cosine() {
    // The script of review 4's finding 3 with every cosine arriving late.
    let meeting = one_voice_without_cosines(4);
    let entries = meeting.entries();
    let mut gates = Vec::new();
    let mut weighing = Vec::new();
    let steps = [
        Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::New,
        },
        Fix::Rename {
            speaker: 2,
            name: "P1".into(),
            remember: false,
        },
        Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::Speaker(2),
        },
        Fix::Assign {
            lines: vec![key(&entries[2])],
            to: Target::New,
        },
        Fix::Rename {
            speaker: 3,
            name: "P2".into(),
            remember: false,
        },
    ];
    for fix in steps {
        std::thread::sleep(std::time::Duration::from_millis(2));
        let (release, gate) = channel();
        let mut gate = Some(gate);
        let (_, thread) = correct_later(
            &meeting.directory,
            fix,
            Box::new(move || {
                Some(Box::new(Embedding {
                    cosine: 0.8,
                    gate: Some(gate.take()?),
                }) as Box<dyn LineEmbedder>)
            }),
        )
        .unwrap();
        gates.push(release);
        weighing.extend(thread);
    }
    for gate in gates {
        let _ = gate.send(());
    }
    for thread in weighing {
        thread.join().unwrap();
    }
    let labels = meeting.labels();
    assert_eq!(labels[..3], ["P1", "P1", "P2"], "{labels:?}");
    assert_ne!(
        labels[3], "P1",
        "the contradiction withdrew the promotion: {labels:?}"
    );
    assert_eq!(meeting.read().1.review.len(), 1);
    let _ = (hearing(&[]), lines(0), name);
}
