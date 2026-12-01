//! The naming rules (the speaker engine's `NAMING-RULES.md`, protocol 3):
//! pure functions of model evidence and the person's confirmed facts. The
//! engine holds no names; Hex applies these.
//!
//! Hex applies them inside its stricter evidence model (`identity`): a name
//! is shown only on speech the person confirmed. So rule L2 (every line of a
//! named voice shows the name) holds for the lines the facts cover; on
//! speech nobody confirmed a named voice is asked about instead of named.
//! What these functions decide on their own is which voice a set of facts
//! names ([`name_voices`]: one rename, or two agreeing line fixes; a
//! conflict names nothing) and the line evidence a fact votes with. What a
//! line shows (L1-L4) is the projection's, inside its evidence model;
//! remembered people (section 4) are `people`'s. The engine's `name_voices`
//! conformance vectors are this module's tests.

use std::collections::BTreeMap;

/// The measured constants (NAMING-RULES section 2).
pub(super) const BIND_SHARE: f32 = 0.6;
pub(super) const ONE_PERSON_SEC: f32 = 0.2;
pub(super) const MIN_CLEAN_SEC: f32 = 1.0;
pub(super) const BIND_MIN_COS: f32 = 0.55;
pub(super) const LINE_VOTES: usize = 2;

/// What a person confirmed: "this line is P" (a line fix) or "this speaker
/// is P" (a rename, made from a line of that speaker).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Fact<P> {
    pub kind: FactKind,
    pub start: f32,
    pub end: f32,
    pub person: P,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FactKind {
    Line,
    Voice,
}

/// The evidence for one fact from one analysis.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Evidence {
    /// Why it can't be compared (another embedder or dimension, a stale
    /// generation, a changed source): it votes for nothing and is a
    /// question.
    pub problem: Option<String>,
    /// The line's dominant voice (≥ 60 % of its breakdown), if any.
    pub dominant: Option<u32>,
    /// At most one voice ≥ 0.2 s in the line.
    pub one_person: bool,
    /// Seconds of the dominant voice alone in the line.
    pub clean_sec: f32,
    /// Cosine of that clean speech to the dominant voice's embedding.
    pub cos: Option<f32>,
}

/// Why a fact votes or not (V0-V3).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Why {
    Problem(String),
    NoDominantVoice,
    Rename,
    TwoPeopleInLine,
    TooLittleCleanSpeech,
    DoesNotSoundLikeTheVoice,
    LineSoundsLikeVoice,
}

/// The voice a fact votes for, and why (V1, V2, V3).
pub(super) fn vote_of<P>(fact: &Fact<P>, evidence: &Evidence) -> (Option<u32>, Why) {
    if let Some(problem) = &evidence.problem {
        return (None, Why::Problem(problem.clone()));
    }
    let Some(voice) = evidence.dominant else {
        return (None, Why::NoDominantVoice);
    };
    if fact.kind == FactKind::Voice {
        return (Some(voice), Why::Rename);
    }
    if !evidence.one_person {
        return (None, Why::TwoPeopleInLine);
    }
    let Some(cos) = evidence.cos.filter(|_| evidence.clean_sec >= MIN_CLEAN_SEC) else {
        return (None, Why::TooLittleCleanSpeech);
    };
    if cos < BIND_MIN_COS {
        return (None, Why::DoesNotSoundLikeTheVoice);
    }
    (Some(voice), Why::LineSoundsLikeVoice)
}

/// Which voice the facts name, and which are conflicts (N1-N4). A function
/// of the set of (fact, evidence) pairs: any order gives the same names and
/// conflicts. `votes` are in the facts' order; `questions` are the facts
/// whose evidence could not be compared.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Named<P> {
    pub names: BTreeMap<u32, P>,
    pub conflicts: BTreeMap<u32, Vec<P>>,
    pub votes: Vec<(Option<u32>, Why)>,
    pub questions: Vec<(f32, f32, String)>,
}

/// Two of the intervals do not overlap at all (touching ends do not
/// overlap), whatever their order: take the one that ends first; a pair
/// exists exactly when another starts at or after its end.
fn two_distinct(lines: &[(f32, f32)]) -> bool {
    let Some(first) = lines
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)))
    else {
        return false;
    };
    lines.len() >= 2 && lines.iter().any(|(start, _)| *start >= first.1)
}

pub(super) fn name_voices<P: Clone + Ord>(facts: &[Fact<P>], evidence: &[Evidence]) -> Named<P> {
    struct Votes {
        renames: usize,
        lines: Vec<(f32, f32)>,
    }
    let mut per: BTreeMap<u32, BTreeMap<P, Votes>> = BTreeMap::new();
    let mut votes = Vec::new();
    let mut questions = Vec::new();
    for (fact, evidence) in facts.iter().zip(evidence) {
        let (voice, why) = vote_of(fact, evidence);
        if let Why::Problem(problem) = &why {
            questions.push((fact.start, fact.end, problem.clone()));
        }
        votes.push((voice, why));
        let Some(voice) = voice else {
            continue;
        };
        let tally = per
            .entry(voice)
            .or_default()
            .entry(fact.person.clone())
            .or_insert(Votes {
                renames: 0,
                lines: Vec::new(),
            });
        match fact.kind {
            FactKind::Voice => tally.renames += 1,
            FactKind::Line => tally.lines.push((fact.start, fact.end)),
        }
    }
    questions.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let mut named = Named {
        names: BTreeMap::new(),
        conflicts: BTreeMap::new(),
        votes,
        questions,
    };
    for (voice, people) in per {
        if people.len() > 1 {
            named.conflicts.insert(voice, people.into_keys().collect());
            continue;
        }
        let (person, tally) = people.into_iter().next().expect("one person");
        // N1: one rename, or two line votes on distinct lines (a repeated
        // or overlapping confirmation is one).
        if tally.renames >= 1 || (LINE_VOTES == 2 && two_distinct(&tally.lines)) {
            named.names.insert(voice, person);
        }
    }
    named
}

/// The evidence a stored line gives a line fact made on it: its breakdown
/// (each voice's share of its voiced time), its clean speech and how much
/// that sounds like its dominant voice. None without a breakdown.
pub(super) fn line_evidence(line: &super::store::AnalyzedLine) -> Option<Evidence> {
    let voiced = line.voiced_ms? as f32 / 1000.0;
    let breakdown: Vec<(u32, f32)> = line
        .scores
        .iter()
        .map(|score| (score.speaker, score.share * voiced))
        .collect();
    Some(Evidence {
        problem: None,
        dominant: dominant(&breakdown),
        one_person: one_person(&breakdown),
        clean_sec: line.clean_ms.unwrap_or(0) as f32 / 1000.0,
        cos: line.cosine,
    })
}

/// The voice a line fact on `line` votes for (V1-V3), if any.
pub(super) fn line_vote(line: &super::store::AnalyzedLine) -> Option<u32> {
    let evidence = line_evidence(line)?;
    let fact = Fact {
        kind: FactKind::Line,
        start: line.line.start_ms as f32 / 1000.0,
        end: line.line.end_ms as f32 / 1000.0,
        person: (),
    };
    vote_of(&fact, &evidence).0
}

/// One person speaking: at most one voice with at least
/// [`ONE_PERSON_SEC`] in the line's breakdown.
pub(super) fn one_person(breakdown_sec: &[(u32, f32)]) -> bool {
    !breakdown_sec.is_empty()
        && breakdown_sec
            .iter()
            .filter(|(_, sec)| *sec >= ONE_PERSON_SEC)
            .count()
            <= 1
}

/// The dominant voice of a breakdown: most seconds, at least
/// [`BIND_SHARE`] of them all.
pub(super) fn dominant(breakdown_sec: &[(u32, f32)]) -> Option<u32> {
    let total: f32 = breakdown_sec.iter().map(|(_, sec)| sec).sum();
    let (voice, most) = breakdown_sec
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
    (total > 0.0 && most / total >= BIND_SHARE).then_some(voice)
}

#[cfg(test)]
mod tests {
    //! The `name_voices` conformance vectors of the engine's
    //! `tests/test_naming.py`.
    use super::*;

    fn ev(dominant: Option<u32>, one: bool, clean: f32, cos: f32) -> Evidence {
        Evidence {
            problem: None,
            dominant,
            one_person: one,
            clean_sec: clean,
            cos: Some(cos),
        }
    }
    fn good(voice: u32) -> Evidence {
        ev(Some(voice), true, 5.0, 0.8)
    }
    fn line(start: f32, end: f32, person: &str) -> Fact<String> {
        Fact {
            kind: FactKind::Line,
            start,
            end,
            person: person.into(),
        }
    }
    fn rename(start: f32, end: f32, person: &str) -> Fact<String> {
        Fact {
            kind: FactKind::Voice,
            start,
            end,
            person: person.into(),
        }
    }
    #[test]
    fn one_line_fix_names_no_voice_the_second_reviews_n3() {
        let facts = [line(26.08, 36.18, "corrected-person")];
        let named = name_voices(&facts, &[ev(Some(1), true, 10.1, 0.9339)]);
        assert!(named.names.is_empty() && named.conflicts.is_empty());
    }

    #[test]
    fn the_same_line_confirmed_twice_is_one_confirmation() {
        let facts = [
            line(10.0, 14.0, "A"),
            line(10.0, 14.0, "A"),
            line(11.0, 13.0, "A"),
        ];
        assert!(
            name_voices(&facts, &[good(1), good(1), good(1)])
                .names
                .is_empty()
        );
    }

    #[test]
    fn two_distinct_agreeing_line_fixes_that_sound_like_the_voice_name_it() {
        let facts = [line(10.0, 14.0, "A"), line(30.0, 34.0, "A")];
        let named = name_voices(&facts, &[good(1), good(1)]);
        assert_eq!(named.names, BTreeMap::from([(1, "A".to_string())]));
        let swapped = [facts[1].clone(), facts[0].clone()];
        assert_eq!(
            name_voices(&swapped, &[good(1), good(1)]).names,
            named.names
        );
    }

    #[test]
    fn a_line_fix_that_does_not_sound_like_its_voice_does_not_vote() {
        let facts = [line(10.0, 14.0, "A"), line(30.0, 34.0, "A")];
        let named = name_voices(&facts, &[ev(Some(1), true, 5.0, 0.30), good(1)]);
        assert!(named.names.is_empty());
        assert_eq!(named.votes[0].1, Why::DoesNotSoundLikeTheVoice);
    }

    #[test]
    fn two_people_or_too_little_clean_speech_does_not_vote() {
        let facts = [line(10.0, 14.0, "A"), line(30.0, 34.0, "A")];
        assert!(
            name_voices(&facts, &[ev(Some(1), false, 5.0, 0.8), good(1)])
                .names
                .is_empty()
        );
        assert!(
            name_voices(&facts, &[ev(Some(1), true, 0.6, 0.8), good(1)])
                .names
                .is_empty()
        );
    }

    #[test]
    fn one_rename_names_the_voice() {
        let facts = [rename(5.0, 8.0, "B")];
        // A rename always votes for its line's dominant voice.
        let named = name_voices(&facts, &[ev(Some(2), false, 5.0, 0.1)]);
        assert_eq!(named.names, BTreeMap::from([(2, "B".to_string())]));
    }

    #[test]
    fn facts_that_disagree_name_nothing_and_raise_a_question() {
        let facts = [rename(5.0, 8.0, "A"), rename(50.0, 58.0, "B")];
        let named = name_voices(&facts, &[good(2), good(2)]);
        assert!(named.names.is_empty());
        assert_eq!(
            named.conflicts,
            BTreeMap::from([(2, vec!["A".to_string(), "B".to_string()])])
        );
    }

    #[test]
    fn a_fact_whose_line_has_no_dominant_voice_does_not_vote() {
        let named = name_voices(&[rename(5.0, 8.0, "B")], &[Evidence::default()]);
        assert!(named.names.is_empty());
        assert_eq!(named.votes[0].1, Why::NoDominantVoice);
    }

    #[test]
    fn dominant_and_one_person_follow_the_breakdown() {
        assert_eq!(dominant(&[(1, 3.0), (2, 1.0)]), Some(1));
        assert_eq!(dominant(&[(1, 1.1), (2, 1.0)]), None);
        assert!(one_person(&[(1, 3.0), (2, 0.1)]));
        assert!(!one_person(&[(1, 3.0), (2, 0.3)]));
        assert!(!one_person(&[]));
    }

    /// The engine's portable vectors (`tests/naming_vectors.json`, copied
    /// beside these tests): every order of every permutable vector gives the
    /// same result.
    #[test]
    fn the_engines_portable_vectors_hold_in_every_order() {
        use serde_json::Value;
        let vectors: Vec<Value> =
            serde_json::from_str(include_str!("tests/naming_vectors.json")).unwrap();
        let num = |value: &Value| value.as_f64().unwrap() as f32;
        let fact = |value: &Value| Fact {
            kind: if value["kind"] == "voice" {
                FactKind::Voice
            } else {
                FactKind::Line
            },
            start: num(&value["start"]),
            end: num(&value["end"]),
            person: value["person"].as_str().unwrap().to_string(),
        };
        let evidence = |value: &Value| Evidence {
            problem: value["problem"].as_str().map(str::to_string),
            dominant: value["dominant"].as_u64().map(|voice| voice as u32),
            one_person: value["one_person"].as_bool().unwrap_or(false),
            clean_sec: value["clean_sec"].as_f64().unwrap_or(0.0) as f32,
            cos: value["cos"].as_f64().map(|cos| cos as f32),
        };
        fn orders(n: usize) -> Vec<Vec<usize>> {
            if n == 0 {
                return vec![Vec::new()];
            }
            let mut out = Vec::new();
            for rest in orders(n - 1) {
                for at in 0..=rest.len() {
                    let mut order = rest.clone();
                    order.insert(at, n - 1);
                    out.push(order);
                }
            }
            out
        }
        let mut ran = 0;
        for vector in &vectors {
            let name = vector["name"].as_str().unwrap();
            let facts: Vec<Fact<String>> = vector["facts"]
                .as_array()
                .unwrap()
                .iter()
                .map(fact)
                .collect();
            let all = if vector["permute"] == true {
                orders(facts.len())
            } else {
                vec![(0..facts.len()).collect()]
            };
            for order in all {
                let ordered: Vec<Fact<String>> = order.iter().map(|i| facts[*i].clone()).collect();
                match vector["fn"].as_str().unwrap() {
                    "name_voices" => {
                        let given: Vec<Evidence> = vector["evidence"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(evidence)
                            .collect();
                        let ordered_evidence: Vec<Evidence> =
                            order.iter().map(|i| given[*i].clone()).collect();
                        let named = name_voices(&ordered, &ordered_evidence);
                        let expect = &vector["expect"];
                        let names: BTreeMap<String, String> = named
                            .names
                            .iter()
                            .map(|(voice, person)| (voice.to_string(), person.clone()))
                            .collect();
                        let want: BTreeMap<String, String> =
                            serde_json::from_value(expect["names"].clone()).unwrap();
                        assert_eq!(names, want, "{name} {order:?}");
                        let conflicts: BTreeMap<String, Vec<String>> = named
                            .conflicts
                            .iter()
                            .map(|(voice, people)| (voice.to_string(), people.clone()))
                            .collect();
                        let want: BTreeMap<String, Vec<String>> =
                            serde_json::from_value(expect["conflicts"].clone()).unwrap();
                        assert_eq!(conflicts, want, "{name} {order:?}");
                        if let Some(questions) = expect["questions"].as_array() {
                            let got: Vec<(f32, f32, String)> = named.questions.clone();
                            let want: Vec<(f32, f32, String)> = questions
                                .iter()
                                .map(|q| {
                                    (
                                        num(&q["start"]),
                                        num(&q["end"]),
                                        q["reason"].as_str().unwrap().into(),
                                    )
                                })
                                .collect();
                            assert_eq!(got, want, "{name} {order:?}");
                        }
                    }
                    other => panic!("unknown vector function {other}"),
                }
                ran += 1;
            }
        }
        assert!(ran >= 8, "{ran} vector runs");
    }
}
