//! Labs › Speakers in meetings in the Meetings pane, driven headlessly
//! through the accessibility tree (on every OS): the speaker chips and their
//! popover, a suggested person's ✓ and ×, the unclear filter, Assign
//! speaker for selected lines, and the People view.

use rune::Runtime;
use rune::accesskit::Action;

use super::super::accessibility_tests::runtime;
use super::super::platform::{MeetingRequest, PlatformHost, PlatformRequest};
use super::super::{Menu, Ui};
use super::chips::Filter;
use crate::meeting::speakers::Fix;

fn settle(rt: &mut Runtime<Ui>) {
    for _ in 0..30 {
        rt.frame(1.0 / 30.0);
    }
    rt.settle_all();
    rt.frame(0.0);
}

fn press(rt: &mut Runtime<Ui>, key: &str) {
    assert!(
        rt.accessibility_action(key, Action::Click, None),
        "{key} could not be pressed"
    );
    settle(rt);
}

fn requests(rt: &Runtime<Ui>) -> Vec<MeetingRequest> {
    match &rt.state.host {
        PlatformHost::Fixture(sent) => sent
            .iter()
            .filter_map(|request| match request {
                PlatformRequest::Meeting(request) => Some(request.clone()),
                _ => None,
            })
            .collect(),
        _ => panic!("scenes record requests"),
    }
}

fn fixes(rt: &Runtime<Ui>) -> Vec<Fix> {
    requests(rt)
        .into_iter()
        .filter_map(|request| match request {
            MeetingRequest::Speakers { fix, .. } => Some(fix),
            _ => None,
        })
        .collect()
}

/// What the window says, as screen readers read it (every name,
/// description, and value), to check what it says and never says.
fn drawn(rt: &Runtime<Ui>) -> String {
    fn walk(node: &serde_json::Value, out: &mut Vec<String>) {
        for field in ["name", "description", "value"] {
            if let Some(said) = node[field].as_str() {
                out.push(said.to_owned());
            }
        }
        for child in node["children"].as_array().into_iter().flatten() {
            walk(child, out);
        }
    }
    let mut said = Vec::new();
    walk(&rt.accessibility_json(), &mut said);
    said.join("\n")
}

#[test]
fn a_suggested_person_is_confirmed_or_turned_down_from_its_chip() {
    let mut rt = runtime("meetings-speakers");
    let tree = drawn(&rt);
    assert!(tree.contains("Maybe Marcus"), "the chip offers Marcus");
    assert!(!tree.contains('%'), "no match percentage is shown");
    press(&mut rt, "suggestion-yes");
    press(&mut rt, "suggestion-no");
    assert_eq!(
        requests(&rt),
        [
            MeetingRequest::ConfirmPerson {
                id: "preview-notes".into(),
                speaker: 1
            },
            MeetingRequest::RejectPerson {
                id: "preview-notes".into(),
                speaker: 1
            },
        ]
    );
}

#[test]
fn naming_an_unnamed_speaker_remembers_its_voice_by_default() {
    let mut rt = runtime("meetings-speakers");
    press(&mut rt, "speaker1");
    assert_eq!(rt.state.open, Some(Menu::SpeakerActions(1)));
    assert!(rt.state.meetings.remember_voice, "on for Speaker 1");
    rt.state.meetings.speaker_name = rune::TextEdit::new("Sam");
    rt.invalidate();
    settle(&mut rt);
    press(&mut rt, "speaker-save");
    assert_eq!(
        fixes(&rt),
        [Fix::Rename {
            speaker: 1,
            name: "Sam".into(),
            remember: true
        }]
    );
    assert_eq!(rt.state.open, None);
    // Priya was named by hand: renaming her doesn't remember by default.
    press(&mut rt, "speaker2");
    assert!(!rt.state.meetings.remember_voice);
}

#[test]
fn a_saved_person_names_a_speaker_in_one_press_and_merge_stays_offered() {
    let mut rt = runtime("meetings-speakers");
    press(&mut rt, "speaker1");
    press(&mut rt, "pick-p-lena");
    assert_eq!(
        fixes(&rt),
        [Fix::Rename {
            speaker: 1,
            name: "Lena".into(),
            remember: true
        }]
    );
    press(&mut rt, "speaker1");
    press(&mut rt, "merge2");
    assert_eq!(fixes(&rt)[1], Fix::Merge { from: 1, into: 2 });
}

#[test]
fn the_unclear_chip_and_a_speaker_show_only_their_lines() {
    let mut rt = runtime("meetings-speakers");
    assert!(rt.find("turn0").is_some());
    press(&mut rt, "speakers-to-check");
    assert_eq!(
        rt.state.meetings.filter,
        Some(("preview-notes".into(), Filter::Unclear))
    );
    assert!(rt.find("turn7").is_some(), "the unclear line stays");
    assert!(rt.find("turn0").is_none(), "a clear line goes");
    press(&mut rt, "transcript-show-all");
    assert_eq!(rt.state.meetings.filter, None);
    press(&mut rt, "speaker2");
    press(&mut rt, "speaker-filter");
    assert_eq!(
        rt.state.meetings.filter,
        Some(("preview-notes".into(), Filter::Speaker(2)))
    );
    assert!(rt.find("turn1").is_some(), "Priya's line");
    assert!(rt.find("turn0").is_none(), "Speaker 1's line goes");
}

#[test]
fn selected_lines_are_assigned_to_a_speaker_at_once() {
    let mut rt = runtime("meetings-speakers");
    press(&mut rt, "meeting-select-lines");
    press(&mut rt, "select-turn0");
    press(&mut rt, "select-turn1");
    assert!(drawn(&rt).contains("Assign speaker…"));
    press(&mut rt, "meeting-give-lines");
    assert_eq!(rt.state.open, Some(Menu::SelectionSpeaker));
}

#[test]
fn people_show_meetings_last_seen_and_learning_without_raw_numbers() {
    let rt = runtime("meetings-people");
    let tree = drawn(&rt);
    assert!(tree.contains("6 meetings · Last seen Today"), "{tree}");
    assert!(tree.contains("3 meetings · Last seen Yesterday"));
    assert!(tree.contains("1 meeting · Last seen"));
    assert!(tree.contains("Learning voice"));
    assert_eq!(tree.matches("Learning voice").count(), 2, "only Lena");
    for raw in ["184", "96 s", "12 s", "voice profile", "%"] {
        assert!(!tree.contains(raw), "{raw} is never shown");
    }
}

#[test]
fn a_person_is_renamed_and_forgotten_from_people() {
    let mut rt = runtime("meetings-people");
    press(&mut rt, "person-rename");
    assert_eq!(
        rt.state.meetings.renaming_person.as_deref(),
        Some("p-priya")
    );
    rt.state.meetings.person_name = rune::TextEdit::new("Priya S.");
    rt.invalidate();
    settle(&mut rt);
    press(&mut rt, "person-save");
    press(&mut rt, "person-forget");
    assert_eq!(rt.state.meetings.forget_armed.as_deref(), Some("p-priya"));
    press(&mut rt, "person-confirm-forget");
    assert_eq!(
        requests(&rt),
        [
            MeetingRequest::RenamePerson {
                id: "p-priya".into(),
                name: "Priya S.".into()
            },
            MeetingRequest::ForgetPerson("p-priya".into()),
        ]
    );
}

#[test]
fn the_header_counts_people_only_while_the_lab_is_on() {
    let mut rt = runtime("meetings-speakers");
    assert!(drawn(&rt).contains("People 3"));
    rt.state.settings.labs.meeting_speakers = false;
    rt.invalidate();
    settle(&mut rt);
    assert!(!drawn(&rt).contains("People 3"));
}
