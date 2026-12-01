//! Labs › Speakers in meetings, in the Meetings pane: turns read the labels
//! of the meeting's speakers (`meeting::speakers`, the projection every
//! reader uses), and the user fixes a mistake where they see it: a turn's
//! name gives that turn to someone else, a speaker's chip (`chips`) renames
//! it, says it is the same person as another, clears its name, or marks it
//! as the user, selected lines go to a speaker or a new one, and Undo takes
//! the latest correction back, even after the meeting was closed.

use super::*;
use crate::history::playback::Playback;
use crate::meeting::speakers::{
    AUDIO_GONE, Fix, Orphan, QuestionKind, ReviewItem, State, Stretch, Target, UndoKind,
};
use crate::meeting::{Label, MeetingSource, Voice};

/// A label as the pane shows it, translated; a name stays as typed.
pub(super) fn label_text(label: &Label) -> String {
    match label {
        Label::You => tr("You").into(),
        Label::Them => tr("Them").into(),
        Label::Imported => tr("Speaker").into(),
        Label::Named(name) => name.clone(),
        Label::Numbered(number) => tr_fill("Speaker {}", &number.to_string()),
        Label::Unclear => tr("Speaker unclear").into(),
        Label::Overlap => tr("Overlapping speech").into(),
        Label::Multiple { members, unclear } => {
            let mut names: Vec<String> = members.iter().map(label_text).collect();
            if *unclear {
                names.push(tr("unclear speech").into());
            }
            crate::meeting::speakers::join_names(&names, tr("Several speakers"))
        }
    }
}

/// Who said a turn, as the pane shows it.
pub(super) fn label(meeting: &Meeting, turn: &Turn) -> String {
    // A line of several speakers names them, from its attribution.
    if turn.voice == Some(Voice::Multiple)
        && let Some(found) = turn
            .entries
            .first()
            .and_then(|key| meeting.voices.attribution_at(*key))
    {
        return label_text(&Label::Multiple {
            members: found
                .candidates
                .iter()
                .map(|id| meeting.voices.label_for(*id))
                .collect(),
            unclear: found.unclear_part,
        });
    }
    label_text(&meeting.voices.label(turn.source(), turn.voice))
}

/// The pane offers corrections for every finished transcript while the Lab
/// is on and its speakers file can take them: whether or not it was ever
/// told apart, has decided speakers, a model, or audio, and while a rerun
/// is going (its result is reconciled with whatever was corrected
/// meanwhile). A file from a newer Hex, or a damaged one, stays read-only.
pub(super) fn correctable(ui: &Ui, meeting: &Meeting) -> bool {
    meeting.status == Status::Complete
        && meeting.voices.writable
        && crate::labs::Feature::MeetingSpeakers.on(&ui.settings)
}

/// A label in a menu, with the speaker's number when another speaker reads
/// the same (two people both named Sam stay tellable apart).
pub(super) fn menu_label(meeting: &Meeting, id: u32) -> String {
    let label = meeting.voices.label_for(id);
    let text = label_text(&label);
    let twin = meeting
        .voices
        .speakers()
        .iter()
        .any(|other| other.id != id && label_text(&other.label) == text);
    if twin {
        format!("{text} · #{id}")
    } else {
        text
    }
}

pub(super) fn fix(ui: &mut Ui, id: &str, fix: Fix) {
    ui.open = None;
    ask(ui, MeetingRequest::Speakers { id: id.into(), fix });
}

/// Why the meeting's speakers could not be told apart, unless a run is
/// going, or why its speakers file was left alone.
pub(super) fn error(meeting: &Meeting) -> Option<(&'static str, &'static str, &str)> {
    if meeting.speakers_running {
        return None;
    }
    if let State::Ignored(reason) = &meeting.voices.state {
        return Some((
            "speakers-ignored",
            tr("Speakers were left as they are."),
            reason.as_str(),
        ));
    }
    meeting.voices.error.as_deref().map(|error| {
        (
            "speakers-error",
            tr("Speakers could not be told apart."),
            error,
        )
    })
}

/// The Speakers section: Undo and "? N unclear" beside its heading, a
/// running analysis with its progress and Stop, each voice as a chip
/// (`chips`), then questions a rerun left. It shows whenever there is any
/// of that, so uncertainty and Undo never vanish just because no speaker
/// was decided.
pub(super) fn section(ui: &Ui, p: Paint, meeting: &Meeting, layer: &mut Vec<El>) -> Option<El> {
    let voices = &meeting.voices;
    // Live labels: nothing to name or fix until the after-call pass lands;
    // only its progress shows (the note sits above the transcript).
    if let State::Live { .. } = voices.state {
        return meeting
            .speakers_running
            .then(|| col().key("speakers").gap(8.0).child(running(p, meeting)));
    }
    let speakers = voices.speakers();
    let show = meeting.speakers_running
        || !speakers.is_empty()
        || voices.to_check() > 0
        || voices.questions() > 0
        || (voices.undo.is_some() && correctable(ui, meeting))
        || matches!(voices.state, State::NeedsRefresh { .. });
    if !show {
        return None;
    }
    let mut block = col()
        .key("speakers")
        .gap(8.0)
        .child(super::chips::header(ui, p, meeting));
    if meeting.speakers_running {
        block = block.child(running(p, meeting));
    }
    if !speakers.is_empty() {
        block = block.child(super::chips::strip(ui, p, meeting, layer));
    }
    // Questions, one at a time however many there are: a count, the
    // current one with what it needs to be answered, previous and next, and
    // a way out for all of them at once. The transcript stays right below.
    let asked = voices.questions();
    if asked > 0 {
        let at = current_question(ui, meeting);
        block = block.child(questions_header(ui, p, meeting));
        block = block.child(match voices.review.get(at) {
            Some(item) => review(ui, p, meeting, at, asked, item),
            None => orphan_card(
                ui,
                p,
                meeting,
                at,
                asked,
                &voices.orphans[at - voices.review.len()],
            ),
        });
    }
    if let Some(error) = &voices.export_error {
        block = block.child(
            text(tr_fill(
                "The exported Markdown could not follow the speakers yet: {}",
                error,
            ))
            .key("speakers-export-error")
            .font(DESCRIPTION)
            .color(p.faint())
            .wrap(),
        );
    }
    if let State::NeedsRefresh { .. } = meeting.voices.state {
        block = block.child(
            text(tr(
                "The transcript changed since the speakers were told apart; some lines have no speaker.",
            ))
            .key("speakers-stale")
            .font(DESCRIPTION)
            .color(p.faint())
            .wrap(),
        );
    }
    Some(block)
}

/// Above a transcript showing live labels: that they are provisional.
pub(super) fn live_note(p: Paint, meeting: &Meeting) -> Option<El> {
    let State::Live { .. } = &meeting.voices.state else {
        return None;
    };
    Some(
        text(tr("Live labels can change after the call ends."))
            .key("speakers-live")
            .font(DESCRIPTION)
            .color(p.faint())
            .wrap(),
    )
}

/// At the live edge of a recording's transcript, where the person is
/// reading, once live labels stopped for the call: that they finish after
/// it.
pub(super) fn live_stopped(p: Paint, meeting: &Meeting) -> Option<El> {
    let State::Live { stopped: Some(_) } = &meeting.voices.state else {
        return None;
    };
    Some(
        text(tr("Speaker labels will finish after the call."))
            .key("speakers-live-stopped")
            .font(p.k.ty.small)
            .color(p.faint())
            .wrap(),
    )
}

/// A running analysis: how far it is, and Stop. What the meeting had
/// stays readable and correctable meanwhile.
fn running(p: Paint, meeting: &Meeting) -> El {
    let label = match meeting.speakers_progress {
        Some(percent) => tr_fill("Telling the speakers apart… {}%", &percent.to_string()),
        None => tr("Telling the speakers apart…").to_string(),
    };
    let id = meeting.id.clone();
    row()
        .key("speakers-running")
        .gap(8.0)
        .center_y()
        .child(Loader::new().build(p.k))
        .child(text(label).font(DESCRIPTION).color(p.faint()))
        .child(
            Button::new(tr("Stop"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    ask(ui, MeetingRequest::StopSpeakers(id.clone()));
                })
                .build(p.k)
                .key("speakers-stop"),
        )
}

/// Which sample plays: a question's voice, or a speaker's.
pub(super) fn sample_key(question: Option<u64>, speaker: u32) -> u64 {
    match question {
        Some(question) => (1 << 62) | question,
        None => u64::from(speaker),
    }
}

/// Starts the sample `key` of `meeting` from `stretches`, or stops it while
/// it plays. Expired audio says so instead of playing.
fn toggle_sample(
    ui: &mut Ui,
    meeting: &str,
    key: u64,
    folder: &std::path::Path,
    stretches: &[Stretch],
) {
    if let Some((playing, playback)) = &mut ui.meetings.sample
        && playing == meeting
        && playback.is_playing(key)
    {
        playback.stop();
        return;
    }
    let playback = match crate::meeting::speakers::sample_clip(folder, stretches) {
        Ok((path, ranges)) => {
            let waker = ui.modes.waker.clone();
            Playback::start_ranges(key, &path, ranges, move || {
                if let Some(waker) = &waker {
                    waker();
                }
            })
        }
        Err(reason) => Playback::failed(key, reason),
    };
    ui.meetings.sample = Some((meeting.to_string(), playback));
}

/// Takes a sample's answer once it ends; leaving the meeting (or the People
/// view, for a person's clip), the pane, or hiding the window ends it.
pub(in crate::rune_ui) fn poll_sample(ui: &mut Ui) -> bool {
    let visible = ui.pane == crate::rune_ui::Pane::Meetings
        && ui.window.as_ref().is_none_or(rune::AppHandle::is_visible);
    let selected = ui.meetings.selected.clone();
    let people = ui.meetings.view == View::People;
    let Some((meeting, playback)) = &mut ui.meetings.sample else {
        return false;
    };
    let answered = playback.poll();
    let shown = if meeting == super::people::PEOPLE_SAMPLE {
        people
    } else {
        !people && selected.as_deref() == Some(meeting.as_str())
    };
    if playback.playing() && (!visible || !shown) {
        playback.stop();
        return true;
    }
    answered
}

/// Play / Stop for a sample, or why it can't play ("Audio no longer
/// kept").
pub(super) fn sample_control(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    key: u64,
    stretches: &[Stretch],
) -> El {
    let shown = ui
        .meetings
        .sample
        .as_ref()
        .filter(|(playing, _)| *playing == meeting.id)
        .map(|(_, playback)| playback);
    let failed = shown.and_then(|playback| playback.error(key));
    if !meeting.audio_kept || failed == Some(AUDIO_GONE) {
        return text(tr(AUDIO_GONE))
            .key("sample-gone")
            .font(DESCRIPTION)
            .color(p.faint());
    }
    if stretches.is_empty() {
        return text(tr("No sample of this voice"))
            .key("sample-none")
            .font(DESCRIPTION)
            .color(p.faint());
    }
    let playing = shown.is_some_and(|playback| playback.is_playing(key));
    let seconds: u64 = stretches
        .iter()
        .map(Stretch::ms)
        .sum::<u64>()
        .div_ceil(1_000);
    let (id, folder, stretches) = (
        meeting.id.clone(),
        meeting.folder.clone(),
        stretches.to_vec(),
    );
    let mut line = row().key("sample").gap(6.0).center_y().child(
        Button::new(if playing {
            tr("Stop").to_string()
        } else {
            tr_fill("Play sample ({} s)", &seconds.to_string())
        })
        .variant(ButtonVariant::Ghost)
        .control_size(ControlSize::Small)
        .on_press(move |ui: &mut Ui| toggle_sample(ui, &id, key, &folder, &stretches))
        .build(p.k)
        .key("play-sample"),
    );
    if let Some(error) = failed {
        line = line.child(
            text(tr(error))
                .key("sample-error")
                .font(DESCRIPTION)
                .color(p.faint()),
        );
    }
    line
}

/// The turn that shows line `key`, by its index in the transcript.
fn turn_of(meeting: &Meeting, key: &crate::meeting::TranscriptEntryKey) -> Option<(usize, String)> {
    meeting
        .turns()
        .iter()
        .enumerate()
        .find_map(|(index, turn)| {
            let at = turn.entries.iter().position(|entry| entry == key)?;
            let words = turn
                .texts
                .get(at)
                .cloned()
                .unwrap_or_else(|| turn.text.clone());
            Some((index, words))
        })
}

/// A line or two of what the voice said, each a link to its place in the
/// transcript.
fn context(p: Paint, meeting: &Meeting, lines: &[crate::meeting::TranscriptEntryKey]) -> El {
    let mut list = col().key("context").gap(2.0);
    for (shown, key) in lines.iter().take(2).enumerate() {
        let Some((turn, words)) = turn_of(meeting, key) else {
            continue;
        };
        let mut words: String = words.chars().take(140).collect();
        if words.chars().count() == 140 {
            words.push('…');
        }
        let clock = crate::meeting::format_duration(key.start_ms);
        list = list.child(
            row()
                .key(format!("context{shown}"))
                .gap(6.0)
                .role("button")
                .label(tr("Show in transcript"))
                .focusable(true)
                .radius(p.k.radius.sm)
                .hover(p.k.c.hover)
                .on_press_tx(move |_: &mut Ui, tx: &mut Tx| {
                    tx.scroll_into_view(format!("turn{turn}"));
                })
                .child(
                    text(clock)
                        .key("clock")
                        .font(p.tabular(p.meta()))
                        .color(p.faint()),
                )
                .child(
                    text(format!("“{words}”"))
                        .key("words")
                        .font(DESCRIPTION)
                        .color(p.muted())
                        .wrap()
                        .shrink(),
                ),
        );
    }
    list
}

/// Which question is shown: the one the person moved to, kept in range as
/// questions are answered.
fn current_question(ui: &Ui, meeting: &Meeting) -> usize {
    let asked = meeting.voices.questions();
    ui.meetings
        .review_at
        .as_ref()
        .filter(|(id, _)| *id == meeting.id)
        .map_or(0, |(_, at)| *at)
        .min(asked.saturating_sub(1))
}

/// How many questions there are, and "Keep what I confirmed": closes every
/// open question shown now at once, leaving each voice nobody confirmed as a
/// new voice and changing nothing the person confirmed. Undo reopens them.
fn questions_header(ui: &Ui, p: Paint, meeting: &Meeting) -> El {
    let voices = &meeting.voices;
    let asked = voices.questions();
    let mut line = row().key("questions-header").gap(8.0).center_y().child(
        text(if asked == 1 {
            tr("1 question about who said what").to_string()
        } else {
            tr_fill("{} questions about who said what", &asked.to_string())
        })
        .key("questions-count")
        .font(DESCRIPTION)
        .color(p.muted()),
    );
    if correctable(ui, meeting) && !voices.review.is_empty() {
        let id = meeting.id.clone();
        let questions: Vec<u64> = voices.review.iter().map(|item| item.question).collect();
        line = line.child(
            Button::new(tr("Keep what I confirmed"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    ui.meetings.review_at = None;
                    fix(
                        ui,
                        &id,
                        Fix::Resolve {
                            questions: questions.clone(),
                        },
                    );
                })
                .build(p.k)
                .key("keep-confirmed"),
        );
    }
    line
}

/// "Question 2 of 3" with Previous and Next, which show the neighbouring
/// question in this same place (no scrolling to find its buttons).
fn position(p: Paint, meeting: &Meeting, index: usize, asked: usize) -> El {
    let mut line = row().key("position").gap(6.0).center_y().child(
        text(tr_named(
            "Question {at} of {all}",
            &[
                ("at", &(index + 1).to_string()),
                ("all", &asked.to_string()),
            ],
        ))
        .key("count")
        .font(p.tabular(p.meta()))
        .color(p.faint()),
    );
    if asked > 1 {
        let (next, previous) = ((index + 1) % asked, (index + asked - 1) % asked);
        let (here, there) = (meeting.id.clone(), meeting.id.clone());
        line = line
            .child(
                Button::new(tr("Previous"))
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press_tx(move |ui: &mut Ui, tx: &mut Tx| {
                        ui.meetings.review_at = Some((here.clone(), previous));
                        tx.scroll_into_view("speaker-review".to_string());
                    })
                    .build(p.k)
                    .key("previous-question"),
            )
            .child(
                Button::new(tr("Next question"))
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press_tx(move |ui: &mut Ui, tx: &mut Tx| {
                        ui.meetings.review_at = Some((there.clone(), next));
                        tx.scroll_into_view("speaker-review".to_string());
                    })
                    .build(p.k)
                    .key("next-question"),
            );
    }
    line
}

/// "Is Speaker 7 Alice?": a voice holding speech the person vouched for as
/// a confirmed speaker's, which a run could not give them without guessing.
/// The person gets what they need to decide: a sample of that voice alone,
/// where it speaks (each line a link into the transcript), and the next
/// question.
fn review(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    index: usize,
    asked: usize,
    item: &ReviewItem,
) -> El {
    let who = label_text(&item.label);
    let voice = match &item.candidate {
        Some((candidate, _)) => menu_label(meeting, *candidate),
        None => tr("A voice the latest analysis didn't hear").to_string(),
    };
    let question = match item.kind {
        QuestionKind::Voice => tr_named(
            "Is {voice} {name}? The analysis couldn't tell.",
            &[("voice", &voice), ("name", &who)],
        ),
        QuestionKind::Unheard => tr_named(
            "You confirmed this as {name}, but the latest analysis heard no one here or couldn't tell who. Is it still {name}?",
            &[("name", &who)],
        ),
    };
    let mut block = col()
        .key("speaker-review")
        .gap(4.0)
        .child(position(p, meeting, index, asked))
        .child(
            text(question)
                .key("question")
                .font(DESCRIPTION)
                .color(p.muted())
                .wrap(),
        )
        .child(sample_control(
            ui,
            p,
            meeting,
            sample_key(Some(item.question), item.speaker),
            &item.sample,
        ))
        .child(context(p, meeting, &item.lines));
    if correctable(ui, meeting) {
        let question = item.question;
        let (same, apart) = (meeting.id.clone(), meeting.id.clone());
        block = block.child(
            row()
                .key("answer")
                .gap(6.0)
                .center_y()
                .child(
                    Button::new(match item.kind {
                        QuestionKind::Voice => tr_fill("Is {}", &who),
                        QuestionKind::Unheard => tr_fill("Still {}", &who),
                    })
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(move |ui: &mut Ui| {
                        fix(
                            ui,
                            &same,
                            Fix::Answer {
                                question,
                                yes: true,
                            },
                        );
                    })
                    .build(p.k)
                    .key("same"),
                )
                .child(
                    Button::new(tr("Not them"))
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            fix(
                                ui,
                                &apart,
                                Fix::Answer {
                                    question,
                                    yes: false,
                                },
                            );
                        })
                        .build(p.k)
                        .key("apart"),
                ),
        );
    }
    block
}

/// A line the person gave someone that the transcript has since split or
/// rewritten: its words, where it is now, and give the new lines to that
/// speaker or let it go.
fn orphan_card(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    index: usize,
    asked: usize,
    orphan: &Orphan,
) -> El {
    let who = label_text(&orphan.label);
    let words = orphan.words.clone().unwrap_or_else(|| {
        tr_fill(
            "the line at {}",
            &crate::meeting::format_duration(orphan.line.start_ms),
        )
    });
    let mut block = col()
        .key("speaker-review")
        .gap(4.0)
        .child(position(p, meeting, index, asked))
        .child(
            text(tr_named(
                "You gave “{words}” to {name}, and the transcript changed there.",
                &[("words", &words), ("name", &who)],
            ))
            .key("question")
            .font(DESCRIPTION)
            .color(p.muted())
            .wrap(),
        )
        .child(context(p, meeting, &orphan.now));
    if correctable(ui, meeting) {
        let (give, go) = (meeting.id.clone(), meeting.id.clone());
        let (line, again, now) = (orphan.line.clone(), orphan.line.clone(), orphan.now.clone());
        let mut answer = row().key("answer").gap(6.0).center_y();
        if !now.is_empty() {
            answer = answer.child(
                Button::new(tr_fill("Give these lines to {}", &who))
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(move |ui: &mut Ui| {
                        fix(
                            ui,
                            &give,
                            Fix::Settle {
                                line: line.clone(),
                                lines: now.clone(),
                            },
                        );
                    })
                    .build(p.k)
                    .key("give"),
            );
        }
        answer = answer.child(
            Button::new(tr("Let it go"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    fix(
                        ui,
                        &go,
                        Fix::Settle {
                            line: again.clone(),
                            lines: Vec::new(),
                        },
                    );
                })
                .build(p.k)
                .key("let-go"),
        );
        block = block.child(answer);
    }
    block
}

/// Below a summary written before a correction: says so and offers to
/// write it again (never rewritten on its own).
pub(super) fn stale_summary(ui: &Ui, p: Paint, meeting: &Meeting) -> El {
    let said = match meeting.summary_stale {
        Some(crate::meeting::query::NotesFreshness::Unknown) => {
            tr("Who said what may have changed after this summary was written.")
        }
        _ => tr("Who said what changed after this summary was written."),
    };
    let mut line = row().key("summary-stale").gap(8.0).center_y().child(
        text(said)
            .font(DESCRIPTION)
            .color(p.faint())
            .wrap()
            .shrink(),
    );
    if meeting.status == Status::Complete && super::notes_available(ui) {
        let id = meeting.id.clone();
        line = line.child(
            Button::new(tr("Regenerate summary"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    ask(ui, MeetingRequest::Summarize(id.clone()));
                })
                .build(p.k)
                .key("summary-regenerate"),
        );
    }
    line
}

pub(super) fn undo_label(kind: UndoKind) -> &'static str {
    match kind {
        UndoKind::Rename => tr("Undo rename"),
        UndoKind::ClearName => tr("Undo clear name"),
        UndoKind::Assign => tr("Undo move"),
        UndoKind::NewSpeaker => tr("Undo new speaker"),
        UndoKind::Merge => tr("Undo same person"),
        UndoKind::Me => tr("Undo this is me"),
        UndoKind::Answer => tr("Undo answer"),
        UndoKind::Settle => tr("Undo line settled"),
        UndoKind::Resolve => tr("Undo keep what I confirmed"),
    }
}

/// A turn's speaker name, after its speaker's color dot once the meeting
/// was told apart (amber for a line worth checking). Once the meeting can
/// be corrected it opens "Who said this?": every speaker with the turn's
/// likely ones first, and a new one. Playback lives inline beside the
/// timestamp so opening the menu never covers the line while listening.
pub(super) fn turn_name(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    index: usize,
    turn: &Turn,
    layer: &mut Vec<El>,
) -> El {
    let name = label(meeting, turn);
    let dot = turn_dot(ui, p, meeting, turn);
    let unclear = super::chips::unclear(meeting, turn);
    if !correctable(ui, meeting) || turn.entries.is_empty() {
        return named(p, name, dot, unclear);
    }
    let menu = give_menu(
        ui,
        p,
        meeting,
        format!("turn-speaker{index}"),
        ui.open == Some(Menu::TurnSpeaker(index)),
        turn.entries.clone(),
        turn.voice,
    );
    // The name stays on the text rail, as it reads without the lab; it is
    // one pressable target with the kit's hover fill.
    let trigger = named(p, name.clone(), dot, unclear)
        .role("button")
        .label(name)
        .focusable(true)
        .radius(p.k.radius.sm)
        .hover(p.k.c.hover)
        .on_press_tx(move |ui: &mut Ui, _: &mut Tx| {
            let menu = Menu::TurnSpeaker(index);
            ui.open = (ui.open != Some(menu)).then_some(menu);
        });
    menu.trigger(trigger).build(p.k, layer)
}

/// The dot before a told-apart turn's name: its speaker's color, or amber
/// when who said it is unclear. None for You and Them.
fn turn_dot(ui: &Ui, p: Paint, meeting: &Meeting, turn: &Turn) -> Option<rune::Color> {
    match turn.voice? {
        Voice::Speaker(id) => {
            let id = meeting.voices.root_of(id);
            Some(super::people::dot_color(
                p,
                super::people::speaker_slot(ui, meeting, id),
            ))
        }
        Voice::Unclear | Voice::Overlap | Voice::Multiple => Some(p.k.c.warning.icon),
    }
}

/// A turn's name with its dot, as one element keyed `name`.
fn named(p: Paint, name: String, dot: Option<rune::Color>, unclear: bool) -> El {
    let Some(dot) = dot else {
        return plain_name(p, name);
    };
    row()
        .key("name")
        .gap(6.0)
        .center_y()
        .child(super::super::controls::status_dot(dot))
        .child(
            text(name)
                .key("label")
                .font(p.k.ty.small_medium)
                .color(if unclear { p.warning() } else { p.muted() }),
        )
}

/// Which sample a transcript turn's own audio plays as.
fn line_key(index: usize) -> u64 {
    (1 << 61) | index as u64
}

static PLAY_ICON: rune::Icon = rune::Icon {
    name: "hex-play",
    view: 16.0,
    body: r#"<path d="M5 3.6l7.6 4.4L5 12.4V3.6z" fill="currentColor"/>"#,
};

static STOP_ICON: rune::Icon = rune::Icon {
    name: "hex-stop",
    view: 16.0,
    body: r#"<rect x="4.5" y="4.5" width="7" height="7" rx="1.2" fill="currentColor"/>"#,
};

/// Inline play/stop button beside a transcript turn's timestamp so you can
/// read the line unobstructed while listening.
pub(super) fn turn_play(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    index: usize,
    turn: &Turn,
) -> Option<El> {
    if !correctable(ui, meeting) || turn.entries.is_empty() || !meeting.audio_kept {
        return None;
    }
    let key = line_key(index);
    let playing = ui
        .meetings
        .sample
        .as_ref()
        .is_some_and(|(at, playback)| *at == meeting.id && playback.is_playing(key));
    let failed = ui
        .meetings
        .sample
        .as_ref()
        .filter(|(at, _)| *at == meeting.id)
        .and_then(|(_, playback)| playback.error(key));
    if let Some(reason) = failed {
        return Some(
            text(tr(reason))
                .key(format!("turn-play-err{index}"))
                .font(p.meta())
                .color(p.faint()),
        );
    }
    let stretches: Vec<Stretch> = turn
        .entries
        .iter()
        .map(|key| Stretch {
            source: turn.source(),
            start_ms: key.start_ms,
            end_ms: key.end_ms.max(key.start_ms + 1),
        })
        .collect();
    let (id, folder) = (meeting.id.clone(), meeting.folder.clone());
    Some(
        IconButton::new(if playing { &STOP_ICON } else { &PLAY_ICON })
            .variant(IconButtonVariant::Ghost)
            .control_size(ControlSize::Small)
            .help(if playing { tr("Stop") } else { tr("Play line") })
            .on_press(move |ui: &mut Ui| {
                toggle_sample(ui, &id, key, &folder, &stretches);
            })
            .build(p.k)
            .key(format!("turn-play{index}")),
    )
}

/// The speaker name above a turn, as plain text.
pub(super) fn plain_name(p: Paint, name: String) -> El {
    text(name)
        .key("name")
        .font(p.k.ty.small_medium)
        .color(p.muted())
}

/// The menu that gives `lines` to a speaker or a new one, the likely
/// speakers of the first line first, each with its color.
#[allow(clippy::too_many_arguments)]
pub(super) fn give_menu(
    ui: &Ui,
    p: Paint,
    meeting: &Meeting,
    key: String,
    open: bool,
    lines: Vec<crate::meeting::TranscriptEntryKey>,
    current: Option<Voice>,
) -> KitMenu {
    let menu = KitMenu::new(key)
        .placement(Placement::BottomStart)
        .gutter(4.0)
        .min_width(200.0)
        .open(open)
        .on_close(|ui: &mut Ui| ui.open = None);
    let mut menu = menu.group_label(tr("Who said this?"));
    let likely: Vec<u32> = lines
        .first()
        .and_then(|key| meeting.voices.attribution_at(*key))
        .map(|attribution| attribution.candidates.clone())
        .unwrap_or_default();
    // Every speaker with lines, and the voices the line may be even when
    // they decided no line of their own (an all-unclear meeting).
    let mut speakers: Vec<u32> = meeting
        .voices
        .speakers()
        .iter()
        .map(|speaker| speaker.id)
        .collect();
    for id in &likely {
        if !speakers.contains(id) && meeting.voices.knows(*id) {
            speakers.push(*id);
        }
    }
    speakers.sort_by_key(|id| {
        (
            likely
                .iter()
                .position(|likely| likely == id)
                .unwrap_or(usize::MAX),
            *id,
        )
    });
    let listed = !speakers.is_empty();
    for to in speakers {
        let (meeting_id, lines) = (meeting.id.clone(), lines.clone());
        let dot = super::people::dot_color(p, super::people::speaker_slot(ui, meeting, to));
        menu = menu.item(
            MenuItem::new(menu_label(meeting, to))
                .lead(super::super::controls::status_dot(dot))
                .checked(current == Some(Voice::Speaker(to)))
                .on_select(move |ui: &mut Ui| {
                    let lines = lines.clone();
                    fix(
                        ui,
                        &meeting_id,
                        Fix::Assign {
                            lines,
                            to: Target::Speaker(to),
                        },
                    );
                    ui.meetings.selection.stop();
                }),
        );
    }
    let meeting_id = meeting.id.clone();
    if listed {
        menu = menu.separator();
    }
    menu.item(
        MenuItem::new(tr("New speaker")).on_select(move |ui: &mut Ui| {
            let lines = lines.clone();
            fix(
                ui,
                &meeting_id,
                Fix::Assign {
                    lines,
                    to: Target::New,
                },
            );
            ui.meetings.selection.stop();
        }),
    )
}

/// The fixture's meeting with notes, its other side told apart into two
/// voices, the first maybe Marcus (remembered), the second named Priya, one
/// line unclear, and a rename to undo.
pub(in crate::rune_ui) fn fixture() -> MeetingsPane {
    let mut pane = fixture_with(
        |index, entry| {
            use crate::meeting::speakers::Heard;
            (entry.source == MeetingSource::System).then_some(match index {
                7 => Heard::Unclear(1, 2),
                _ if index % 3 == 1 => Heard::Speaker(2),
                _ => Heard::Speaker(1),
            })
        },
        &[(2, "Priya")],
    );
    // Speaker 1 may be Marcus, whom Hex remembers from other meetings.
    pane.people = super::people::fixture_people();
    if let Some(notes) = pane
        .meetings
        .iter_mut()
        .find(|meeting| meeting.id == "preview-notes")
    {
        crate::meeting::speakers::recognize_preview(
            &mut notes.voices,
            &[],
            &[(1, "p-marcus", "Marcus")],
        );
    }
    pane
}

/// The fixture's meeting with notes as if an engine heard `heard(index)` on
/// each line and the user gave `names`.
pub(in crate::rune_ui) fn fixture_with(
    heard: impl Fn(usize, &crate::meeting::TranscriptEntry) -> Option<crate::meeting::speakers::Heard>,
    names: &[(u32, &str)],
) -> MeetingsPane {
    let mut pane = MeetingsPane::fixture();
    if let Some(notes) = pane
        .meetings
        .iter_mut()
        .find(|meeting| meeting.id == "preview-notes")
        && let Transcript::Loaded(turns) = &mut notes.transcript
    {
        let mut entries: Vec<crate::meeting::TranscriptEntry> = turns
            .iter()
            .map(|turn| crate::meeting::TranscriptEntry {
                source: turn.source(),
                start_ms: turn.start_ms,
                end_ms: turn.entries.first().map_or(turn.start_ms, |key| key.end_ms),
                text: turn.text.clone(),
                voice: None,
            })
            .collect();
        notes.voices = crate::meeting::speakers::preview(&mut entries, false, heard, names);
        for (turn, entry) in turns.iter_mut().zip(&entries) {
            turn.voice = entry.voice;
        }
    }
    pane
}
