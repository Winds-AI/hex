//! Labs › Speakers in meetings: the Speakers section's heading and chips.
//! Each speaker is a chip with its color, name, a quiet mark when Hex
//! recognized a remembered person, and its line count; a remembered person
//! a voice may be shows as "Name?" with ✓ and ×. A chip opens its popover:
//! play a sample, rename (with Remember voice and the people Hex already
//! knows), show only its lines, say it is the same person as another, clear
//! its name, or mark it as the user. "? N unclear" shows only the lines
//! worth checking.

use super::people::{dot_color, speaker_slot};
use super::speakers::{fix, menu_label, sample_control, sample_key};
use super::*;
use crate::meeting::MeetingSource;
use crate::meeting::speakers::{Fix, SpeakerRow};
use rune_kit::{Popover, Switch};

/// What the transcript shows of a meeting: every line, the lines worth
/// checking, or one speaker's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::rune_ui) enum Filter {
    Unclear,
    Speaker(u32),
}

/// The selected meeting's transcript filter.
pub(super) fn filter(ui: &Ui, meeting: &Meeting) -> Option<Filter> {
    ui.meetings
        .filter
        .as_ref()
        .filter(|(id, _)| *id == meeting.id)
        .map(|(_, filter)| *filter)
}

/// Whether `turn` shows under `filter`.
pub(super) fn shows(meeting: &Meeting, turn: &Turn, filter: Option<Filter>) -> bool {
    match filter {
        None => true,
        Some(Filter::Unclear) => unclear(meeting, turn),
        Some(Filter::Speaker(id)) => matches!(
            turn.voice,
            Some(crate::meeting::Voice::Speaker(voice)) if meeting.voices.root_of(voice) == id
        ),
    }
}

/// An unclear, overlapping, or several-speaker turn: worth checking.
pub(super) fn unclear(meeting: &Meeting, turn: &Turn) -> bool {
    turn.voice.is_some()
        && meeting
            .voices
            .label(turn.source(), turn.voice)
            .needs_check()
}

fn set_filter(ui: &mut Ui, meeting: &str, filter: Option<Filter>) {
    ui.meetings.filter = filter.map(|filter| (meeting.to_string(), filter));
}

/// "Speakers", Undo while there is a correction to take back, and on the
/// right "? N unclear", which shows only those lines.
pub(super) fn header(ui: &Ui, p: Paint, meeting: &Meeting) -> El {
    let mut header = row()
        .key("speakers-header")
        .gap(8.0)
        .center_y()
        .child(body_heading(p, "speakers-label", tr("Speakers")));
    if let Some(kind) = meeting
        .voices
        .undo
        .filter(|_| super::speakers::correctable(ui, meeting))
    {
        let id = meeting.id.clone();
        header = header.child(
            Button::new(super::speakers::undo_label(kind))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| fix(ui, &id, Fix::Undo))
                .build(p.k)
                .key("speakers-undo"),
        );
    }
    header = header.child(rune::el().key("spacer").grow(1.0));
    let to_check = meeting.voices.to_check();
    if to_check > 0 {
        header = header.child(unclear_chip(ui, p, meeting, to_check));
    }
    header
}

/// "? N unclear": toggles showing only the lines worth checking.
fn unclear_chip(ui: &Ui, p: Paint, meeting: &Meeting, count: usize) -> El {
    let c = &p.k.c.warning;
    let on = filter(ui, meeting) == Some(Filter::Unclear);
    let label = tr_fill("{} unclear", &count.to_string());
    let id = meeting.id.clone();
    row()
        .key("speakers-to-check")
        .role("checkbox")
        .label(label.clone())
        .checked(on)
        .focusable(true)
        .h(22.0)
        .px(8.0)
        .gap(4.0)
        .center_y()
        .radius(p.k.radius.sm)
        .fill(c.bg)
        .border(0.5, if on { c.border } else { c.bg })
        .hover(p.k.c.hover)
        .child(
            text("?")
                .key("mark")
                .font(p.k.ty.small_medium)
                .color(c.fg)
                .a11y_hidden(),
        )
        .child(
            text(label)
                .key("count")
                .font(p.tabular(p.k.ty.small_medium))
                .color(c.fg)
                .a11y_hidden(),
        )
        .on_press_tx(move |ui: &mut Ui, _: &mut Tx| {
            let next = (filter_for(ui, &id) != Some(Filter::Unclear)).then_some(Filter::Unclear);
            set_filter(ui, &id, next);
        })
}

fn filter_for(ui: &Ui, meeting: &str) -> Option<Filter> {
    ui.meetings
        .filter
        .as_ref()
        .filter(|(id, _)| id == meeting)
        .map(|(_, filter)| *filter)
}

/// Every speaker as a chip, wrapping onto more lines as needed.
pub(super) fn strip(ui: &Ui, p: Paint, meeting: &Meeting, layer: &mut Vec<El>) -> El {
    let mut strip = row().key("speaker-list").gap(6.0).flex_wrap().center_y();
    for speaker in meeting.voices.speakers() {
        strip = strip.child(chip(ui, p, meeting, speaker, layer));
    }
    strip
}

fn chip(ui: &Ui, p: Paint, meeting: &Meeting, speaker: &SpeakerRow, layer: &mut Vec<El>) -> El {
    let id = speaker.id;
    let correctable = super::speakers::correctable(ui, meeting);
    let filtered = filter(ui, meeting) == Some(Filter::Speaker(id));
    let suggested = speaker
        .suggested_person
        .as_ref()
        .filter(|_| !speaker.remembered && speaker.name.is_none() && correctable);
    let name = menu_label(meeting, id);
    let color = dot_color(p, speaker_slot(ui, meeting, id));
    let mut body = row()
        .key(format!("speaker{id}"))
        .h(26.0)
        .pl(8.0)
        .pr(if suggested.is_some() { 4.0 } else { 8.0 })
        .gap(6.0)
        .center_y()
        .radius(p.k.radius.md)
        .child(status_dot(color))
        .child(
            text(match suggested {
                Some(person) => tr_fill("{}?", &person.name),
                None => name.clone(),
            })
            .key("name")
            .font(p.k.ty.small_medium)
            .color(p.text())
            .a11y_hidden(),
        );
    let mut said = match suggested {
        Some(person) => tr_fill("Maybe {}", &person.name),
        None => name.clone(),
    };
    if speaker.remembered {
        said = tr_fill("{}, recognized", &said);
        body = body.child(
            rune::icon(p.k.glyph.check_small, 12.0)
                .key("remembered")
                .color(p.k.c.icon_faint)
                .a11y_hidden(),
        );
    }
    if let Some(person) = suggested {
        let (yes, no) = (meeting.id.clone(), meeting.id.clone());
        body = body
            .fill(p.k.c.info.bg)
            .border(1.0, p.k.c.info.border.alpha(p.k.c.info.border.a * 0.7))
            .border_dash(3.0, 2.0)
            .child(
                IconButton::new(p.k.glyph.check_small)
                    .variant(IconButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .help(tr_fill("It's {}", &person.name))
                    .on_press(move |ui: &mut Ui| {
                        ask(
                            ui,
                            MeetingRequest::ConfirmPerson {
                                id: yes.clone(),
                                speaker: id,
                            },
                        );
                    })
                    .build(p.k)
                    .key("suggestion-yes"),
            )
            .child(
                IconButton::new(p.k.glyph.close)
                    .variant(IconButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .help(tr_fill("Not {}", &person.name))
                    .on_press(move |ui: &mut Ui| {
                        ask(
                            ui,
                            MeetingRequest::RejectPerson {
                                id: no.clone(),
                                speaker: id,
                            },
                        );
                    })
                    .build(p.k)
                    .key("suggestion-no"),
            );
    } else {
        body = body
            .fill(if filtered {
                p.k.c.layer_02
            } else {
                p.k.c.layer_01
            })
            .border(
                0.5,
                if filtered {
                    p.k.c.border_strong
                } else {
                    p.k.c.border_weak
                },
            )
            .child(
                text(speaker.lines.to_string())
                    .key("count")
                    .font(p.tabular(p.meta()))
                    .color(p.faint())
                    .a11y_hidden(),
            );
    }
    let lines = if speaker.lines == 1 {
        tr("1 line").to_string()
    } else {
        tr_fill("{} lines", &speaker.lines.to_string())
    };
    let meeting_id = meeting.id.clone();
    let body = body
        .role("button")
        .label(said.clone())
        .description(lines)
        .focusable(true)
        .hover(p.k.c.hover)
        .on_press_tx(move |ui: &mut Ui, _: &mut Tx| open(ui, &meeting_id, id));
    let menu = Menu::SpeakerActions(id);
    Popover::new(format!("speaker-actions{id}"))
        .label(said)
        .placement(Placement::BottomStart)
        .gutter(4.0)
        .open(ui.open == Some(menu))
        .on_close(|ui: &mut Ui| {
            ui.open = None;
            ui.meetings.renaming_speaker = None;
        })
        .child(popover(ui, p, meeting, speaker, correctable))
        .trigger(body)
        .build(p.k, layer)
}

/// Opens speaker `id`'s popover with its name ready to edit, or closes it.
/// Naming a voice that has no name remembers it unless the user says not.
fn open(ui: &mut Ui, meeting: &str, id: u32) {
    let menu = Menu::SpeakerActions(id);
    if ui.open == Some(menu) {
        ui.open = None;
        ui.meetings.renaming_speaker = None;
        return;
    }
    let row = ui
        .meetings
        .meeting(meeting)
        .and_then(|found| found.voices.speaker(id));
    let name = row.and_then(|row| row.name.clone()).unwrap_or_default();
    ui.meetings.remember_voice = row.is_some_and(|row| row.name.is_none() && !row.me);
    ui.meetings.speaker_name = TextEdit::new(name);
    ui.meetings.renaming_speaker = Some((meeting.to_string(), id));
    ui.open = Some(menu);
}

/// A speaker's popover: its sample, then (once the meeting can be
/// corrected) its name, the people Hex knows, Remember voice, showing only
/// its lines, same person as another, and the rarer corrections.
fn popover(ui: &Ui, p: Paint, meeting: &Meeting, speaker: &SpeakerRow, correctable: bool) -> El {
    let id = speaker.id;
    let mut body = col()
        .key("speaker-popover")
        .gap(8.0)
        .w(256.0)
        .child(sample_control(
            ui,
            p,
            meeting,
            sample_key(None, id),
            meeting.voices.sample(id),
        ));
    if correctable {
        body = body.child(rename_row(ui, p, &menu_label(meeting, id)));
        if let Some(picks) = quick_picks(ui, p, meeting, speaker) {
            body = body.child(picks);
        }
        if !speaker.me {
            body = body.child(
                Switch::new(ui.meetings.remember_voice)
                    .label(tr("Remember voice"))
                    .control_size(ControlSize::Small)
                    .on_toggle(|ui: &mut Ui| {
                        ui.meetings.remember_voice = !ui.meetings.remember_voice;
                    })
                    .build(p.k)
                    .key("remember-voice"),
            );
        }
    }
    let filtered = filter(ui, meeting) == Some(Filter::Speaker(id));
    let meeting_id = meeting.id.clone();
    body = body.child(
        Switch::new(filtered)
            .label(tr("Show only this speaker"))
            .control_size(ControlSize::Small)
            .on_toggle(move |ui: &mut Ui| {
                let next = (filter_for(ui, &meeting_id) != Some(Filter::Speaker(id)))
                    .then_some(Filter::Speaker(id));
                set_filter(ui, &meeting_id, next);
                ui.open = None;
                ui.meetings.renaming_speaker = None;
            })
            .build(p.k)
            .key("speaker-filter"),
    );
    if correctable {
        body = body.children(merge_list(ui, p, meeting, id));
        body = body.children(rarer(p, meeting, speaker));
    }
    body
}

fn rename_row(ui: &Ui, p: Paint, placeholder: &str) -> El {
    row()
        .key("speaker-rename")
        .gap(6.0)
        .center_y()
        .child(
            TextInput::new(&ui.meetings.speaker_name)
                .label(tr("Name"))
                .placeholder(placeholder)
                .width(None)
                .on_edit(|ui: &mut Ui| &mut ui.meetings.speaker_name)
                .on_submit(|ui: &mut Ui, _| finish(ui))
                .build(p.k)
                .key("speaker-name-field")
                .grow(1.0)
                .shrink(),
        )
        .child(
            Button::new(tr("Save"))
                .variant(ButtonVariant::Neutral)
                .control_size(ControlSize::Small)
                .on_press(|ui: &mut Ui| finish(ui))
                .build(p.k)
                .key("speaker-save"),
        )
}

/// The people Hex remembers, as one-press names for this speaker (up to
/// four, most recently heard first, without the name it already has).
fn quick_picks(ui: &Ui, p: Paint, meeting: &Meeting, speaker: &SpeakerRow) -> Option<El> {
    let id = speaker.id;
    let taken: Vec<&str> = meeting
        .voices
        .speakers()
        .iter()
        .filter_map(|row| row.name.as_deref())
        .collect();
    let mut picks = row().key("people-picks").gap(4.0).flex_wrap();
    let mut any = false;
    for person in ui
        .meetings
        .people
        .iter()
        .filter(|person| {
            !taken
                .iter()
                .any(|name| name.eq_ignore_ascii_case(&person.name))
        })
        .take(4)
    {
        any = true;
        let (meeting_id, name) = (meeting.id.clone(), person.name.clone());
        picks = picks.child(
            Button::new(person.name.clone())
                .variant(ButtonVariant::Neutral)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    let remember = ui.meetings.remember_voice;
                    ui.meetings.renaming_speaker = None;
                    fix(
                        ui,
                        &meeting_id,
                        Fix::Rename {
                            speaker: id,
                            name: name.clone(),
                            remember,
                        },
                    );
                })
                .build(p.k)
                .key(format!("pick-{}", person.id)),
        );
    }
    any.then_some(picks)
}

/// "Same person as" and the meeting's other speakers.
fn merge_list(ui: &Ui, p: Paint, meeting: &Meeting, id: u32) -> Option<El> {
    let others: Vec<&SpeakerRow> = meeting
        .voices
        .speakers()
        .iter()
        .filter(|other| other.id != id)
        .collect();
    if others.is_empty() {
        return None;
    }
    let mut list = col().key("merge").gap(2.0).child(
        text(tr("Same person as"))
            .key("merge-label")
            .font(p.k.ty.small_medium)
            .color(p.faint()),
    );
    for other in others {
        let (meeting_id, into) = (meeting.id.clone(), other.id);
        let name = menu_label(meeting, into);
        list = list.child(
            row()
                .key(format!("merge{into}"))
                .role("button")
                .label(name.clone())
                .focusable(true)
                .h(26.0)
                .px(6.0)
                .gap(8.0)
                .center_y()
                .radius(p.k.radius.sm)
                .hover(p.k.c.hover)
                .child(status_dot(dot_color(p, speaker_slot(ui, meeting, into))))
                .child(
                    text(name)
                        .key("name")
                        .font(p.k.ty.small)
                        .color(p.text())
                        .a11y_hidden(),
                )
                .on_press_tx(move |ui: &mut Ui, _: &mut Tx| {
                    fix(ui, &meeting_id, Fix::Merge { from: id, into });
                }),
        );
    }
    Some(list)
}

/// Clear name, and This is me or Not me for the microphone's voices.
fn rarer(p: Paint, meeting: &Meeting, speaker: &SpeakerRow) -> Option<El> {
    let id = speaker.id;
    let mut line = row().key("speaker-rarer").gap(4.0).flex_wrap();
    let mut any = false;
    if speaker.name.is_some() && !speaker.remembered {
        any = true;
        let meeting_id = meeting.id.clone();
        line = line.child(
            Button::new(tr("Clear name"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| fix(ui, &meeting_id, Fix::ClearName { speaker: id }))
                .build(p.k)
                .key("clear-name"),
        );
    }
    if speaker.source == MeetingSource::Microphone {
        any = true;
        let (meeting_id, me) = (meeting.id.clone(), speaker.me);
        line = line.child(
            Button::new(if me { tr("Not me") } else { tr("This is me") })
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(move |ui: &mut Ui| {
                    let speaker = (!me).then_some(id);
                    fix(ui, &meeting_id, Fix::Me { speaker });
                })
                .build(p.k)
                .key("this-is-me"),
        );
    }
    any.then_some(line)
}

/// Saves the typed name, remembering the voice when Remember voice is on;
/// an empty field clears a name.
fn finish(ui: &mut Ui) {
    let Some((id, speaker)) = ui.meetings.renaming_speaker.take() else {
        return;
    };
    let name = ui.meetings.speaker_name.text.trim().to_string();
    let row = ui
        .meetings
        .meeting(&id)
        .and_then(|meeting| meeting.voices.speaker(speaker));
    let named = row.is_some_and(|row| row.name.is_some());
    let unchanged = row.and_then(|row| row.name.as_deref()) == Some(name.as_str());
    let remember = ui.meetings.remember_voice;
    let correction = match name.is_empty() {
        false if unchanged && !remember => {
            ui.open = None;
            return;
        }
        false => Fix::Rename {
            speaker,
            name,
            remember,
        },
        true if named => Fix::ClearName { speaker },
        true => {
            ui.open = None;
            return;
        }
    };
    fix(ui, &id, correction);
}
