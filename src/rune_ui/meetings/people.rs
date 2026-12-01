//! Labs › Speakers in meetings: the People view, everyone Hex remembers
//! across meetings (`meeting::speakers::list_people`). Each person shows
//! their color, name, how many meetings and when they were last heard, and
//! whether Hex is still learning their voice; their saved clip plays, and
//! they can be renamed or forgotten. Raw voice-match numbers never show.

use super::*;
use crate::history::playback::Playback;
use crate::meeting::speakers::{NO_CLIP, PersonProfile};

/// Which sample `ui.meetings.sample` plays for the People view: its
/// "meeting" is this, its key the person's place in the list.
pub(super) const PEOPLE_SAMPLE: &str = "people";

/// A person's initial in their color.
const BADGE: f32 = 24.0;

/// Below this much speech a person's voice is still being learned.
const LEARNING_SEC: f32 = 20.0;

/// The muted dot color of palette slot `index` (a person's `color_index`,
/// or a speaker's number): the theme's state hues, toned down towards the
/// muted text color so a row of them stays quiet. Amber is left to unclear
/// lines.
pub(super) fn dot_color(p: Paint, index: u32) -> rune::Color {
    let c = &p.k.c;
    let hue = match index % 8 {
        0 => c.info.icon,
        1 => c.success.icon,
        2 => c.danger.icon.mix(c.info.icon, 0.5),
        3 => c.info.icon.mix(c.success.icon, 0.5),
        4 => c.danger.icon,
        5 => c.success.icon.mix(c.warning.icon, 0.5),
        6 => c.icon_muted,
        _ => c.text_accent.mix(c.danger.icon, 0.3),
    };
    hue.mix(c.text_muted, 0.3)
}

/// The palette slot speaker `id` of `meeting` shows: a remembered person's
/// own color, else one from its number.
pub(super) fn speaker_slot(ui: &Ui, meeting: &Meeting, id: u32) -> u32 {
    meeting
        .voices
        .speaker(id)
        .filter(|row| row.remembered)
        .and_then(|row| row.suggested_person.as_ref())
        .and_then(|person| {
            ui.meetings
                .people
                .iter()
                .find(|known| known.id == person.person_id)
        })
        .map_or(id.saturating_sub(1), |person| u32::from(person.color_index))
}

/// Rereads everyone remembered: on opening the view and after a change to
/// a person. Scenes and tests keep the people they were given.
pub(in crate::rune_ui) fn refresh(ui: &mut Ui) {
    if !ui.host.is_fixture() {
        ui.meetings.people = crate::meeting::speakers::list_people();
    }
}

/// Asks for a change to a person and rereads everyone once it is done.
fn change(ui: &mut Ui, request: MeetingRequest) {
    ui.meetings.people_error = None;
    match ui.send_meeting(request) {
        Ok(()) => refresh(ui),
        Err(error) => ui.meetings.people_error = Some(error),
    }
}

/// The People view: everyone remembered in one card, or how someone comes
/// to be remembered.
pub(super) fn view(ui: &Ui, p: Paint) -> El {
    let pane = &ui.meetings;
    let mut content = page("content");
    if let Some(error) = &pane.people_error {
        content = content.child(dismissible_error_panel(
            p,
            "people-error",
            tr("That person could not be changed."),
            error,
            |ui: &mut Ui| ui.meetings.people_error = None,
        ));
    }
    if pane.people.is_empty() {
        return super::super::scroll_body(p.k, "people-scroll", content.child(empty(p)));
    }
    let now_ms = crate::desktop::events::now_ms();
    let rows: Vec<El> = pane
        .people
        .iter()
        .enumerate()
        .map(|(index, person)| person_row(ui, p, index, person, now_ms))
        .collect();
    let content = content.child(
        col()
            .key("people")
            .gap(METRICS.label_gap)
            .child(p.section_label(tr("People")).mx(METRICS.row_px))
            .child(
                text(tr(
                    "Voices Hex recognizes in your meetings, kept on this computer.",
                ))
                .key("people-note")
                .font(DESCRIPTION)
                .color(p.muted())
                .wrap()
                .mx(METRICS.row_px),
            )
            .child(card(p, "card", rows)),
    );
    super::super::scroll_body(p.k, "people-scroll", content)
}

/// Nobody remembered yet.
fn empty(p: Paint) -> El {
    col()
        .key("people-empty")
        .gap(6.0)
        .pt(40.0)
        .center()
        .child(
            text(tr("No people yet"))
                .key("title")
                .font(p.k.ty.ui_medium)
                .color(p.text()),
        )
        .child(
            text(tr(
                "Name a speaker in a meeting with Remember voice on, and Hex recognizes them next time.",
            ))
            .key("hint")
            .font(DESCRIPTION)
            .color(p.muted())
            .align(rune::Align::Center)
            .wrap()
            .w(METRICS.copy_w),
        )
}

/// "3 meetings · Last seen Today", and "· Learning voice" while there is
/// too little of their voice to recognize them well.
pub(super) fn subtitle(person: &PersonProfile, now_ms: u64) -> String {
    let meetings = if person.meetings_count == 1 {
        tr("1 meeting").to_string()
    } else {
        tr_fill("{} meetings", &person.meetings_count.to_string())
    };
    let day = crate::meeting::day_label(person.last_seen_ms, now_ms);
    let seen = tr_fill("Last seen {}", super::day_label(&day));
    let mut parts = vec![meetings, seen];
    if person.total_sec < LEARNING_SEC {
        parts.push(tr("Learning voice").to_string());
    }
    parts.join(" · ")
}

fn person_row(ui: &Ui, p: Paint, index: usize, person: &PersonProfile, now_ms: u64) -> El {
    let pane = &ui.meetings;
    let color = dot_color(p, u32::from(person.color_index));
    let initial: String = person
        .name
        .chars()
        .next()
        .map(|first| first.to_uppercase().collect())
        .unwrap_or_default();
    let badge = rune::el()
        .key("badge")
        .size(BADGE, BADGE)
        .radius(BADGE / 2.0)
        .fill(color.alpha(0.18))
        .center()
        .child(text(initial).font(p.k.ty.small_medium).color(color))
        .a11y_hidden();
    let renaming = pane.renaming_person.as_deref() == Some(person.id.as_str());
    let forgetting = pane.forget_armed.as_deref() == Some(person.id.as_str());
    let description = subtitle(person, now_ms);
    let copy = if renaming {
        rename_field(ui, p, person)
    } else {
        col()
            .key("copy")
            .gap(2.0)
            .grow(1.0)
            .shrink()
            .child(
                text(person.name.clone())
                    .key("name")
                    .font(p.k.ty.ui)
                    .color(p.text())
                    .truncate(),
            )
            .child(
                text(description.clone())
                    .key("description")
                    .font(DESCRIPTION)
                    .color(p.muted())
                    .wrap(),
            )
    };
    let actions = if renaming {
        None
    } else if forgetting {
        let (id, name) = (person.id.clone(), person.name.clone());
        Some(
            row()
                .key("actions")
                .gap(6.0)
                .center_y()
                .child(
                    button(
                        p,
                        "person-confirm-forget",
                        &tr_fill("Forget {}", &name),
                        ButtonKind::Danger,
                        move |ui: &mut Ui, _| {
                            ui.meetings.forget_armed = None;
                            change(ui, MeetingRequest::ForgetPerson(id.clone()));
                        },
                    )
                    .default_button(),
                )
                .child(button(
                    p,
                    "person-cancel-forget",
                    tr("Cancel"),
                    ButtonKind::Secondary,
                    |ui: &mut Ui, _| ui.meetings.forget_armed = None,
                )),
        )
    } else {
        let (rename, forget) = (person.id.clone(), person.id.clone());
        Some(
            row()
                .key("actions")
                .gap(4.0)
                .center_y()
                .child(play(ui, p, index, person))
                .child(
                    Button::new(tr("Rename"))
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| start_rename(ui, &rename))
                        .build(p.k)
                        .key("person-rename"),
                )
                .child(
                    Button::new(tr("Forget"))
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            ui.meetings.renaming_person = None;
                            ui.meetings.forget_armed = Some(forget.clone());
                        })
                        .build(p.k)
                        .key("person-forget"),
                ),
        )
    };
    row()
        .key(format!("person{index}"))
        .label(person.name.clone())
        .description(description)
        .min_h(METRICS.row_h_described)
        .px(METRICS.row_px)
        .py(8.0)
        .gap(12.0)
        .center_y()
        .child(badge)
        .child(copy)
        .children(actions)
}

/// Play / Stop for a person's saved clip, or why it can't play.
fn play(ui: &Ui, p: Paint, index: usize, person: &PersonProfile) -> El {
    let key = index as u64;
    let shown = ui
        .meetings
        .sample
        .as_ref()
        .filter(|(at, _)| at == PEOPLE_SAMPLE)
        .map(|(_, playback)| playback);
    if shown.and_then(|playback| playback.error(key)).is_some() {
        return text(tr(NO_CLIP))
            .key("person-no-sample")
            .font(DESCRIPTION)
            .color(p.faint());
    }
    let playing = shown.is_some_and(|playback| playback.is_playing(key));
    let id = person.id.clone();
    Button::new(if playing { tr("Stop") } else { tr("Play") })
        .variant(ButtonVariant::Ghost)
        .control_size(ControlSize::Small)
        .on_press(move |ui: &mut Ui| toggle(ui, key, &id))
        .build(p.k)
        .key("person-play")
}

/// Starts person `id`'s clip, or stops it while it plays.
fn toggle(ui: &mut Ui, key: u64, id: &str) {
    if let Some((at, playback)) = &mut ui.meetings.sample
        && at == PEOPLE_SAMPLE
        && playback.is_playing(key)
    {
        playback.stop();
        return;
    }
    let playback = match crate::meeting::speakers::person_sample_clip(id) {
        Ok(path) => {
            let waker = ui.modes.waker.clone();
            Playback::start(key, &path, move || {
                if let Some(waker) = &waker {
                    waker();
                }
            })
        }
        Err(reason) => Playback::failed(key, reason),
    };
    ui.meetings.sample = Some((PEOPLE_SAMPLE.to_string(), playback));
}

fn rename_field(ui: &Ui, p: Paint, person: &PersonProfile) -> El {
    row()
        .key("copy")
        .gap(6.0)
        .grow(1.0)
        .center_y()
        .child(
            TextInput::new(&ui.meetings.person_name)
                .label(tr("Name"))
                .placeholder(person.name.clone())
                .width(Some(200.0))
                .on_edit(|ui: &mut Ui| &mut ui.meetings.person_name)
                .on_submit(|ui: &mut Ui, _| finish_rename(ui))
                .build(p.k)
                .key("person-name-field"),
        )
        .child(
            Button::new(tr("Save"))
                .variant(ButtonVariant::Neutral)
                .control_size(ControlSize::Small)
                .on_press(|ui: &mut Ui| finish_rename(ui))
                .build(p.k)
                .key("person-save"),
        )
        .child(
            Button::new(tr("Cancel"))
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(|ui: &mut Ui| ui.meetings.renaming_person = None)
                .build(p.k)
                .key("person-cancel"),
        )
}

fn start_rename(ui: &mut Ui, id: &str) {
    let Some(person) = ui.meetings.people.iter().find(|person| person.id == id) else {
        return;
    };
    ui.meetings.person_name = TextEdit::new(person.name.clone());
    ui.meetings.renaming_person = Some(id.to_string());
    ui.meetings.forget_armed = None;
}

/// Saves the typed name; an empty one changes nothing.
fn finish_rename(ui: &mut Ui) {
    let Some(id) = ui.meetings.renaming_person.take() else {
        return;
    };
    let name = ui.meetings.person_name.text.trim().to_string();
    if name.is_empty() {
        return;
    }
    if ui.host.is_fixture()
        && let Some(person) = ui.meetings.people.iter_mut().find(|person| person.id == id)
    {
        person.name = name.clone();
    }
    change(ui, MeetingRequest::RenamePerson { id, name });
}

/// Three remembered people for scenes and tests: one heard today, one
/// learned a while ago, and one whose voice is still being learned.
pub(in crate::rune_ui) fn fixture_people() -> Vec<PersonProfile> {
    let now = crate::desktop::events::now_ms();
    let person =
        |id: &str, name: &str, color: u8, sec: f32, meetings: u32, ago_days: u64| PersonProfile {
            id: id.into(),
            name: name.into(),
            color_index: color,
            embedder_sha256: String::new(),
            embedding: Vec::new(),
            total_sec: sec,
            meetings_count: meetings,
            last_seen_ms: now.saturating_sub(ago_days * 86_400_000),
        };
    vec![
        person("p-priya", "Priya", 1, 184.0, 6, 0),
        person("p-marcus", "Marcus", 3, 96.0, 3, 1),
        person("p-lena", "Lena", 5, 12.0, 1, 9),
    ]
}
