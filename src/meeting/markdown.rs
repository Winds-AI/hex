use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use color_eyre::eyre::Result;

use super::transcript::LocalTime;
use super::{
    Label, MeetingManifest, MeetingSource, TranscriptEntry, Voices, coalesce_transcript,
    display_title, format_duration, set_owner_only, sync_directory,
};

/// What a transcript line's speaker is called in user-facing output: an
/// imported audio file has one track (`Speaker`), while a recorded call
/// separates `You` and `Them`.
pub fn speaker_label(source: MeetingSource, imported: bool) -> &'static str {
    if imported { "Speaker" } else { source.label() }
}

/// Renders already-coalesced `(label, start_ms, text)` turns as Markdown
/// blocks separated by blank lines.
pub fn render_turns_markdown<'a>(
    turns: impl IntoIterator<Item = (String, u64, &'a str)>,
) -> String {
    turns
        .into_iter()
        .map(|(label, start_ms, text)| {
            format!(
                "**{label}** · {}\n{}",
                format_duration(start_ms),
                text.trim()
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Coalesces attributed transcript entries and renders them as speaker-turn
/// Markdown with the labels `voices` gives them: `You`/`Them` for a call
/// never told apart, `Speaker` for an imported file's one track, and the
/// speakers' names or numbers once told apart (Labs › Speakers in meetings).
pub fn transcript_markdown(voices: &Voices, entries: &[TranscriptEntry]) -> String {
    let turns = coalesce_transcript(entries.iter().cloned());
    render_turns_markdown(turns.iter().map(|turn| {
        (
            markdown_label(&voices.label_of(turn)),
            turn.start_ms,
            turn.text.as_str(),
        )
    }))
}

/// A label inside `**…**`: a name the user typed can't open emphasis, a
/// link, code, or HTML.
pub fn markdown_label(label: &Label) -> String {
    let mut escaped = String::new();
    for character in label.english().chars() {
        if matches!(
            character,
            '\\' | '*' | '_' | '`' | '[' | ']' | '<' | '>' | '#' | '|' | '~'
        ) {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}

/// Speaker-turn Markdown for a live, in-progress recording (always two-track
/// `You` / `Them`, never imported).
pub fn live_transcript_markdown(entries: &[TranscriptEntry]) -> String {
    transcript_markdown(&Voices::none(false), entries)
}

/// The full exported Markdown document for a meeting: title, metadata, and
/// `## Transcript` with coalesced speaker turns.
pub(super) fn render_document(manifest: &MeetingManifest, entries: &[TranscriptEntry]) -> String {
    render_named_document(manifest, entries, &Voices::none(manifest.imported))
}

/// [`render_document`] with the labels `voices` gives the attributed
/// `entries` (Labs › Speakers in meetings).
pub(super) fn render_named_document(
    manifest: &MeetingManifest,
    entries: &[TranscriptEntry],
    voices: &Voices,
) -> String {
    let started = LocalTime::from_ms(manifest.created_at_ms);
    let mut markdown = format!("# {}\n\n", display_title(manifest).trim());
    markdown.push_str(&format!(
        "- **Date:** {}, {}\n",
        started.date(),
        started.clock()
    ));
    if let Some(duration) = manifest.duration_ms {
        markdown.push_str(&format!("- **Duration:** {}\n", format_duration(duration)));
    }
    if let Some(app) = &manifest.app {
        markdown.push_str(&format!("- **App:** {app}\n"));
    }
    if let Some(calendar) = &manifest.calendar {
        if calendar.title.trim() != manifest.title.trim() && !calendar.title.trim().is_empty() {
            markdown.push_str(&format!("- **Calendar:** {}\n", calendar.title.trim()));
        }
        let attendees = calendar
            .attendees
            .iter()
            .map(|name| name.trim())
            .filter(|name| !name.is_empty())
            .collect::<Vec<_>>();
        if !attendees.is_empty() {
            markdown.push_str(&format!("- **Attendees:** {}\n", attendees.join(", ")));
        }
    }
    markdown.push('\n');
    markdown.push_str(&render_transcript_section(entries, voices));
    markdown
}

/// The exported Markdown's `## Transcript` section, which runs to the end of
/// the file.
pub(super) fn render_transcript_section(entries: &[TranscriptEntry], voices: &Voices) -> String {
    let mut markdown = String::from("## Transcript\n\n");
    let body = transcript_markdown(voices, entries);
    if body.is_empty() {
        markdown.push_str("_No speech was transcribed._\n");
    } else {
        markdown.push_str(&body);
        markdown.push_str("\n\n");
    }
    markdown
}

/// Replaces `transcript.ndjson` and `transcript.md` atomically: both
/// temporary files are written and synced, then renamed over the published
/// pair. Final publication and a transcript edit write the same files;
/// speakers never do.
pub(super) fn publish_transcript_files(
    directory: &Path,
    manifest: &MeetingManifest,
    entries: &[TranscriptEntry],
) -> Result<()> {
    let ndjson_temporary = directory.join("transcript.ndjson.tmp");
    let markdown_temporary = directory.join("transcript.md.tmp");
    let mut ndjson = BufWriter::new(File::create(&ndjson_temporary)?);
    let mut markdown = BufWriter::new(File::create(&markdown_temporary)?);
    set_owner_only(&ndjson_temporary, false)?;
    set_owner_only(&markdown_temporary, false)?;
    writeln!(markdown, "# {}\n", display_title(manifest))?;
    for entry in entries {
        serde_json::to_writer(&mut ndjson, entry)?;
        ndjson.write_all(b"\n")?;
        writeln!(markdown, "{}", markdown_line(entry))?;
    }
    ndjson.flush()?;
    markdown.flush()?;
    ndjson.get_ref().sync_all()?;
    markdown.get_ref().sync_all()?;
    sync_directory(directory)?;
    fs::rename(&ndjson_temporary, directory.join("transcript.ndjson"))?;
    fs::rename(&markdown_temporary, directory.join("transcript.md"))?;
    sync_directory(directory)?;
    Ok(())
}

/// One line of the internal `transcript.md`, which stays the plain source
/// transcript (You or Them) the official Hex reads: speakers never rewrite it.
pub(super) fn markdown_line(entry: &TranscriptEntry) -> String {
    format!(
        "**{} {}**  {}",
        format_duration(entry.start_ms),
        entry.source.label(),
        entry.text
    )
}
