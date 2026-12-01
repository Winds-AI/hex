//! The optional pair of Markdown files beside each other in the user's
//! meetings folder: `<stem>.transcript.md` and `<stem>.notes.md` while
//! Separate notes file is on. Export chooses a stem free for both, and
//! Descriptive meeting file names moves the pair together.

use std::fs;
use std::path::{Path, PathBuf};

use color_eyre::eyre::{Result, eyre};

use super::export_name::{is_current_file, path_without_collision};
use super::notes::notes_file_footer;
use super::transcript::LocalTime;
use super::{MeetingManifest, display_title, format_duration};

/// The extra suffix a separated transcript carries before `.md`.
pub(super) const TRANSCRIPT_SUFFIX: &str = ".transcript";

/// The transcript's path: `<stem>.transcript.md` while the notes file lab is
/// on, else the plain `<stem>.md` export exactly as before. A separated
/// export takes the first stem whose transcript and notes file are both
/// free, so a later meeting never lands on half of a pair.
pub(super) fn export_path(folder: &Path, stem: &str, separate: bool) -> Result<PathBuf> {
    if separate {
        pair_without_collision(folder, stem, TRANSCRIPT_SUFFIX, None, None)
            .map(|(transcript, _notes)| transcript)
    } else {
        path_without_collision(folder, stem, None)
    }
}

/// The first `<stem>`/`<stem> (2)`/… for which `<stem><suffix>.md` and
/// `<stem>.notes.md` are both free. A `current` file is its own path, never a
/// collision, like [`path_without_collision`].
pub(super) fn pair_without_collision(
    folder: &Path,
    stem: &str,
    suffix: &str,
    transcript_current: Option<&Path>,
    notes_current: Option<&Path>,
) -> Result<(PathBuf, PathBuf)> {
    (1..=100)
        .map(|attempt| {
            let base = if attempt == 1 {
                stem.to_string()
            } else {
                format!("{stem} ({attempt})")
            };
            (
                folder.join(format!("{base}{suffix}.md")),
                folder.join(format!("{base}.notes.md")),
            )
        })
        .find(|(transcript, notes)| {
            is_free(transcript, transcript_current) && is_free(notes, notes_current)
        })
        .ok_or_else(|| eyre!("too many meeting files named {stem}"))
}

fn is_free(candidate: &Path, current: Option<&Path>) -> bool {
    current.is_some_and(|current| is_current_file(candidate, current)) || !candidate.exists()
}

/// `.transcript` while `path`'s name says it is a separated transcript, else
/// nothing. Hex reads the name alone: a manifest written before the notes
/// file lab has no record of how an export was named, and keeping the suffix
/// after the lab is turned off (or its notes file deleted) is safer than
/// renaming a separated transcript back to a plain name. The accepted edge
/// case is a plain export whose title itself ends in `.transcript`: a later
/// descriptive rename keeps that suffix and checks the notes companion.
pub(super) fn transcript_suffix(path: &Path) -> &'static str {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if name.ends_with(&format!("{TRANSCRIPT_SUFFIX}.md")) {
        TRANSCRIPT_SUFFIX
    } else {
        ""
    }
}

/// A tracked notes file that still exists, for Trash and retention.
pub(super) fn tracked(manifest: &MeetingManifest) -> Option<PathBuf> {
    manifest
        .notes_export_path
        .clone()
        .filter(|path| path.exists())
}

/// Writes or refreshes the meeting's notes file after its notes are applied.
/// `create` is the caller's Separate notes file switch: only a first
/// notes file is gated, while an already tracked one follows later notes.
pub(super) fn write_after_notes(manifest: &mut MeetingManifest, directory: &Path, create: bool) {
    let Some(transcript) = manifest.export_path.clone().filter(|path| path.exists()) else {
        return;
    };
    // Notes just written from the speakers as they are: current.
    if let Err(error) = update(manifest, directory, &transcript, create, None) {
        tracing::warn!(
            %error,
            meeting = manifest.id,
            "could not write the meeting's notes file"
        );
    }
}

/// Re-renders a tracked notes file whose bytes Hex still wrote, so its
/// heading and transcript link follow a rename or chapter retitle. Never
/// creates one: only [`write_after_notes`] does, and only with Separate notes file on.
/// `warning`: what to say when who said what changed after the notes were
/// written (`speakers::notes_warning`), so the file says it like every
/// other reader.
pub(super) fn refresh(manifest: &mut MeetingManifest, directory: &Path, warning: Option<&str>) {
    if let Err(error) = try_refresh(manifest, directory, warning) {
        tracing::warn!(
            %error,
            meeting = manifest.id,
            "could not update the meeting's notes file"
        );
    }
}

/// `refresh`, saying when the notes file could not be written, so a caller
/// that tracks whether the export is current (the speakers' export) keeps it
/// out of date and retries.
pub(super) fn try_refresh(
    manifest: &mut MeetingManifest,
    directory: &Path,
    warning: Option<&str>,
) -> Result<()> {
    let Some(transcript) = manifest.export_path.clone().filter(|path| path.exists()) else {
        return Ok(());
    };
    if manifest.notes_export_path.is_none() && manifest.notes_export_pending_path.is_none() {
        return Ok(());
    }
    update(manifest, directory, &transcript, false, warning)
}

/// `directory`: the meeting's own folder, where the manifest is journalled
/// before the notes file is replaced (`notes_export_pending`).
fn update(
    manifest: &mut MeetingManifest,
    directory: &Path,
    transcript: &Path,
    create: bool,
    warning: Option<&str>,
) -> Result<()> {
    // A crash during the very first notes write leaves `notes_export_path`
    // unset while the journal holds the path and checksum. Recover that exact
    // path before choosing a filename so we never orphan it or create a copy.
    if manifest.notes_export_path.is_none()
        && let Some(pending_path) = manifest.notes_export_pending_path.clone()
    {
        if pending_path.exists() {
            recover(manifest, &pending_path);
        } else {
            manifest.notes_export_pending = None;
            manifest.notes_export_pending_path = None;
        }
    }
    let path = match manifest.notes_export_path.clone() {
        Some(path) if path.exists() => path,
        Some(path) => {
            // The user deleted the notes file: forget it for good rather
            // than writing it back or tracking a path that is gone.
            tracing::info!(
                meeting = manifest.id,
                path = %path.display(),
                "stopped tracking a meeting notes file that is gone"
            );
            manifest.notes_export_path = None;
            manifest.notes_export_sha256 = None;
            manifest.notes_export_pending = None;
            manifest.notes_export_pending_path = None;
            manifest.notes_export_removed = true;
            return Ok(());
        }
        None if manifest.notes_export_removed => {
            tracing::info!(
                meeting = manifest.id,
                "kept a deleted meeting notes file from coming back"
            );
            return Ok(());
        }
        None if create => first_free_path(transcript)?,
        None => return Ok(()),
    };
    if path.exists() {
        recover(manifest, &path);
        let unchanged = manifest
            .notes_export_sha256
            .as_deref()
            .is_some_and(|written| super::file_sha256(&path).as_deref() == Some(written));
        if !unchanged {
            tracing::info!(
                meeting = manifest.id,
                path = %path.display(),
                "kept the meeting's notes file, which changed since Hex wrote it"
            );
            return Ok(());
        }
    }
    let markdown = render(manifest, transcript, warning);
    if fs::read_to_string(&path).ok().as_deref() == Some(markdown.as_str()) {
        manifest.notes_export_path = Some(path);
        return Ok(());
    }
    // Journalled first: a crash between the replace and the manifest's
    // checksum is recognised as Hex's own copy next time (`recover`)
    // instead of freezing the file as an external edit or orphaning a first write.
    let checksum = super::text_sha256(markdown.as_bytes());
    manifest.notes_export_pending = Some(checksum.clone());
    manifest.notes_export_pending_path = Some(path.clone());
    if let Err(error) = super::write_manifest(directory, manifest) {
        manifest.notes_export_pending = None;
        manifest.notes_export_pending_path = None;
        return Err(error);
    }
    write_atomically(&path, &markdown)?;
    manifest.notes_export_path = Some(path);
    manifest.notes_export_sha256 = Some(checksum);
    manifest.notes_export_pending = None;
    manifest.notes_export_pending_path = None;
    Ok(())
}

/// After a crash between replacing the notes file and recording its
/// checksum: when the file is the copy the journal names, that checksum (and
/// path, for a first write) is recorded now. Either way the journal is
/// settled (a file that is neither copy is the user's).
fn recover(manifest: &mut MeetingManifest, path: &Path) {
    let pending = manifest.notes_export_pending.take();
    let _pending_path = manifest.notes_export_pending_path.take();
    let Some(pending) = pending else {
        return;
    };
    if super::file_sha256(path).as_deref() == Some(pending.as_str()) {
        tracing::info!(
            meeting = manifest.id,
            "recognised the notes file Hex wrote before a crash"
        );
        if manifest.notes_export_path.is_none() {
            manifest.notes_export_path = Some(path.to_path_buf());
        }
        manifest.notes_export_sha256 = Some(pending);
    }
}

/// `<base>.notes.md`, or the first free `<base> (2).notes.md`, … when a file
/// Hex doesn't track already has the plain name. The numbered choice is
/// logged; Hex never overwrites another file.
fn first_free_path(transcript: &Path) -> Result<PathBuf> {
    let folder = transcript
        .parent()
        .ok_or_else(|| eyre!("{} has no folder", transcript.display()))?;
    let base = base_name(transcript)
        .ok_or_else(|| eyre!("{} has no Markdown name", transcript.display()))?;
    let plain = folder.join(format!("{base}.notes.md"));
    (1..=100)
        .map(|attempt| {
            folder.join(if attempt == 1 {
                format!("{base}.notes.md")
            } else {
                format!("{base} ({attempt}).notes.md")
            })
        })
        .find(|path| !path.exists())
        .inspect(|path| {
            if path != &plain {
                tracing::info!(
                    path = %path.display(),
                    "named the meeting's notes file with a number, since its name was taken"
                );
            }
        })
        .ok_or_else(|| eyre!("too many meeting notes files named {base}"))
}

/// The transcript's name without `.md` and a trailing `.transcript`, so an
/// older plain `X.md` gets `X.notes.md` too.
fn base_name(transcript: &Path) -> Option<String> {
    let name = transcript.file_name()?.to_str()?.strip_suffix(".md")?;
    Some(
        name.strip_suffix(TRANSCRIPT_SUFFIX)
            .unwrap_or(name)
            .to_string(),
    )
}

/// The notes file's Markdown: metadata, a relative link to the transcript,
/// the summary, chapters, and the notes block's footer.
pub(super) fn render(
    manifest: &MeetingManifest,
    transcript: &Path,
    warning: Option<&str>,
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
    let transcript_name = transcript
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    markdown.push_str(&format!(
        "- **Transcript:** [{}]({})\n",
        escape_link_text(&transcript_name),
        percent_encode(&transcript_name)
    ));
    markdown.push_str("\n## Summary\n\n");
    if let Some(warning) = warning {
        markdown.push_str(&format!("> {warning}\n\n"));
    }
    let summary = manifest
        .notes
        .as_ref()
        .map(|notes| notes.summary.trim())
        .unwrap_or_default();
    markdown.push_str(if summary.is_empty() {
        "_Nothing to summarize._"
    } else {
        summary
    });
    markdown.push('\n');
    if !manifest.chapters.is_empty() {
        markdown.push_str("\n## Chapters\n");
        for chapter in &manifest.chapters {
            markdown.push_str(&format!(
                "\n### {} · {}\n",
                format_duration(chapter.start_ms),
                chapter.title.trim()
            ));
            let summary = chapter.summary.trim();
            if !summary.is_empty() {
                markdown.push('\n');
                markdown.push_str(summary);
                markdown.push('\n');
            }
        }
    }
    let footer = notes_file_footer(
        manifest
            .notes
            .as_ref()
            .and_then(|notes| notes.written_by.as_ref()),
    );
    markdown.push_str(&format!("\n_{footer}_\n"));
    markdown
}

/// Escapes Markdown punctuation in link text, which is read rather than
/// percent-decoded. The target beside it stays percent-encoded.
fn escape_link_text(name: &str) -> String {
    let mut escaped = String::with_capacity(name.len());
    for character in name.chars() {
        if matches!(character, '\\' | '[' | ']' | '*' | '_' | '`') {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}

/// Percent-encodes a link target, at least the space, `%`, `(`, `)`, `<`,
/// `>`, `[`, `]`, `#`, and `?` that Markdown or a shell would otherwise read.
fn percent_encode(name: &str) -> String {
    let mut encoded = String::with_capacity(name.len());
    for byte in name.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(*byte as char);
            }
            byte => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

/// Replaces the file atomically: the complete new bytes are flushed under a
/// temporary name before the rename, so a crash leaves one whole file.
fn write_atomically(path: &Path, markdown: &str) -> Result<()> {
    let folder = path
        .parent()
        .ok_or_else(|| eyre!("{} has no folder", path.display()))?;
    let name = path
        .file_name()
        .ok_or_else(|| eyre!("{} has no name", path.display()))?
        .to_string_lossy();
    let temporary = folder.join(format!(".{name}.tmp"));
    fs::write(&temporary, markdown)?;
    if let Ok(metadata) = fs::metadata(path) {
        let _ = fs::set_permissions(&temporary, metadata.permissions());
    }
    crate::durable::sync_file(&temporary)?;
    fs::rename(&temporary, path)?;
    Ok(super::sync_directory(folder)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meeting::export_name::rename_to_title;
    use crate::meeting::text_sha256;

    const STARTED: u64 = 1_760_000_000_000;

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "hex-meeting-notes-file-{name}-{}-{}",
            std::process::id(),
            crate::desktop::events::now_ms()
        ));
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// The `.md` files in the folder (the journalled manifest lives there too).
    fn markdown_files(folder: &Path) -> usize {
        fs::read_dir(folder)
            .unwrap()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "md")
            })
            .count()
    }

    fn manifest(export: PathBuf) -> MeetingManifest {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "id": "1760000000000-1",
            "title": "Old title",
            "status": "complete",
            "created_at_ms": STARTED,
            "ended_at_ms": STARTED + 60_000,
            "duration_ms": 60_000,
            "system": {"file": "system.wav", "samples": 0, "dropped_packets": 0},
            "microphone": {"file": "microphone.wav", "samples": 0, "dropped_packets": 0},
            "error": null,
            "app": "Zoom",
            "export_path": export,
            "notes": {
                "title": "Launch plan",
                "summary": "They agreed to ship on Friday.",
                "generated_at_ms": 0,
                "elapsed_ms": 0,
                "written_by": {"writer": "apple_intelligence"}
            },
            "chapters": [
                {"title": "Plan", "summary": "The plan.", "start_ms": 65_000},
                {"title": "Loose ends", "summary": "", "start_ms": 125_000}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn a_separated_export_names_the_transcript_and_its_notes_as_a_pair() {
        let folder = folder("names");
        let stem = "2026-10-15 1418 Design sync";

        assert_eq!(
            export_path(&folder, stem, false).unwrap(),
            folder.join("2026-10-15 1418 Design sync.md")
        );
        assert_eq!(
            export_path(&folder, stem, true).unwrap(),
            folder.join("2026-10-15 1418 Design sync.transcript.md")
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_taken_pair_gets_the_next_number_without_overwriting() {
        let folder = folder("pair");
        let stem = "2026-10-15 1418 Design sync";
        fs::write(folder.join(format!("{stem}.transcript.md")), "theirs\n").unwrap();
        fs::write(folder.join(format!("{stem}.notes.md")), "their notes\n").unwrap();

        assert_eq!(
            export_path(&folder, stem, true).unwrap(),
            folder.join("2026-10-15 1418 Design sync (2).transcript.md")
        );
        assert_eq!(
            fs::read_to_string(folder.join(format!("{stem}.transcript.md"))).unwrap(),
            "theirs\n"
        );
        assert_eq!(
            fs::read_to_string(folder.join(format!("{stem}.notes.md"))).unwrap(),
            "their notes\n"
        );

        // The numbered pair keeps its shared basename when the notes land.
        let numbered = folder.join(format!("{stem} (2).transcript.md"));
        fs::write(&numbered, "# Old title\n").unwrap();
        let mut manifest = manifest(numbered);
        write_after_notes(&mut manifest, &folder, true);
        assert_eq!(
            manifest.notes_export_path,
            Some(folder.join(format!("{stem} (2).notes.md")))
        );

        // A notes file alone still holds the pair's plain stem.
        let other = "2026-10-15 1500 Other call";
        fs::write(folder.join(format!("{other}.notes.md")), "their notes\n").unwrap();
        assert_eq!(
            export_path(&folder, other, true).unwrap(),
            folder.join("2026-10-15 1500 Other call (2).transcript.md")
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn notes_are_written_beside_the_transcript_with_an_encoded_link() {
        let folder = folder("content");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript.clone());

        write_after_notes(&mut manifest, &folder, true);

        let notes = manifest.notes_export_path.clone().expect("notes path");
        assert_eq!(notes, folder.join("2026-10-15 1418 Design sync.notes.md"));
        let written = fs::read_to_string(&notes).unwrap();
        assert!(written.starts_with("# Old title\n"));
        assert!(written.contains("- **Date:** "));
        assert!(written.contains("- **Duration:** 01:00\n"));
        assert!(written.contains("- **App:** Zoom\n"));
        assert!(written.contains(
            "- **Transcript:** [2026-10-15 1418 Design sync.transcript.md](\
             2026-10-15%201418%20Design%20sync.transcript.md)\n"
        ));
        assert!(written.contains("## Summary\n\nThey agreed to ship on Friday.\n"));
        assert!(written.contains("## Chapters\n"));
        assert!(written.contains("### 01:05 · Plan\n\nThe plan.\n"));
        assert!(written.contains("### 02:05 · Loose ends\n"));
        assert!(written.contains(
            "_Written on this Mac by Apple Intelligence; the transcript has the details._\n"
        ));
        assert_eq!(
            manifest.notes_export_sha256,
            Some(text_sha256(written.as_bytes()))
        );

        // Link text is escaped; the percent-encoded target keeps `]` out.
        let marked = folder.join("2026-10-15 1500 Plan [draft]_v2.transcript.md");
        fs::write(&marked, "# Old title\n").unwrap();
        let mut marked_manifest = self::manifest(marked);
        write_after_notes(&mut marked_manifest, &folder, true);
        let marked_notes = marked_manifest.notes_export_path.clone().unwrap();
        let marked_written = fs::read_to_string(marked_notes).unwrap();
        assert!(
            marked_written.contains(
                r"- **Transcript:** [2026-10-15 1500 Plan \[draft\]\_v2.transcript.md](2026-10-15%201500%20Plan%20%5Bdraft%5D_v2.transcript.md)"
            ),
            "{marked_written}"
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_taken_untracked_notes_name_gets_a_number_and_is_never_replaced() {
        let folder = folder("taken");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let taken = folder.join("2026-10-15 1418 Design sync.notes.md");
        fs::write(&taken, "someone else's file\n").unwrap();
        let mut manifest = manifest(transcript);

        write_after_notes(&mut manifest, &folder, true);

        let notes = manifest.notes_export_path.clone().expect("notes path");
        assert_eq!(
            notes,
            folder.join("2026-10-15 1418 Design sync (2).notes.md")
        );
        assert_eq!(fs::read_to_string(&taken).unwrap(), "someone else's file\n");

        // A second write tracks the numbered file instead of adding another.
        write_after_notes(&mut manifest, &folder, true);
        assert_eq!(manifest.notes_export_path, Some(notes.clone()));
        let notes_files = fs::read_dir(&folder)
            .unwrap()
            .flatten()
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".notes.md"))
            .count();
        assert_eq!(notes_files, 2);
        assert!(notes.exists());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_edited_notes_file_is_left_alone_even_with_new_notes() {
        let folder = folder("edited");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript);
        write_after_notes(&mut manifest, &folder, true);
        let notes = manifest.notes_export_path.clone().unwrap();
        fs::write(&notes, "# My own notes\n").unwrap();

        manifest.notes.as_mut().unwrap().summary = "A newer summary.".into();
        write_after_notes(&mut manifest, &folder, true);

        assert_eq!(fs::read_to_string(&notes).unwrap(), "# My own notes\n");
        assert_eq!(markdown_files(&folder), 2);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_deleted_notes_file_stays_gone_and_stops_being_tracked() {
        let folder = folder("deleted");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript);
        write_after_notes(&mut manifest, &folder, true);
        let notes = manifest.notes_export_path.clone().unwrap();
        fs::remove_file(&notes).unwrap();

        // A user rename clears tracking rather than aiming a missing file at
        // the new name.
        manifest.title = "Arcade planning".into();
        rename_to_title(&mut manifest, "Arcade planning", true);
        assert_eq!(manifest.notes_export_path, None);
        assert_eq!(manifest.notes_export_sha256, None);
        assert!(manifest.notes_export_removed);

        // Regenerating notes with the lab on does not write it back.
        manifest.notes.as_mut().unwrap().summary = "A newer summary.".into();
        write_after_notes(&mut manifest, &folder, true);
        assert!(!notes.exists());
        assert_eq!(manifest.notes_export_path, None);
        assert_eq!(manifest.notes_export_sha256, None);
        assert!(manifest.notes_export_removed);
        assert_eq!(markdown_files(&folder), 1);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn moving_only_the_notes_file_returns_nothing() {
        let folder = folder("notes-only");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Design sync\n").unwrap();
        let stray = folder.join("stray.notes.md");
        fs::write(&stray, "# Design sync\n").unwrap();
        let mut manifest = manifest(transcript.clone());
        manifest.notes_export_path = Some(stray.clone());
        manifest.notes_export_sha256 = Some(text_sha256(b"# Design sync\n"));

        assert_eq!(rename_to_title(&mut manifest, "Design sync", true), None);

        assert_eq!(manifest.export_path, Some(transcript.clone()));
        assert!(transcript.exists());
        assert!(!stray.exists());
        assert_eq!(
            manifest.notes_export_path,
            Some(folder.join("2026-10-15 1418 Design sync.notes.md"))
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_unedited_tracked_notes_file_follows_later_notes_without_the_lab() {
        let folder = folder("later");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript);
        write_after_notes(&mut manifest, &folder, true);
        let notes = manifest.notes_export_path.clone().unwrap();

        manifest.notes.as_mut().unwrap().summary = "A newer summary.".into();
        write_after_notes(&mut manifest, &folder, false);

        let written = fs::read_to_string(&notes).unwrap();
        assert!(written.contains("A newer summary."));
        assert_eq!(
            manifest.notes_export_sha256,
            Some(text_sha256(written.as_bytes()))
        );
        assert_eq!(markdown_files(&folder), 2);
        fs::remove_dir_all(folder).unwrap();
    }

    /// A crash between replacing the notes file and recording its checksum
    /// leaves the journal: the next write recognises the file as Hex's own
    /// copy and keeps following later notes, instead of freezing it.
    #[test]
    fn a_crash_after_the_notes_file_replace_does_not_freeze_it() {
        let folder = folder("crash");
        let transcript = folder.join("2026-10-15 1418 Design sync.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript);
        write_after_notes(&mut manifest, &folder, true);
        let notes = manifest.notes_export_path.clone().unwrap();
        assert_eq!(manifest.notes_export_pending, None);
        let before = manifest.clone();

        // The crash: the journal reached the manifest and the new file
        // replaced the old, but the new checksum was never recorded.
        manifest.notes.as_mut().unwrap().summary = "A newer summary.".into();
        let markdown = render(&manifest, &manifest.export_path.clone().unwrap(), None);
        let mut crashed = before.clone();
        crashed.notes_export_pending = Some(text_sha256(markdown.as_bytes()));
        fs::write(&notes, &markdown).unwrap();
        assert_ne!(
            crashed.notes_export_sha256,
            super::super::file_sha256(&notes)
        );

        crashed.notes.as_mut().unwrap().summary = "The newest summary.".into();
        write_after_notes(&mut crashed, &folder, true);
        assert!(
            fs::read_to_string(&notes)
                .unwrap()
                .contains("The newest summary."),
            "Hex's own copy still follows later notes"
        );
        assert_eq!(crashed.notes_export_pending, None);
        assert_eq!(
            crashed.notes_export_sha256,
            super::super::file_sha256(&notes)
        );

        // A file that is neither copy is the user's: kept, journal settled.
        let mut edited = before;
        edited.notes_export_pending = Some("not-this-file".into());
        fs::write(&notes, "# My own notes\n").unwrap();
        write_after_notes(&mut edited, &folder, true);
        assert_eq!(fs::read_to_string(&notes).unwrap(), "# My own notes\n");
        assert_eq!(edited.notes_export_pending, None);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_descriptive_rename_moves_both_files_and_updates_the_link() {
        let folder = folder("rename");
        let transcript = folder.join("2026-10-15 1418 Old title.transcript.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript.clone());
        write_after_notes(&mut manifest, &folder, true);
        let notes = manifest.notes_export_path.clone().unwrap();

        manifest.title = "Arcade planning".into();
        let renamed = rename_to_title(&mut manifest, "Arcade planning", true).expect("renamed");
        refresh(&mut manifest, &folder, None);

        assert_eq!(
            renamed,
            folder.join("2026-10-15 1418 Arcade planning.transcript.md")
        );
        let moved_notes = folder.join("2026-10-15 1418 Arcade planning.notes.md");
        assert_eq!(manifest.notes_export_path, Some(moved_notes.clone()));
        assert!(!transcript.exists());
        assert!(!notes.exists());
        let written = fs::read_to_string(&moved_notes).unwrap();
        assert!(written.starts_with("# Arcade planning\n"));
        assert!(written.contains(
            "[2026-10-15 1418 Arcade planning.transcript.md](\
             2026-10-15%201418%20Arcade%20planning.transcript.md)"
        ));
        assert_eq!(
            manifest.notes_export_sha256,
            Some(text_sha256(written.as_bytes()))
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_manifest_round_trips_the_notes_file_and_older_ones_still_load() {
        let folder = folder("manifest");
        let mut manifest = manifest(folder.join("2026-10-15 1418 Design sync.md"));
        manifest.notes_export_path = Some(folder.join("2026-10-15 1418 Design sync.notes.md"));
        manifest.notes_export_sha256 = Some("abc".into());

        let stored = serde_json::to_value(&manifest).unwrap();
        assert_eq!(
            stored["notes_export_path"],
            serde_json::json!(folder.join("2026-10-15 1418 Design sync.notes.md"))
        );
        assert_eq!(stored["notes_export_sha256"], "abc");
        let read: MeetingManifest = serde_json::from_value(stored).unwrap();
        assert_eq!(read.notes_export_path, manifest.notes_export_path);
        assert_eq!(read.notes_export_sha256, manifest.notes_export_sha256);

        // An untracked meeting writes neither key, and a deleted notes file
        // only its tombstone.
        let bare = serde_json::to_value(self::manifest(
            folder.join("2026-10-15 1418 Design sync.md"),
        ))
        .unwrap();
        assert!(bare.get("notes_export_path").is_none());
        assert!(bare.get("notes_export_sha256").is_none());
        assert!(bare.get("notes_export_removed").is_none());

        let older: MeetingManifest = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "id": "1760000000000-1",
            "title": "Old meeting",
            "status": "complete",
            "created_at_ms": STARTED,
            "ended_at_ms": STARTED + 60_000,
            "duration_ms": 60_000,
            "system": {"file": "system.wav", "samples": 0, "dropped_packets": 0},
            "microphone": {"file": "microphone.wav", "samples": 0, "dropped_packets": 0},
            "error": null
        }))
        .unwrap();
        assert_eq!(older.notes_export_path, None);
        assert_eq!(older.notes_export_sha256, None);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_plain_export_gets_the_plain_notes_name() {
        let folder = folder("plain");
        let transcript = folder.join("2026-10-15 1418 Design sync.md");
        fs::write(&transcript, "# Old title\n").unwrap();
        let mut manifest = manifest(transcript);

        write_after_notes(&mut manifest, &folder, true);

        assert_eq!(
            manifest.notes_export_path,
            Some(folder.join("2026-10-15 1418 Design sync.notes.md"))
        );
        fs::remove_dir_all(folder).unwrap();
    }
}
