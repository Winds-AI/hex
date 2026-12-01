//! Keeping the exported Markdown's transcript in step with the speakers.
//! Only the `## Transcript` section is rewritten, and only while the file is
//! still the copy Hex wrote.
//!
//! Who else writes: notes and transcript edits hold the notes claim, which
//! the rewrite takes too (when either holds the meeting the rewrite waits
//! for them to finish; they refresh it then). A rename, audio expiry, and
//! the rewrite take the manifest writer lock for their whole read, change,
//! and write, so none writes back a manifest another changed meanwhile.
//!
//! A revision is marked exported only once it was written (or there is no
//! export, or the user changed it, which makes it theirs), and its separate
//! notes file too, which is refreshed on its own checksum. A failure is
//! recorded in the speakers file and retried at the next change, when
//! notes finish, and at launch. Before replacing the file the new copy's
//! checksum is journalled, so a crash between the replace and the
//! manifest's checksum is recognised as Hex's own copy next time instead
//! of freezing it as an external edit.

use std::fs;
use std::path::Path;

use color_eyre::eyre::{Result, eyre};

use super::super::{read_manifest, read_ndjson, text_sha256, write_manifest};
use super::people::PersonProfile;
use super::store::{self, Loaded, SpeakerFile};

/// How many changes landing during one refresh it catches up on at once.
const DRAIN: usize = 8;

enum Written {
    Done,
    /// No export configured, or one the user changed: nothing to write.
    Nothing,
}

/// Whether the exported Markdown shows `file` as it reads now: its revision,
/// no write in flight, and the same remembered `people`.
pub(super) fn current(file: &SpeakerFile, people: &[PersonProfile]) -> bool {
    file.exported_revision == file.revision
        && file.export_pending.is_none()
        && file.exported_people_sha256 == super::people::fingerprint(file, people)
}

/// Brings the exported Markdown up to the speakers file's revision.
pub(crate) fn refresh(directory: &Path) {
    let Some(id) = directory.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let Some(_claim) = super::super::notes::InProgress::claim(id) else {
        // Notes or a transcript edit hold the meeting: caught up the moment
        // the holder lets go (`notes::InProgress`'s drop).
        super::super::notes::refresh_export_when_free(id, directory);
        return;
    };
    for _ in 0..DRAIN {
        let Loaded::Ready(file) = store::load(directory) else {
            return;
        };
        let people = super::people::everyone();
        if current(&file, &people) {
            return;
        }
        let fingerprint = super::people::fingerprint(&file, &people);
        let outcome = {
            let _manifest = super::super::hold_manifest();
            recover(directory, &file).and_then(|()| rewrite(directory, &file, &people))
        };
        let saved = store::update_quietly(directory, |now| {
            match &outcome {
                Ok(_) => {
                    // A failure keeps the journal: the file may already be
                    // the new copy, which the next refresh recognises.
                    now.export_pending = None;
                    now.export_error = None;
                    if now.revision == file.revision {
                        now.exported_revision = file.revision;
                        now.exported_people_sha256 = fingerprint.clone();
                    }
                }
                Err(error) => now.export_error = Some(error.to_string()),
            }
            Ok(())
        });
        if let Err(error) = &outcome {
            tracing::info!(%error, meeting = id, "the meeting's Markdown could not follow its speakers yet");
            return;
        }
        if let Err(error) = saved {
            tracing::info!(%error, meeting = id, "could not record the exported speakers");
            return;
        }
    }
}

/// After a crash between replacing the export and recording its checksum:
/// the file is the copy the journal names, so its checksum is recorded now.
fn recover(directory: &Path, file: &SpeakerFile) -> Result<()> {
    let Some(pending) = &file.export_pending else {
        return Ok(());
    };
    let mut manifest = read_manifest(directory)?;
    let Some(path) = manifest.export_path.clone() else {
        // No export any more: nothing left to recognise.
        return Ok(());
    };
    if !path.exists() {
        // Away (an unmounted drive, a folder being moved): not settled.
        // The journal stays until the file is back and recognised.
        return Err(eyre!(
            "{} isn't there now; Hex will update it once it is",
            path.display()
        ));
    }
    let on_disk = text_sha256(&fs::read(&path)?);
    if &on_disk == pending && manifest.export_sha256.as_deref() != Some(pending.as_str()) {
        manifest.export_sha256 = Some(on_disk);
        write_manifest(directory, &manifest)?;
    }
    Ok(())
}

/// Rewrites the export's transcript section from `file`, holding the
/// manifest writer lock (the caller does).
fn rewrite(directory: &Path, file: &SpeakerFile, people: &[PersonProfile]) -> Result<Written> {
    let mut manifest = read_manifest(directory)?;
    let Some(path) = manifest.export_path.clone() else {
        // No export configured: nothing to keep in step.
        return Ok(Written::Nothing);
    };
    if !path.exists() {
        // Configured but away (an unmounted drive, a folder being moved, a
        // file put aside): not current. It stays out of date, with a
        // visible error, and is caught up once it is back.
        return Err(eyre!(
            "{} isn't there now; Hex will update it once it is",
            path.display()
        ));
    }
    let original = fs::read_to_string(&path)
        .map_err(|error| eyre!("could not read {}: {error}", path.display()))?;
    let mut entries = read_ndjson(&directory.join("transcript.ndjson"))?;
    // As every other reader shows it (`speakers::attribute`): with the
    // remembered people on it.
    let loaded = Loaded::Ready(file.clone());
    let mut voices = super::projection::project(&loaded, &mut entries, manifest.imported);
    super::remember(&mut voices, &loaded, people);
    // Notes written before who said what last changed say so in the file,
    // as every other reader does; their words are never rewritten.
    let warning = manifest.notes.as_ref().and_then(|notes| {
        super::super::freshness::stale_notes_warning(Some(
            super::super::freshness::notes_freshness(&voices, notes),
        ))
    });
    // The separate notes file (Separate notes file) says the same, on its
    // own ownership check: while it is still Hex's copy, whatever became of
    // the Markdown. A write that fails keeps the export out of date.
    let notes_file_before = manifest.notes_export_sha256.clone();
    let notes_file = super::super::notes_file::try_refresh(&mut manifest, directory, warning);
    let notes_file_written = manifest.notes_export_sha256 != notes_file_before;
    if manifest.export_sha256.as_deref() != Some(text_sha256(original.as_bytes()).as_str()) {
        // The user changed the Markdown: it is theirs now, and stays as it is.
        if notes_file_written {
            write_manifest(directory, &manifest)?;
        }
        notes_file?;
        return Ok(Written::Nothing);
    }
    let section = super::super::markdown::render_transcript_section(&entries, &voices);
    let updated = super::super::notes::apply_transcript_section(&original, &section);
    let updated = super::super::notes::mark_notes_block(&updated, warning);
    if updated == original {
        if notes_file_written {
            write_manifest(directory, &manifest)?;
        }
        notes_file?;
        return Ok(Written::Done);
    }
    let checksum = text_sha256(updated.as_bytes());
    store::update_quietly(directory, |now| {
        now.export_pending = Some(checksum.clone());
        Ok(())
    })?;
    let folder = path
        .parent()
        .ok_or_else(|| eyre!("{} has no folder", path.display()))?;
    let name = path
        .file_name()
        .ok_or_else(|| eyre!("{} has no name", path.display()))?
        .to_string_lossy();
    let temporary = folder.join(format!(".{name}.speakers.tmp"));
    fs::write(&temporary, &updated)?;
    if let Ok(metadata) = fs::metadata(&path) {
        let _ = fs::set_permissions(&temporary, metadata.permissions());
    }
    crate::durable::sync_file(&temporary)?;
    #[cfg(test)]
    BEFORE_REPLACE.with(|hook| {
        if let Some(hook) = hook.borrow_mut().as_mut() {
            hook();
        }
    });
    if fs::read_to_string(&path).ok().as_deref() != Some(original.as_str()) {
        let _ = fs::remove_file(&temporary);
        return Err(eyre!("the Markdown changed while it was being updated"));
    }
    fs::rename(&temporary, &path)?;
    crate::durable::sync_directory(folder)?;
    crash_point()?;
    manifest.export_sha256 = Some(checksum);
    write_manifest(directory, &manifest)?;
    notes_file?;
    Ok(Written::Done)
}

#[cfg(test)]
thread_local! {
    /// Runs inside the rewrite, under the manifest writer lock, just
    /// before the file is replaced: where a concurrent writer would land.
    pub(super) static BEFORE_REPLACE: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
    /// Stops the rewrite after the file is replaced and before the
    /// manifest records its checksum, as a crash there would.
    pub(super) static CRASH_AFTER_REPLACE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn crash_point() -> Result<()> {
    if CRASH_AFTER_REPLACE.with(std::cell::Cell::get) {
        return Err(eyre!("crashed after replacing the export"));
    }
    Ok(())
}

#[cfg(not(test))]
fn crash_point() -> Result<()> {
    Ok(())
}

/// Before another Hex writer (a rename, notes, chapters) rewrites the
/// exported Markdown: a copy this export journalled and then crashed before
/// recording is recognised as Hex's own, so that writer keeps the checksum
/// current instead of leaving the copy looking like the user's.
pub(crate) fn recognize(directory: &Path, manifest: &mut super::super::MeetingManifest) {
    let Some(pending) = store::load(directory)
        .file()
        .and_then(|file| file.export_pending.clone())
    else {
        return;
    };
    let Some(path) = manifest.export_path.as_ref().filter(|path| path.exists()) else {
        return;
    };
    if fs::read(path).is_ok_and(|bytes| text_sha256(&bytes) == pending) {
        manifest.export_sha256 = Some(pending);
    }
}

/// At launch: catches up every meeting whose export rewrite was put off or
/// failed.
pub(crate) fn refresh_all() {
    let Ok(root) = super::super::root() else {
        return;
    };
    let Ok(folders) = std::fs::read_dir(root) else {
        return;
    };
    for folder in folders.flatten() {
        let directory = folder.path();
        if directory.join(store::FILE).is_file() {
            refresh(&directory);
        }
    }
}
