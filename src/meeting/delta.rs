use super::*;

/// Returns the full Markdown document for `manifest`, reading the exported
/// or internal Markdown file when present and otherwise rendering the same
/// document shape from raw entries.
pub fn transcript_markdown_for_manifest(manifest: &MeetingManifest) -> Result<String> {
    // Labs › Speakers in meetings: who said what lives in the speakers
    // file, so a copy is the current view, not a file that may be behind
    // it (its rewrite put off or failed, moved, or edited by the user).
    // The export is used only while it is Hex's copy of that view.
    if let Some(markdown) = speakers_copy(&root()?.join(&manifest.id), manifest) {
        return Ok(markdown);
    }
    if let Some(path) = manifest.export_path.as_ref().filter(|path| path.exists()) {
        return fs::read_to_string(path)
            .wrap_err_with(|| format!("could not read {}", path.display()));
    }
    let internal_md = root()?.join(&manifest.id).join("transcript.md");
    if internal_md.exists() {
        return fs::read_to_string(&internal_md)
            .wrap_err_with(|| format!("could not read {}", internal_md.display()));
    }
    let mut entries = TranscriptReader::default().read(&manifest.id)?;
    if !entries.is_empty() {
        let voices = attributed(manifest, &mut entries)?;
        return Ok(markdown::render_named_document(manifest, &entries, &voices));
    }
    Err(eyre!("no meeting transcript is available"))
}

/// A finished meeting with a speakers file, copied as every reader shows
/// it now: its exported Markdown while that is Hex's copy of these
/// speakers, otherwise the document rendered from the transcript.
pub(super) fn speakers_copy(directory: &Path, manifest: &MeetingManifest) -> Option<String> {
    if manifest.status.is_active()
        || !directory.join(speakers::FILE).is_file()
        || !final_transcript_exists(directory)
    {
        return None;
    }
    if let Some(path) = manifest.export_path.as_ref().filter(|path| path.exists())
        && let Ok(markdown) = fs::read_to_string(path)
        && manifest.export_sha256.as_deref() == Some(text_sha256(markdown.as_bytes()).as_str())
        && speakers::exported(directory)
    {
        return Some(markdown);
    }
    let mut entries = read_ndjson(&directory.join("transcript.ndjson")).ok()?;
    let voices = speakers::attribute(directory, manifest.imported, &mut entries);
    Some(markdown::render_named_document(manifest, &entries, &voices))
}

/// Returns the speaker-turn Markdown for `manifest` (without file headers),
/// falling back to the full Markdown document if raw entries are unavailable.
pub fn speaker_turns_markdown_for_manifest(manifest: &MeetingManifest) -> Result<String> {
    if let Ok(mut entries) = TranscriptReader::default().read(&manifest.id)
        && !entries.is_empty()
    {
        let voices = attributed(manifest, &mut entries)?;
        return Ok(transcript_markdown(&voices, &entries));
    }
    transcript_markdown_for_manifest(manifest)
}

/// Returns the Markdown transcript for the active or most recent meeting.
pub fn latest_transcript_markdown() -> Result<String> {
    let meetings = list()?;
    for meeting in meetings
        .iter()
        .filter(|m| m.status.is_active())
        .chain(meetings.iter().filter(|m| !m.status.is_active()))
    {
        if let Ok(markdown) = speaker_turns_markdown_for_manifest(meeting)
            && !markdown.trim().is_empty()
        {
            return Ok(markdown);
        }
    }
    Err(eyre!("no meeting transcript is available"))
}

/// The meeting's speakers over `entries`; a transcript still being written
/// has none.
pub(super) fn attributed(
    manifest: &MeetingManifest,
    entries: &mut [TranscriptEntry],
) -> Result<Voices> {
    let directory = root()?.join(&manifest.id);
    if manifest.status.is_active() || !final_transcript_exists(&directory) {
        return Ok(Voices::none(manifest.imported));
    }
    Ok(speakers::attribute(&directory, manifest.imported, entries))
}
