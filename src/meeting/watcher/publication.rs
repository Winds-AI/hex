//! Publish the transcript before starting optional notes. Even an immediate
//! notes result can then only update an existing meeting, never race its show.
use std::sync::atomic::Ordering;

use super::{ActiveRecording, ControllerEvent, MeetingDetector, SyncSender, meeting};

impl ActiveRecording {
    /// Discard from the capsule's ✕: ends capture and skips the final pass.
    /// Only a recording still capturing can skip it.
    pub(super) fn throw_away(
        &self,
        detector: &mut MeetingDetector,
        events: &SyncSender<ControllerEvent>,
    ) {
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        self.discard.store(true, Ordering::Relaxed);
        tracing::info!("meeting recording discarded from its capsule");
        self.end(detector, events);
    }
}

/// A recording discarded from its capsule: its folder goes to the Trash
/// (no Markdown was written yet), and nothing offers a finished meeting.
pub(super) fn discarded(manifest: meeting::MeetingManifest, events: &SyncSender<ControllerEvent>) {
    if let Err(error) = meeting::trash(&manifest.id) {
        tracing::warn!(%error, meeting = manifest.id, "could not move a discarded meeting to the Trash");
    }
    let _ = events.send(ControllerEvent::Discarded(manifest.id));
}

pub(super) fn finished(manifest: meeting::MeetingManifest, events: &SyncSender<ControllerEvent>) {
    // A completed pass with no speech leaves nothing to keep: its files go to
    // the Trash and no finished capsule or notes offer a meeting that is gone.
    if !meeting::keep_or_discard(&manifest) {
        let _ = events.send(ControllerEvent::Discarded(manifest.id));
        return;
    }
    let after = (manifest.status == meeting::MeetingStatus::Complete).then(|| manifest.id.clone());
    let _ = events.send(ControllerEvent::Finished(Box::new(manifest)));
    if let Some(id) = after {
        after_publication(id, events);
    }
}

/// Longest the notes wait for a meeting's speakers. Past it they are
/// written without them (and shown as out of date once speakers land), so
/// a slow, queued, or stuck speaker run never withholds the notes.
const SPEAKERS_WAIT: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// What follows a meeting's final publication: with Labs › Speakers in
/// meetings on, its speakers are told apart first so the notes see them
/// (waiting at most [`SPEAKERS_WAIT`]); then the notes, when they are
/// wanted.
pub(in crate::meeting) fn after_publication(id: String, events: &SyncSender<ControllerEvent>) {
    if crate::labs::meeting_speakers() {
        let notes_started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let notes_once = {
            let notes_started = notes_started.clone();
            move |id: String, events: &SyncSender<ControllerEvent>| {
                if !notes_started.swap(true, Ordering::Relaxed) && meeting::notes_wanted() {
                    start_notes(id, events);
                }
            }
        };
        let finished = events.clone();
        let notes_id = id.clone();
        let after_speakers = notes_once.clone();
        let started = meeting::speakers::spawn(id.clone(), move || {
            if let Ok(manifest) =
                meeting::root().and_then(|root| meeting::read_manifest(&root.join(&notes_id)))
            {
                let _ = finished.send(ControllerEvent::SpeakersFinished(Box::new(manifest)));
            }
            after_speakers(notes_id, &finished);
        });
        // A run already going for this meeting starts the notes itself; a
        // thread that could not start must not cost the meeting its notes.
        if started || meeting::speakers_in_progress(&id) {
            let waited = events.clone();
            let _ = std::thread::Builder::new()
                .name("meeting-notes-wait".into())
                .spawn(move || {
                    std::thread::sleep(SPEAKERS_WAIT);
                    if !crate::desktop::process_exit::quitting() {
                        notes_once(id, &waited);
                    }
                });
            return;
        }
    }
    if meeting::notes_wanted() {
        start_notes(id, events);
    }
}

/// Writes notes on a background thread; the UI refreshes from the manifest
/// whether generation succeeds or fails.
pub(in crate::meeting) fn start_notes(id: String, events: &SyncSender<ControllerEvent>) {
    let finished = events.clone();
    let pending = id.clone();
    if meeting::spawn_summary(id.clone(), move |result| {
        // The export rewrite speakers put off while notes held the meeting.
        if let Ok(root) = meeting::root() {
            meeting::speakers::refresh_export(&root.join(&pending));
        }
        let _ = finished.send(match result {
            Ok(manifest) => ControllerEvent::NotesFinished(Box::new(manifest)),
            Err(_) => ControllerEvent::NotesProgress(pending),
        });
    }) {
        let _ = events.send(ControllerEvent::NotesProgress(id));
    }
}

/// "Tell speakers apart…" for a meeting whose speakers were never told
/// apart, or to run again; its corrections are kept. Notes are not rewritten.
pub(in crate::meeting) fn tell_apart(id: String, events: &SyncSender<ControllerEvent>) {
    if !crate::labs::meeting_speakers() {
        tracing::warn!(
            meeting = id,
            "ignored Tell speakers apart while the lab is off"
        );
        return;
    }
    let finished = events.clone();
    let done = id.clone();
    meeting::speakers::forget_live_worker(&id);
    meeting::speakers::spawn(id, move || {
        if let Ok(manifest) =
            meeting::root().and_then(|root| meeting::read_manifest(&root.join(&done)))
        {
            let _ = finished.send(ControllerEvent::SpeakersFinished(Box::new(manifest)));
        }
    });
}
