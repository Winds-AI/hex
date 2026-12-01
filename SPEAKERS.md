# Speakers for Hex Meetings

Local speaker diarization, live speaker labels, inline playback, and cross-meeting voice memory built as an optional Lab on top of **Hex `v3.5.2`**.

Everything runs 100% locally on your Mac (Apple Silicon Metal) with zero cloud calls and zero meeting bots.

## What's included

- **Isolated local speaker worker (`tools/hexspk-worker`)**: Runs NVIDIA **Nemotron-3 Diarization** (`NeMo-Speech.cpp`, Metal/CPU) + **3D-Speaker CAM++** voice embeddings (`sherpa-onnx`) in a separate child process so diarization crashes or load never interfere with recording or dictation.
- **Live labels during calls + after-call pass**: Labels arrive while the call is running without flickering, and a cleanly closed live worker is reused at Stop before falling back to full after-call analysis.
- **Non-destructive sidecar (`speakers.json`)**: `transcript.ndjson` is never rewritten. UI, Markdown exports, SRT/VTT, CLI (`hex meetings speakers`), MCP, and meeting notes all read one attributed-turn projection.
- **Speaker chips, honest unclear lines & inline audio**:
  - Compact speaker chips with muted color dots, line counts, and quick actions (*Play sample*, *Rename*, *Remember voice*, *Show only this speaker*, *Same person as…*, *Clear name*, *This is me*).
  - `? N unclear` amber filter + *"Who said this?"* picker for overlapping or short ambiguous lines.
  - Per-line inline audio playback, full Undo, and manual fixes that beat the model and survive re-runs.
- **Cross-meeting voice memory (`People` tab)**:
  - Opt-in *Remember voice* builds a local voice centroid per person in `people.json` and saves a ≤4 s clean speech clip (`people/<id>.wav`) so *Play* still works after meeting audio expires.
  - Retroactively recognizes newly remembered people across older meetings without re-running diarization.
- **People vocabulary auto-boost**: Saved `People` names automatically boost meeting transcription on vocabulary-capable local models (e.g. Parakeet).

## Building

### 1. Build `hexspk-worker`

```bash
cd tools/hexspk-worker
./build.sh
```

This downloads the pinned, SHA-256 verified `NeMo-Speech.cpp` and `sherpa-onnx` runtimes and produces `tools/hexspk-worker/dist/bin/hexspk-worker` alongside `dist/lib/*`.

### 2. Build Hex and bundle the worker

Build Hex normally (see `README.md` / `scripts/build-app.sh`). Place `tools/hexspk-worker/dist/{bin,lib}` inside your app bundle at `Hex.app/Contents/MacOS/hexspk/{bin,lib}` (or point `HEX_SPEAKER_WORKER` at `dist/bin/hexspk-worker` during development).

Then enable **Labs › Meetings** and **Labs › Speakers in meetings**.

> Note: Building without full Xcode (macOS Command Line Tools only) is also supported via `HEX_ICON_FROM=/Applications/Hex.app/Contents/Resources`.
