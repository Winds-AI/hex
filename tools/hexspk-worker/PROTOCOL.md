# hexspk-worker protocol, version 3 (revision 3.1)

**3.1 (2026-11-26)** is protocol 3 plus the round-3 review fixes. The wire stays `ready.protocol == 3`; `ready.protocol_minor` is 1 (new,
optional). Nothing was removed or renamed; what a host built against the first version 3 must pick up is listed in section 12,
"Since the version the host was built against". **Worker 0.1.2** (same protocol 3.1, same wire) changes one live-only behaviour:
an identity embedding on a live track is weighed by the audio really embedded, and none is made from a sliver left in the ring
(section 4, section 12 "Worker 0.1.2"). After-call results are identical to 0.1.1.

`hexspk-worker` is Hex's local speaker engine: a child process that turns meeting audio into **model evidence**:
timed speaker spans during and after a call, "who said this time range", one id per voice through long calls and
past 8 voices, and voice embeddings. It is a function from audio plus read-only inputs (model files, settings,
seed voices) to evidence. **It holds no human decisions**: no names, no anchors, no checkpoints. What a person
confirmed is Hex's durable record; Hex combines it with this evidence by the rules in `NAMING-RULES.md`.
Measurements: `report.md`. Version 2 (reviewed): `reviewed-2/PROTOCOL.md`; what changed: section 12 (3 → 3.1 first; the first version-3 state is kept in `reviewed-3/`).

## 1. Process

- Start `dist/bin/hexspk-worker` (no arguments; `bin/` and `lib/` ship together). `--version` prints one line.
- **stdin**: requests, one JSON object per line. **stdout**: events, one JSON object per line, nothing else (the
  protocol is moved to a private descriptor before any native library loads). **stderr**: logs; drain it.
- No network, ever. Models are files named by path **and** SHA-256.
- Threads: a reader (acts on `cancel`, `live_abort`, `jobs_pause`/`jobs_resume`, `shutdown` and EOF the moment a
  line is read), the main thread (requests in order, live tracks), one job thread (jobs, one at a time, in order),
  a writer.
- **Nothing blocks for long.** Every request on the main thread has a small bounded cost (table below); anything
  bigger is a job: queued, with progress, pausable (`jobs_pause`), cancellable, and exactly one terminal event.

| limit | value | at the limit |
|---|---|---|
| request line | 4 MiB | skipped without buffering; `request_too_large` when the newline arrives |
| requests read, not yet handled | 8 MiB | the reader stops reading: the host's `write` blocks in the pipe |
| events not yet written | 16 MiB | producers wait (live processing pauses) |
| jobs queued + running / open live tracks / retained analyses | 16 / 8 / 32 | `busy` / `busy` / result says `retained: false` |
| `live_audio` piece | ≤ 30 s of audio | `bad_audio`; cost ≈ the audio's compute (Mac Metal ≈ 40 ms per second) |
| `attribute` | ≤ 20 000 ranges, ≤ 7 200 s in total | `bad_request` ("split it"); ≈ 0.1 s at most |
| `embed` without a job | ≤ 512 spans, ≤ 20 s of audio | `bad_request`; give it a `job` name to embed up to 6 h |
| `seeds` | ≤ 256 voices | `bad_request` |
| audio channels | ≤ 16 | `bad_audio` |

`ready.limits` repeats these. Host consequences: **write stdin from a thread that may block**, **always drain
stdout and stderr**, keep your own kill deadline.

**Exit.** `{"op":"shutdown","deadline_sec":10}` (0.5–120): every admitted job and open track gets its terminal event
(section 2), then `bye`, exit 0 (4 if the deadline fired first). stdin EOF: the same, best effort (the host is
gone), exit 0 within 1.5 s. stdout closed: exit 3. Anything else is a crash: start a new worker. A worker that exits while the host is not
reading stdout (EOF or deadline) can leave its last line cut off: discard a final line without a newline.

## 2. Conventions

- Every request has `"op"`; optional `"id"` is echoed on its direct response and errors. Every event has `"event"`
  and `seq` (+1 per event written, no gaps).
- **Strict fields.** Every field is validated (type, finite, range). **An unknown field is an error**
  (`bad_request`), so a removed protocol-2 field (`anchors`, `profiles`, `resume`, `checkpoint_every_sec`) is refused,
  never ignored. **A rejected request has no effect at all**, including the controls the reader acts on the moment
  they are read: a `live_abort`, `cancel`, `jobs_pause`, `jobs_resume` or `shutdown` with an unknown field gets its
  `bad_request` (`"rejected": true`) and changes nothing (audio for the track is still taken, the job still runs, the
  pause flag is not touched, the worker keeps running; send the corrected request or close stdin). (3.1; 3.0 acted first.)
- **Generations.** Each admitted job (`analyze`, `embed` with a `job` name) and each opened live track is a
  *generation* with a random 128-bit hex id, reported on `queued` / `live_opened` and carried by every event about
  it. The same job or track name used again is a new generation. **Exactly one terminal event** (`"terminal": true`)
  ends each generation, in every outcome, **and no other event of that generation follows it** (no `progress`,
  `started`, `warning` or `cancelling` after it; replies about a retained analysis, e.g. `attribution`, naturally do): `result` / `embeddings` (job finished), `cancelled` (requested, or
  `reason: "worker_exit"`), `error` (failed after admission), `live_closed`, `live_aborted` (requested, or
  `reason: "worker_exit"`). A failure while closing a track still ends it: with an `error` (`code: "internal"`) carrying
  its `generation`. After EOF or a crash the host may see none: treat the generation as lost.
- **Rejected requests.** A request that would start a generation (`analyze`, `embed` with `job`, `live_open`) and is
  refused (bad or unknown field, `busy`, `not_loaded`, duplicate name) gets an `error` with `"rejected": true`, no
  generation and no terminal: nothing was started. Errors of other requests never end a generation, except an
  `error` with `"terminal": true`.
- Errors: `{"event":"error","code","message","fatal":false,…}`. Codes: `bad_request`, `request_too_large`,
  `unknown_op`, `not_loaded`, `busy`, `model_missing`, `model_hash_mismatch`, `model_load_failed`, `bad_audio`, `io`,
  `runtime`, `unknown_job`, `unknown_track`, `unknown_generation`, `track_failed`, `out_of_buffer`, `internal`.
- Times are seconds (millisecond precision). After-call: the **source clock** (0 = first sample of the file, also
  for a `range`). Live: the **track clock** (`t0_sec` = the first sample this generation received, default 0).
  Times in answers are not sample-accurate word alignment: the diarizer works in 10 ms frames, and range tests
  tolerate 5 ms (section 7).
- **Voice ids** (`speaker`) are integers ≥ 1 scoped to one generation; `null` = unknown. **Span ids** (`sid`) are
  unique within a generation and never reused, not even after a removal. Key everything by `(generation, id)`.
- Requests about a retained or open analysis may carry `"generation"`; if the name now belongs to another
  generation the answer is `unknown_generation` (a stale request never reads the wrong analysis).

## 3. Startup and models

`{"event":"ready","protocol":3,"worker":…,"runtime":…,"limits":…,"pid":…}`. Check `protocol == 3`. Then
```json
{"op":"load","id":1,"diarizer":{"path":"…/Nemotron-3-Diarization.q8_0.gguf","sha256":"08456d9e…c7a3a1"},
 "embedder":{"path":"…/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx","sha256":"98daf9bc…a88bb5"},
 "device":"auto","after_call":true,"live":true}
```
→ `loaded` (device, slots, frame length, embedder dim and SHA, identity defaults, timings). `install-models.sh`
writes the exact pairs to `models/manifest.json`. **A failed load fails closed**: any load that does not end in
`loaded` leaves no models loaded (`"loaded": false` in the error); jobs and tracks answer `not_loaded`; retained
analyses stay readable. (A `load` refused before it starts, `"rejected": true`, e.g. an unknown field, is a
non-attempt: it has no effect and carries no `loaded` field; what was loaded stays loaded. `busy` likewise says
`loaded` as it is.) Hex then carries on without speakers. `load` while a job or track is active: `busy`, nothing
changes. Without an embedder there are no embeddings, seeds or identity layer (ids = the diarizer's 8 slots).
`device`: `auto` (Metal on macOS, CPU elsewhere) | `cpu` | `gpu`. First Metal load on a machine ≈ 18 s, then ≈ 0.4 s.
Native model initialisation cannot be interrupted (the exit deadline still applies).

## 4. Evidence

**Span** `{"sid":17,"start":12.41,"end":15.02,"speaker":2,"slot":1,"epoch":0,"score":0.93,"overlap":true,"overlap_sec":0.42,"state":"final"}`:
one continuous stretch of one voice. `score` = mean diarizer activity over the span (how clearly someone spoke,
not how sure the identity is). `overlap_sec` = how much of it another voice talks over (`overlap` = ≥ 0.2 s).
`slot`/`epoch`: diarizer slot (`epoch*8 + slot`); key on `speaker`, never on `slot`. No span = no confident voice;
the worker never fills gaps. `state` exists on live spans only (section 6).

**Voice** `{"speaker":2,"embedding":[…512…],"embedding_sec":148.2,"n_embeddings":37,"identity_confident":true,"seeds":[{"key":"alice","cosine":0.81},…],"speech_sec":812.4,"spans":231,"slots":[0]}`:
`embedding` = L2-normalised, duration-weighted mean of the voice's clean-speech embeddings (`null` if none yet);
`embedding_sec` / `n_embeddings` = the speech it rests on; `identity_confident` = ≥ 8 s embedded. **`embedding_sec`
(and `identity_confident`, and `stats.embedded_audio_sec`) count audio that was really embedded** (3.1). On a live track
the worker keeps the last 120 s behind the frontier; if a voice's pending speech has left that buffer (it was silent
for more than two minutes) only the part still there is embedded, and (worker 0.1.2) the identity layer's decisions weigh
that embedding by what was really embedded too; when less than `embed_min_sec` (1.5 s) of a partly gone request is left,
no embedding is made at all. So the evidence you read is exactly what the decisions used. (0.1.1 embedded the sliver and
weighed it by the requested length.) `n_embeddings` counts embeddings, a few of which may rest on part of what was asked. Compare
embeddings with a dot product, only within one embedder SHA. `seeds` = the best (≤ 3) seed voices by cosine
(section 5). `speech_sec`, `spans`, `slots` appear in results and closes.

**Seeds** (optional, `options.seeds` of `analyze` and `live_open`):
`{"embedder_sha256":"98daf9bc…","voices":[{"key":"<opaque, ≤256 bytes>","embedding":[…512…]}]}`: known voices
(earlier voices of the same call after a worker restart, remembered people). The worker only **scores** them
against its voices; it never renames, merges or otherwise changes its ids because of a seed (tested: identical
spans and ids with and without seeds). A seed vector must be a vector the worker can normalise: finite numbers, the
loaded embedder's dimension, largest absolute component between 1e-20 and 1e20 (a unit vector's is between 0.04 and 1);
anything else (all zero, `1e300`, `1e-300`, a component that overflows single precision) is `bad_request` at admission
(`"rejected": true`), never a null score, a panic or a lost terminal. Vectors are normalised in double precision, so a
seed written as `[3,4]` or `[3e18,4e18]` is the same seed. (3.1; 3.0 admitted such vectors.) Matching thresholds are Hex's (`NAMING-RULES.md` section 4).

## 5. After-call analysis (authoritative)

The after-call pass over the saved recording is **the authoritative result** for a call; live spans are provisional
evidence for the call's duration (section 6).
```json
{"op":"analyze","id":7,"job":"meeting-42","source":{"wav":"/path/call.wav"},"range":{"start_sample":0,"end_sample":57600000},
 "options":{"seeds":{…},"progress_interval_sec":1.0}}
```
- `source`: `{"wav": path}` (PCM 16/24/32-bit or float, 1–16 channels averaged, 8–96 kHz; a WAV still being written
  is read to its current end) or `{"raw": path, "format": "s16le"|"f32le", "sample_rate": 16000, "channels": 1}`.
  Regular files only (FIFOs, sockets, devices: `bad_audio`).
- `range` (optional): integer sample frames; times stay on the file clock.
- `options` (all optional): `segmentation` (section 9), `identity` (section 9), `attribution` (section 7), `seeds`,
  `progress_interval_sec` (0–3600, default 1), `retain` (default true: keep for `attribute`), `probs_out`/`probs_in`
  (evaluation: write / replay the diarizer's frame probabilities).

Events: `queued` (`generation`) → `started` (`total_sec`) → `progress` (`done_sec`, `total_sec`)… → terminal
```json
{"event":"result","job":"meeting-42","generation":"9f…","terminal":true,"complete":true,"retained":true,
 "spans":[…],"voices":[…],"warnings":[…],"stats":{…,"merges":[{"into":3,"cosine":0.81,"reason":"same_voice_after_call"}]},
 "model":{"diarizer_sha256","embedder_sha256","preset","device","worker","protocol"},
 "settings":{"segmentation":{…},"identity":{…},"attribution":{…},"seeds":2},
 "source":{"path","bytes","mtime_unix","range","sample_rate","audio_sha256"},"frame_sec":0.01,"num_slots":8}
```
Voice ids are renumbered 1..N by first appearance. `settings` + `model` + `source.audio_sha256` (SHA-256 of the
decoded samples analysed) are everything the result depends on: the same three on the same `device` give the same
spans and voices (Metal and CPU frames differ slightly); the seeds you passed change only `voices[].seeds`.
`warnings`: `all_slots_used`, `slot_reuse_detected`, `more_voices_than_slots`, `diarizer_restarted`,
`identity_layer_off`, `retain_limit`.

- **Cancel** `{"op":"cancel","job":…}` → `cancelling` (with generation) then the terminal `cancelled`; effective
  between 2-second pieces (also queued jobs, restart warm-up, `probs_in` replay). Unknown/finished: `unknown_job`.
  "Finished" is decided by the terminal event: once a job's terminal event has been written, a cancel is `unknown_job`
  and `cancelling` never follows a terminal; a cancel that arrives while the job is ending may still be answered
  `cancelling` and then end in `result` (the job won the race). A host that gets `unknown_job` for a job it has not seen
  end must expect its terminal (or have already received it).
- **Pause while dictating** `{"op":"jobs_pause"}` / `{"op":"jobs_resume"}` → `jobs_paused` / `jobs_resumed`,
  acknowledged by the reader at once. A running job waits between pieces (at most one ~10–40 ms piece of GPU work
  finishes first); live tracks are not paused. Global flag, not counted: Hex sends resume when its last
  dictation's transcription is done. Measured effect: report.md.
- **Release** `{"op":"release","job":…}` / `{"op":"release","track":…}` (+ optional `generation`) → `released`.

## 6. Live mode (provisional)

```json
{"op":"live_open","id":3,"track":"system","sample_rate":16000,"format":"s16le","options":{"t0_sec":0,"seeds":{…}}}
```
→ `live_opened` (`generation`, `t0_sec`, `model`, `settings`, `delay`). Then audio as it arrives:
`{"op":"live_audio","track":"system","data":"<base64 mono samples>"}` (no reply; ≤ 30 s per piece; a track
accepts no audio once it failed). The worker processes the diarizer's output in blocks of exactly one model
chunk (1.04 s), whatever the piece sizes, and sends **one update per block**:
```json
{"event":"live_update","track":"system","generation":"…","frontier":41.6,"settled_until":36.2,"received":41.7,"accepted_samples":667200,
 "spans":[span,…],"remove":[12,15],"merges":[{"from":7,"into":3,"reason":"returning_voice"}],"voices":[voice,…],"compute_ms":38.2}
```
**Host algorithm** (complete): (1) store each span under its `sid` (insert or replace); (2) delete each sid in
`remove`; (3) for each merge, retire id `from`: it is the same voice as `into` (its spans were already re-sent in
`spans` with `into`); (4) keep the latest `voices` entry per id. Nothing else ever changes a span.

**Final means final.** A span with `state: "final"` is never sent again, never removed and never merged: its
times, voice, score and overlap are fixed for this generation and appear unchanged in `live_closed`. A span is
sent as final only once (a) its segment can no longer grow, merge or be dropped, (b) nothing that could overlap it
is still open, (c) no pending embedding of its slot can reassign any time before its end and its voice id has
passed its first-embedding check, and (d) all earlier spans of its slot are final. Everything else is
`provisional` and may be updated (same sid), removed, or have its voice merged. **`settled_until`** never decreases:
every span starting before it, now or later, has already been sent as final. Speech gets a provisional voice id
in the first update that covers it; finality follows when (c) is settled, which waits for ~4 s of that voice's
clean speech, so a voice's last words stay provisional until it speaks again or the track closes (measured lag:
report.md).

**Determinism.** The same audio gives the same updates (spans, sids, voices, merges, `settled_until`), and the same
close, whatever the piece sizes (tested 20 ms – 30 s, incl. sizes not aligned to 1.04 s) and pacing.
`received`, `accepted_samples` and `compute_ms` are transport facts and differ.

- `frontier`: audio diarized up to here. `accepted_samples`: samples of this generation taken in (the host's sent
  count minus this is still in the pipe). `live_lagging` warning when > 5 s behind; `live_overloaded` when live
  compute exceeds 90% of wall time across tracks; `diarizer_restarted` when more voices than slots.
- **Close** `{"op":"live_close","track":…}` → terminal `live_closed`: `spans` (all final; every span sent as final
  during the call is there unchanged), `voices`, `similar_voices` (pairs the after-call merge pass would join:
  evidence only, never applied live), `warnings`, `stats`, `model`, `settings`, `audio` (`t0_sec`,
  `sample_rate`, `accepted_samples`, `sha256` of the accepted samples), `complete` (false with `problems` if the
  diarizer failed), `final_changed` (always empty; a non-empty list would be an internal error). The closed analysis
  stays queryable until `release` or a new `live_open` of that name.
- **Abort** `{"op":"live_abort","track":…}` → terminal `live_aborted`; acted on when read: audio queued behind it is
  dropped, a piece being processed stops at the next 0.5 s.
- **Failure**: `error` with `track_failed: true` (+ generation); further audio gets `track_failed`; close
  (`complete:false`) or abort.

## 7. Who said this? (`attribute`)

`{"op":"attribute","id":11,"job":"meeting-42","ranges":[{"start":61.2,"end":63.05}]}` (or `"track"`, + optional
`generation`) → `{"event":"attribution","generation":…,"results":[…]}`, one per range:
```json
{"start":61.2,"end":63.05,"speaker":2,"activity":0.91,"margin":0.87,"second":{"speaker":1,"activity":0.04},"speech_sec":1.6,"breakdown":[{"speaker":2,"sec":1.55}],"scored":{"start":61.2,"end":63.05,"clipped":false}}
{"start":70.0,"end":70.4,"speaker":null,"reason":"ambiguous","best":{…},"second":{…},"margin":0.04,…}
```
Each frame's slots are resolved to the voice they carry at that moment (two slots of one voice count once); each
voice's activity is averaged over frames where someone speaks (≥ `speech_floor` 0.2); the winner answers if ≥
`min_activity` (0.3) and ≥ `min_margin` (0.1) ahead of the next voice. **Only analysed audio is scored**: a range
is intersected with the analysed interval on both sides; empty intersection → `out_of_range` (with `analysed`),
or `not_yet_available` on an open track for audio past the frontier (any part of the range past it); partial →
scored on the intersection with `scored.clipped: true`. **Millisecond edges** (3.1, documenting what 3.0 did):
"past the frontier" and "clipped" ignore up to 5 ms (a range that sticks out by ≤ 5 ms counts as inside and is
`clipped: false`), `scored` reports the intersection to the millisecond, and the speech seconds are measured on the
10 ms diarizer frames covering it (a 1 ms intersection can report up to 0.02 s of speech). Do not use `scored` or
`breakdown` as word alignment. Other reasons: `no_speech`, `low_activity`, `ambiguous`,
`empty_range`. `breakdown`: seconds per voice active (≥ 0.5) in the range. On an open track the answer is evidence
as of now (`open: true`, `settled_until`); the closed track or after-call analysis gives the lasting one.

## 8. Embeddings (`embed`)

`{"op":"embed","id":12,"source":{"wav":"/path/call.wav"},"spans":[{"start":10.0,"end":14.2}],"pool":false}` →
`{"event":"embeddings","dim":512,"model_sha256":…,"pooled":false,"seconds":[…],"vectors":[[…]]}` (`null` for a span too
short). `pool: true`: one duration-weighted mean. Spans over 20 s are embedded in ≤ 20 s pieces and averaged.
Without a `job` name: ≤ 20 s of audio in total, answered at once; `"track"` instead of `source` reads an open
track's buffer (the last 120 s behind the frontier up to what was received; `out_of_buffer` otherwise). **With**
`"job":"name"`: an embedding job (≤ 6 h of audio) with `queued`/`started`/`progress`, pause, cancel, and the
`embeddings` event as its terminal. Same span, same vector, either way.

## 9. Identity and segmentation settings

Nemotron-3 has 8 speaker slots kept consistent through the stream. On top, every ~4 s of a voice's clean speech is
embedded and compared with its voice: two consecutive embeddings below `t_diff` mean the slot now carries another
voice (new id from that time); a new id whose first embedding matches an earlier voice (≥ `t_return`) is merged
into it (live: a `merges` entry). With all slots in use and ≥ 30% of the last 20 s unplaceable, the diarizer
restarts (new epoch, warm-up on the previous 10 s, at most once per 60 s). After the call (after-call only) voices
that sound alike (≥ `t_merge`) and never talk at once are merged. `options.identity` (validated): `enabled`,
`merge`, `t_same` 0.64, `t_diff` 0.29, `t_return` 0.58, `t_merge` 0.78, `embed_target_sec` 4, `embed_min_sec` 1.5,
`trust_sec` 8, `restart_on_overflow`, `overflow_ratio` 0.3, `overflow_window_sec` 20, `min_epoch_sec` 60.
`options.segmentation`: `preset` (`default` | `nemo_library`), `onset`, `offset`, `pad_onset`, `pad_offset`,
`min_duration_on`, `min_duration_off`; default 0.6/0.561/0.229/0.2/0.511/0.6. `options.attribution`: `speech_floor`,
`min_activity`, `min_margin`. Every effective value is echoed in `settings`, **exactly**: the single-precision ones
(`onset`, `offset`, `t_same`, `t_diff`, `t_return`, `t_merge`, `speech_floor`, `min_activity`, `min_margin`) as the
shortest decimal that identifies the value the worker used (`0.6`, `0.60001`, `0.60004`: reading it as a double and
casting to f32 gives that very value; 3.0 rounded to 4 decimals, so `0.60001` and `0.60004` both said `0.6`).
Defaults keep their short form. `settings.seeds` is still only a count; keep the seeds you sent with the run.

**Not in the worker (removed in protocol 3):** names/labels, anchors, `resolve`, voice profiles that rename, live
checkpoints and `resume`. Naming is Hex's (`NAMING-RULES.md`); crash recovery is a new generation with seeds
(flow 10a). `resolve` and `live_checkpoint` answer `unknown_op`; the removed option fields `bad_request`.

## 10. The three flows

**(a) Live call on two tracks, worker crash, new generation, after-call pass.**
1. `load`; `live_open` "mic" and "system" (two generations G1m, G1s; each track its own clock from 0). Stream audio;
   apply updates per section 6, keyed by generation. Hex records audio to disk itself.
2. Worker crash (stdout EOF without `bye`): G1m and G1s are lost (no terminal). Hex keeps, per track, the spans it
   received **as final** and the last `voices` per id (merged ids dropped); provisional spans of G1 are discarded.
3. Start a worker, `load`, and per track `live_open` with `t0_sec` = that track's last `settled_until` and
   `seeds` = G1's voices (`key` = Hex's own reference, e.g. "G1s/voice-2"). Resend the recorded audio from `t0_sec`
   (then live audio): G2 covers [t0_sec, …). The track's record = G1 finals cut at `t0_sec` + G2. G2 is never
   compared with G1 by number: its `voices[].seeds` say which G1 voice each G2 voice sounds like (measured on the
   public clip: both people's best seed was their own G1 voice, cosine 0.98–0.99, margin ≥ 0.8; Hex's threshold
   rule: NAMING-RULES section 4). Person-level facts live in Hex, so nothing a person confirmed depends on this.
4. After the call: `live_close` each track (or nothing, if the worker is gone), then `analyze` the saved recording
   (per track) with `seeds` (the people of this call), and `attribute` each transcript sentence. **This result
   replaces the live evidence**; Hex reconciles the person's facts against it (NAMING-RULES).

**(b) After-call pass with a dictation starting in the middle.** `analyze` → `queued`/`started`/`progress`. Dictation
starts: Hex sends `jobs_pause` (ack at once; the job stops between pieces; live tracks continue). Transcription done
and no other dictation running: `jobs_resume`. The terminal `result` is accepted only for its generation (and Hex
checks `settings`, `model`, `source.audio_sha256` against what it asked for). Cancel any time: `cancelling` then
`cancelled`.

**(c) A person's fixes, then a rerun with a different setting.** The person confirms "line [61.2, 63.0] is Alice",
renames voice 3 to Bob (using line [300.1, 304.0]), says voices 2 and 5 are the same person. All of that is stored by
Hex as facts with their evidence (times, the analysis generation, the line's words); the worker is told nothing.
For names, Hex asks the worker only for evidence: `attribute` (each fact's line → voice, one-person check) and
`embed` (the line's clean speech) against the retained analysis, and applies NAMING-RULES. A rerun with another
setting (`analyze` with e.g. `options.segmentation.preset: "nemo_library"`) is a new generation with new voice
numbers; Hex re-derives every name from the same facts against the new evidence (a fact whose line no longer
yields a vote becomes a question, never a silent loss), and its `settings` record what changed.

## 11. Host checklist

1. Spawn; read `ready`; `protocol == 3`. Drain stdout/stderr on their own threads; write stdin from a thread that
   may block; keep a kill deadline (e.g. 15 s after `shutdown`), then reap.
2. `load` from `models/manifest.json`; on any load error run without speakers.
3. Key everything by generation. Expect exactly one terminal per generation while the worker lives; treat EOF
   without `bye` as losing every open generation.
4. Live: apply section 6; never treat provisional spans as lasting; keep finals, `settled_until` and the last
   voices per track for a crash (flow a).
5. After the call: `analyze` the recording; that result is authoritative; `attribute` sentences; `null` = unknown.
6. `jobs_pause` around every dictation, `jobs_resume` after the last one's transcription.
7. Names, merges by a person, remembered voices: Hex, per `NAMING-RULES.md`, from this evidence.

## 12. Changes

### Since the version the host was built against (3 → 3.1, 2026-11-26)

Wire format: nothing removed or renamed; one new optional field (`ready.protocol_minor`); `ready.protocol` is still 3.
Each item: what changed, and **what the host must do**.

1. **A rejected control has no effect** (review F1). `live_abort`, `cancel`, `jobs_pause`, `jobs_resume`, `shutdown`
   with an unknown field are answered `bad_request` + `rejected: true` and do nothing (3.0 dropped the track's audio,
   acknowledged a pause, cancelled the job, started the exit watchdog). *Host:* treat `rejected: true` as "nothing
   happened"; resend a corrected request. A rejected `shutdown` leaves the worker running.
2. **Seeds that cannot be normalised are refused at admission** (review F4): `bad_request`, `rejected: true`, for
   `analyze` and `live_open` (rule in section 4). 3.0 admitted them and then returned null scores, failed the job
   `internal`, or lost a live close's terminal. *Host:* send L2-normalised vectors (or any finite vector with a
   sensible scale); on this error run the call without seeds and say so.
3. **No event follows a generation's terminal; a failing close still ends the track** (review F5, F4). Late `progress`
   after a `cancelled`/`worker_exit` is gone, `cancelling` never follows a terminal, a cancel of a job that has just
   ended is `unknown_job` every time (3.0: sometimes `cancelling`), and a panic while closing a track ends it with an
   `error` terminal (`code: "internal"`, with `generation`) instead of no terminal. *Host:* keep latching the first
   terminal and ignoring anything later (harmless now, still the right defence); on `unknown_job` after `cancel`,
   expect (or already hold) the terminal.
4. **Settings are echoed exactly** (review F6): `0.60001` is echoed as `0.60001`, not `0.6`. *Host:* do not compare echoed
   settings to a 4-decimal rounding; compare after casting to f32, or compare what you sent (keep it with the run).
5. **`embedding_sec`, `identity_confident` and `stats.embedded_audio_sec` count embedded audio only** (review F7).
   Spans, ids, voice vectors, seed scores and every other field are unchanged (measured on the three public clips,
   after-call and live: identical DER, spans and update stream apart from these two fields; ES2004a live voice 2 went
   from "8.8 s, confident" to "6.1 s, not confident"). *Host:* nothing to change; a voice may now be unconfident where
   3.0 said confident, which is the truthful reading of the audio.
6. **Clarifications only** (no behaviour change): millisecond/frame semantics of `attribute` (section 7), a refused
   `load` is a non-attempt (section 3), the 5 ms tolerance and 10 ms frames are not word alignment (section 2).
7. **Version strings:** `ready.protocol_minor: 1`; the worker is `hexspk-worker 0.1.1` (in `ready.worker`, `model.worker`
   of every result, so a result says which engine made it). *Host:* record it with the run; pin the executable hash too.

### Worker 0.1.2 (2026-11-26): live identity from audio still in the ring

Wire format and protocol unchanged (`protocol 3`, `protocol_minor 1`); `ready.worker` / `model.worker` say `hexspk-worker 0.1.2`.

1. **Live identity decisions count only audio really embedded** (the stricter half of review F7 that 3.1 held back). On a
   live track, an identity embedding request whose audio has partly left the 120 s ring is embedded from what is left and
   weighed by that length in every decision (voice mean, trust, merges); if what is left of such a request is shorter than
   `embed_min_sec`, no embedding is made. A request wholly in the ring is unchanged. After-call analysis never has a ring:
   its results are identical to 0.1.1 to the decimal (DER, spans, voices; `raw/live1/` measurements).
2. **Measured on the three public clips, live, 137 ms pieces** (new live baseline): dxbbt identical (DER 3.0487, 3 voices,
   37 spans, same update stream); ES2004a DER 17.1998 → **15.2658**, 5 → **4 voices** (the true count; the fifth came from
   an embedding of a 1.7 s sliver), 179 → 178 spans; cvofp DER 5.0837 and spans unchanged, update stream differs. *Host:*
   nothing to change; re-baseline anything that compares live update streams.

### Changes from version 2

Removed: `resolve`, `live_checkpoint`, `options.anchors`/`profiles`/`resolve`, `live_open.options.resume` and
`checkpoint_every_sec`, span and voice `label`, `revision`, `checkpoint` in closes. Renamed: `instance` →
`generation`; `retract` → `remove`; `aliases` → `merges` (`from`/`into`); `speakers` → `voices`. New: `seeds`
(scored only); `t0_sec`; `settled_until`; strict finality (a final span never changes; v2 allowed its voice to change
and its times to be split); one update per model chunk and piece-size determinism; `live_audio` ≤ 30 s;
`attribute` clipped on both sides of the analysed interval (v2 answered before it) and a 7 200 s budget; `embed` ≤
20 s synchronous or as a job; `jobs_pause`/`resume` acknowledged by the reader; terminal events for every generation
including queued-cancelled jobs, aborts and worker exit; `rejected` errors; unknown fields refused; `settings`,
`source.audio_sha256` and `audio.sha256` provenance; no after-call merge pass on live tracks (`similar_voices`
instead); merges reported as `{into, cosine}` (v2 could say `{from:1, to:1}`); limits on tracks (8) and retained
analyses (32).
