#!/usr/bin/env bash
# Explicit, one-time model install with pinned hashes. The worker never downloads anything.
#   ./install-models.sh [DEST_DIR] [--reuse FILE...]   (default DEST_DIR: ./models)
# --reuse: use already-downloaded copies (symlinked) when their sha256 matches the pin.
# Writes DEST_DIR/manifest.json, which is what a `load` request needs (path + sha256 per model).
set -euo pipefail
cd "$(dirname "$0")"
DEST=models; REUSE=()
while [ $# -gt 0 ]; do case "$1" in --reuse) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do REUSE+=("$1"); shift; done;; *) DEST=$1; shift;; esac; done
mkdir -p "$DEST"
SHA="sha256sum"; command -v sha256sum >/dev/null || SHA="shasum -a 256"
# role|file|sha256|url   (licences: report.md section 8)
MODELS=(
"diarizer|Nemotron-3-Diarization.q8_0.gguf|08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1|https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/f667ed73aee57d40cc39428eb768b4fd87a0a29e/Nemotron-3-Diarization.q8_0.gguf"
"embedder|3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx|98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5|https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)
for m in "${MODELS[@]}"; do
  IFS='|' read -r role file want url <<< "$m"
  out="$DEST/$file"
  if [ -e "$out" ] && [ "$($SHA "$out" | cut -d' ' -f1)" = "$want" ]; then echo "ok   $role $file"; continue; fi
  rm -f "$out"
  for r in "${REUSE[@]:-}"; do
    [ -n "$r" ] && [ -f "$r" ] && [ "$($SHA "$r" | cut -d' ' -f1)" = "$want" ] && ln -s "$(cd "$(dirname "$r")" && pwd)/$(basename "$r")" "$out" && echo "link $role $file -> $r" && break
  done
  if [ ! -e "$out" ]; then echo "get  $role $file"; curl -fsSL --retry 3 -o "$out.part" "$url"; mv "$out.part" "$out"; fi
  got=$($SHA "$out" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "HASH MISMATCH $file: $got"; rm -f "$out"; exit 1; }
done
ABS=$(cd "$DEST" && pwd)
{
  printf '{\n'
  first=1
  for m in "${MODELS[@]}"; do IFS='|' read -r role file want url <<< "$m"; [ $first = 1 ] || printf ',\n'; first=0
    printf '  "%s": {"path": "%s/%s", "sha256": "%s", "source": "%s"}' "$role" "$ABS" "$file" "$want" "$url"; done
  printf '\n}\n'
} > "$DEST/manifest.json"
echo "wrote $DEST/manifest.json"
