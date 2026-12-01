#!/usr/bin/env bash
# One-command build of hexspk-worker from a clean checkout (macOS arm64 or Linux x86_64).
#   ./build.sh            -> dist/bin/hexspk-worker + dist/lib/* (runtimes) + dist/share/licenses
#   ./build.sh --test     -> also runs the unit tests and the protocol test suite (needs models: ./install-models.sh)
# Network is used only here (pinned, hash-checked downloads of the two prebuilt runtimes and Rust crates).
# The worker itself never touches the network.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
OS=$(uname -s); ARCH=$(uname -m)
case "$OS/$ARCH" in
  Darwin/arm64)
    NEMO_TGZ=nemo-speech-0.3.0-macos-aarch64-metal.tar.gz
    NEMO_SHA=2b972ed8b5dba07492212acf8cb75cbf34ecb141198ffa1997febe84b7c4d9ed
    SHERPA_TGZ=sherpa-onnx-v2.0.3-osx-arm64-shared-no-tts-lib.tar.bz2
    SHERPA_SHA=fb8854a17d2abd0704217da577a555a6b4b949f509f54f6e5386ded7c74b8818
    SHA="shasum -a 256";;
  Linux/x86_64)
    NEMO_TGZ=nemo-speech-0.3.0-linux-x86_64-cpu.tar.gz
    NEMO_SHA=255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e
    SHERPA_TGZ=sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib.tar.bz2
    SHERPA_SHA=7e8dcc277dfab8efdb4a3461df46983fa565a95313732ecb4ae1682f0b3ff58d
    SHA="sha256sum";;
  *) echo "unsupported platform $OS/$ARCH (macOS arm64 or Linux x86_64)"; exit 1;;
esac
NEMO_URL=https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.0/$NEMO_TGZ
SHERPA_URL=https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$SHERPA_TGZ

fetch() { # url file sha
  local url=$1 f=$2 want=$3
  if [ ! -f "third_party/$f" ] || [ "$($SHA "third_party/$f" | cut -d' ' -f1)" != "$want" ]; then
    echo "downloading $f"; curl -fsSL --retry 3 -o "third_party/$f.part" "$url"; mv "third_party/$f.part" "third_party/$f"
  fi
  local got; got=$($SHA "third_party/$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "HASH MISMATCH for $f: $got (want $want)"; rm -f "third_party/$f"; exit 1; }
}
mkdir -p third_party
fetch "$NEMO_URL" "$NEMO_TGZ" "$NEMO_SHA"
fetch "$SHERPA_URL" "$SHERPA_TGZ" "$SHERPA_SHA"
NEMO_DIR=$ROOT/third_party/nemo; SHERPA_DIR=$ROOT/third_party/sherpa
if [ ! -f "$NEMO_DIR/.ok-$NEMO_SHA" ]; then rm -rf "$NEMO_DIR"; mkdir -p "$NEMO_DIR"; tar xzf "third_party/$NEMO_TGZ" -C "$NEMO_DIR" --strip-components=1; touch "$NEMO_DIR/.ok-$NEMO_SHA"; fi
if [ ! -f "$SHERPA_DIR/.ok-$SHERPA_SHA" ]; then rm -rf "$SHERPA_DIR"; mkdir -p "$SHERPA_DIR"; tar xjf "third_party/$SHERPA_TGZ" -C "$SHERPA_DIR" --strip-components=1; touch "$SHERPA_DIR/.ok-$SHERPA_SHA"; fi

command -v cargo >/dev/null || { [ -x "$HOME/.cargo/bin/cargo" ] && export PATH="$HOME/.cargo/bin:$PATH"; }
export HEXSPK_NEMO_DIR=$NEMO_DIR HEXSPK_SHERPA_DIR=$SHERPA_DIR
export CARGO_TARGET_DIR=$ROOT/target
( cd worker && cargo build --release --locked 2>&1 | tail -3; test ${PIPESTATUS[0]} -eq 0 ) || ( cd worker && cargo build --release 2>&1 | tail -20; exit 1 )

# dist layout: bin/ + lib/ (only the libraries the worker actually loads)
rm -rf dist; mkdir -p dist/bin dist/lib dist/share/licenses/nemo-speech dist/share/licenses/sherpa-onnx
cp target/release/hexspk-worker dist/bin/
if [ "$OS" = Darwin ]; then
  # copy the worker's @rpath dependency closure from the two runtimes
  todo="$(otool -L target/release/hexspk-worker | awk '/@rpath/{print $1}' | sed 's|@rpath/||')"
  while [ -n "$todo" ]; do
    next=""
    for f in $todo; do
      [ -f "dist/lib/$f" ] && continue
      src=""; for d in "$NEMO_DIR/lib" "$SHERPA_DIR/lib"; do [ -e "$d/$f" ] && src="$d/$f" && break; done
      [ -n "$src" ] || { echo "missing dependency $f"; exit 1; }
      cp -L "$src" "dist/lib/$f"
      next="$next $(otool -L "dist/lib/$f" | awk '/@rpath/{print $1}' | sed 's|@rpath/||' | grep -v "^$f$" || true)"
    done
    todo="$next"
  done
  # Metal backend is loaded by ggml at run time, not linked: ship it explicitly.
  cp -L "$NEMO_DIR/lib/libggml-metal.0.dylib" dist/lib/ 2>/dev/null || true
  # ad-hoc sign after copying so macOS will load them
  codesign --force -s - dist/lib/*.dylib dist/bin/hexspk-worker >/dev/null 2>&1 || true
else
  # copy the worker's full dependency closure from the two runtimes
  for f in $(LD_LIBRARY_PATH="$NEMO_DIR/lib:$SHERPA_DIR/lib" ldd target/release/hexspk-worker | awk '/=> \//{print $3}' | grep -E "$NEMO_DIR|$SHERPA_DIR"); do cp -L "$f" dist/lib/; done
fi
cp -r "$NEMO_DIR/share/licenses/nemo-speech/." dist/share/licenses/nemo-speech/ 2>/dev/null || true
cp licenses/sherpa-onnx-LICENSE dist/share/licenses/sherpa-onnx/LICENSE
mkdir -p dist/share/licenses/onnxruntime && cp licenses/onnxruntime-NOTE.txt dist/share/licenses/onnxruntime/NOTE.txt
cp PROTOCOL.md dist/ 2>/dev/null || true
echo "built: $ROOT/dist/bin/hexspk-worker ($(du -sh dist | cut -f1) total)"
dist/bin/hexspk-worker --version

if [ "${1:-}" = "--test" ]; then
  # unit-test binaries live in target/*/deps, where the dist rpath (../lib) does not apply
  ( cd worker && DYLD_LIBRARY_PATH="$NEMO_DIR/lib:$SHERPA_DIR/lib" LD_LIBRARY_PATH="$NEMO_DIR/lib:$SHERPA_DIR/lib" cargo test --release 2>&1 | tail -5 )
  python3 tests/test_naming.py
  python3 tests/test_protocol.py
fi
