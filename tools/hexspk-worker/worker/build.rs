// Links the worker against the two pinned prebuilt runtimes that build.sh unpacks:
//   HEXSPK_NEMO_DIR   -> NeMo-Speech.cpp 0.3.0 release (lib/libnemo_speech_asr.*, ggml)
//   HEXSPK_SHERPA_DIR -> sherpa-onnx 2.0.3 shared C API (lib/libsherpa-onnx-c-api.*, onnxruntime)
// The finished program looks for both next to itself in ../lib (dist layout), then in the build dirs.
use std::env;
fn main() {
    let nemo = env::var("HEXSPK_NEMO_DIR").expect("HEXSPK_NEMO_DIR not set: run ./build.sh");
    let sherpa = env::var("HEXSPK_SHERPA_DIR").expect("HEXSPK_SHERPA_DIR not set: run ./build.sh");
    println!("cargo:rerun-if-env-changed=HEXSPK_NEMO_DIR");
    println!("cargo:rerun-if-env-changed=HEXSPK_SHERPA_DIR");
    println!("cargo:rustc-link-search=native={nemo}/lib");
    println!("cargo:rustc-link-lib=dylib=nemo_speech_asr_c");
    println!("cargo:rustc-link-search=native={sherpa}/lib");
    println!("cargo:rustc-link-lib=dylib=sherpa-onnx-c-api");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    if os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");
    } else {
        // RPATH (not RUNPATH) so the runtimes' own dependencies (ggml, onnxruntime) resolve from ../lib too.
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    }
}
