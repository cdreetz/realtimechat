# Linux release

Run `sh tests/package-linux.sh` from `desktop/` on a Linux x86-64 build host with recent Rust, GCC/G++, binutils, CMake, libclang, Python 3, GNU tar and coreutils. The default build includes optional local speech recognition. Use a clean build environment without custom target flags. The separate `target/dist-v3` directory avoids reusing the workspace's machine-specific whisper.cpp objects. Use a fresh target directory if the CMake include changes. For example, to qualify the same executable before packaging it, run the following commands.

```sh
export CMAKE_PROJECT_INCLUDE="$PWD/packaging/linux/x86-64-v3.cmake"
export CARGO_TARGET_DIR="$PWD/target/dist-v3"
cargo build --locked --release -p realtime-desktop --features local-asr
sh tests/package-linux.sh
```

Set `RT_LOCAL_ASR=0` for a separate x86-64 build without whisper.cpp. Archives are written to `target/packages`. The packager checks the generated compiler commands for machine-specific or AVX-512 flags. It records the required system libraries and symbol versions from the actual executable in `manifest.json`. Build on the oldest supported glibc distribution. CPU targeting alone does not make an executable compatible with older system libraries.

Before replacing an archive, the packager reads the compressed tar stream, compares each file with the staged manifest and checks the executable permission. It rejects missing, extra, duplicated or changed files. This catches packaging mistakes. Distribution still needs an independently trusted checksum or signature.

The release contains a license inventory and a best-effort copy of notices from the locked dependency sources. Check entries without bundled notices and any distribution obligations before public redistribution. Models, provider credentials and user state stay outside the package. Verify the unpacked executable on the intended target hardware.
