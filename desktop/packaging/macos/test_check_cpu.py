"""Offline Mac packaging regressions. No native compiler or desktop required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from acceptance import RESTART, SMOKE, STREAMED
from check_cpu import select_helper


class Packaging(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="Mac build ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.helper = self.root / "realtime-desktop"
        self.helper.touch(mode=0o755)
        self.out = self.root / "build/whisper-rs-sys-current/out"
        (self.out / "build").mkdir(parents=True)
        self.events = [
            {"reason": "build-script-executed", "out_dir": str(self.out)},
            {"reason": "compiler-artifact", "target": {"name": self.helper.name, "kind": ["bin"]},
             "features": ["local-asr"], "executable": str(self.helper), "fresh": True},
            {"reason": "build-finished", "success": True},
        ]
        self.cache = {"GGML_NATIVE": "OFF", "CMAKE_OSX_ARCHITECTURES": "arm64",
                      "GGML_ACCELERATE": "ON", "GGML_BLAS": "ON", "GGML_BLAS_VENDOR": "Apple",
                      "BUILD_SHARED_LIBS": "OFF"}
        self.commands = [
            {"file": "src/whisper.cpp", "command": 'clang++ -I"/a path/-mcpu=native" -c src/whisper.cpp'},
            {"file": "ggml-cpu.c", "arguments": ["clang", "-DGGML_USE_ACCELERATE", "-c", "ggml-cpu.c"]},
            {"file": "ggml-blas.cpp", "command": "clang++ -DGGML_BLAS_USE_ACCELERATE -c ggml-blas.cpp"},
        ]

    def check(self, arch="arm64", local=True):
        (self.out / "build/CMakeCache.txt").write_text(
            "".join(f"{key}:STRING={value}\n" for key, value in self.cache.items()))
        (self.out / "build/compile_commands.json").write_text(json.dumps(self.commands))
        return select_helper(map(json.dumps, self.events), arch, local)

    def test_current_build_even_with_unrelated_broken_cache(self):
        stale = self.root / "build/whisper-rs-sys-old/out/build"
        stale.mkdir(parents=True)
        (stale / "CMakeCache.txt").write_text("GGML_NATIVE:BOOL=ON\n")
        for arch in ("arm64", "x86_64"):
            self.cache["CMAKE_OSX_ARCHITECTURES"] = arch
            self.assertEqual(self.check(arch), self.helper)

    def test_feature_mismatch_failed_or_duplicate_artifact(self):
        with self.assertRaises(ValueError):
            self.check(local=False)
        self.events[-1]["success"] = False
        with self.assertRaises(ValueError):
            self.check()
        self.events[-1]["success"] = True
        self.events.insert(0, self.events[0])
        with self.assertRaises(ValueError):
            self.check()

    def test_no_local_speech_does_not_reuse_old_metadata(self):
        self.events.pop(0)
        with self.assertRaises(ValueError):
            self.check()
        self.events[0]["features"] = []
        self.assertEqual(self.check(local=False), self.helper)

    def test_wrong_architecture_native_tuning_and_non_apple_blas(self):
        for key, value in (("CMAKE_OSX_ARCHITECTURES", "x86_64"), ("GGML_NATIVE", "ON"),
                           ("GGML_BLAS_VENDOR", "OpenBLAS"), ("GGML_ACCELERATE", "OFF")):
            old = self.cache[key]
            self.cache[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check()
            self.cache[key] = old

    def test_incomplete_or_unaccelerated_commands(self):
        commands = self.commands
        for rows in ([], commands[1:], [commands[0], commands[2]]):
            self.commands = rows
            with self.assertRaises(ValueError):
                self.check()
        self.commands = commands
        commands[1]["arguments"].remove("-DGGML_USE_ACCELERATE")
        with self.assertRaises(ValueError):
            self.check()

    def test_effective_flags_override_cache_claims(self):
        for flag in ("-arch x86_64", "-mcpu=apple-m4", "-march=armv9-a+sme", "-mavx512f",
                     "-march=native", "-Xclang -target-feature -Xclang +sme", "@builder.rsp"):
            self.commands[0]["command"] = "clang++ -c src/whisper.cpp " + flag
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.check()

    def test_smoke_requires_clean_environment_positive_marker_and_success(self):
        app = self.root / "Test.app"
        contents = app / "Contents"
        (contents / "Resources/notices").mkdir(parents=True)
        for name in ("Realtime.icns", "third-party.json"):
            (contents / "Resources" / name).write_text("stub")
        (contents / "Helpers").mkdir()
        (contents / "Helpers/realtime-desktop").touch(mode=0o755)
        (contents / "MacOS").mkdir()
        for name in ("codesign", "plutil"):
            stub = self.root / name
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)
        launcher = contents / "MacOS/RealtimeDesktop"
        old = (SMOKE + b"\n" + RESTART).decode()
        marker = old + "\n" + STREAMED.decode()
        env = dict(os.environ, PATH=str(self.root) + ":" + os.environ["PATH"], RT_GGUF_MODEL="private")
        for message, status, success in ((marker, 0, True), ("", 0, False),
                                         (old, 0, False), (marker + "\nextra", 0, False),
                                         (SMOKE.decode(), 0, False), (RESTART.decode(), 0, False),
                                         ("partial " + marker, 0, False), (marker, 1, False)):
            launcher.write_text('#!/bin/sh\n[ "$1" = --smoke-test ] && [ -z "$RT_GGUF_MODEL" ] || exit 2\n'
                                f"echo '{message}'\nexit {status}\n")
            launcher.chmod(0o755)
            result = subprocess.run(["bash", Path(__file__).with_name("smoke.sh"), app],
                                    env=env, capture_output=True, timeout=10)
            with self.subTest(message=message, status=status):
                self.assertEqual(result.returncode == 0, success, result.stderr)


if __name__ == "__main__":
    unittest.main()
