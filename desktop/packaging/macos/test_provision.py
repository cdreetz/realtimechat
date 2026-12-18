"""Offline tests. No Prime calls, installs, background processes or GPU access."""
import contextlib
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import provision as p


VISION_BOOTSTRAP = (b'"${clean[@]}" "RT_WHISPER_VARIANT=${RT_WHISPER_VARIANT-small.en}" '
                    b'"RT_PRIVATE_VISION=${RT_PRIVATE_VISION-0}" "$scripts/models.sh"\n')


def bundle(path, extra=None, corrupt=False, bootstrap=b"fixture"):
    files = {"bin/rt-gateway": b"gateway", "bin/llama-server": b"planner",
             "packaging/prime/bootstrap.sh": bootstrap}
    files["SHA256SUMS"] = b"".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode() for name, data in files.items())
    if corrupt:
        files["bin/rt-gateway"] = b"modified"
    with tarfile.open(path, "w:gz") as archive:
        root = tarfile.TarInfo(p.BUNDLE)
        root.type, root.mode = tarfile.DIRTYPE, 0o755
        archive.addfile(root)
        for name, data in files.items():
            entry = tarfile.TarInfo(f"{p.BUNDLE}/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        if extra:
            archive.addfile(extra)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Cli(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "my $bundle.tar.gz"
        self.digest = bundle(self.path)
        self.args = ["abc123", "--archive", str(self.path), "--sha256", self.digest]
        self.run = stack.enter_context(patch.object(subprocess, "run"))
        self.ok = subprocess.CompletedProcess([], 0, b"")
        self.bad = subprocess.CompletedProcess([], 1, b"private-data")
        self.run.return_value = self.ok

    def invoke(self, args, code=1):
        text = io.StringIO()
        with contextlib.redirect_stderr(text), contextlib.redirect_stdout(text):
            self.assertEqual(p.main(args), code)
        self.assertNotIn("private-data", text.getvalue())
        return text.getvalue()

    def test_bad_arguments_and_paths_never_contact_prime(self):
        for args in [[], self.args[:-2], ["--status", *self.args], ["--flag", *self.args[1:]],
                     ["abc123", "--status", "--private-vision"], [*self.args, "--private-vision=1"],
                     ["a;exit", *self.args[1:]], [*self.args[:-1], self.digest + "\n"],
                     [*self.args[:-1], "0"*64]]:
            self.invoke(args)
        self.path.symlink_to(self.path.rename(self.path.with_name("target")))
        self.invoke(self.args)
        self.path.unlink()
        os.mkfifo(self.path)
        self.invoke(self.args)
        self.run.assert_not_called()

    def test_refuse_unsafe_members_even_with_matching_hash(self):
        for name, kind in [("../escape", tarfile.REGTYPE), ("/escape", tarfile.REGTYPE),
                           ("elsewhere/file", tarfile.REGTYPE),
                           (p.BUNDLE + "/a/../b", tarfile.REGTYPE),
                           (p.BUNDLE + "/link", tarfile.SYMTYPE),
                           (p.BUNDLE + "/link", tarfile.LNKTYPE),
                           (p.BUNDLE + "/bin/rt-gateway", tarfile.REGTYPE)]:
            extra = tarfile.TarInfo(name)
            extra.type = kind
            self.invoke([*self.args[:-1], bundle(self.path, extra)])
        self.run.assert_not_called()

    def test_uploads_just_the_pinned_copy_and_detaches_after_verification(self):
        old = self.path.read_bytes()
        seen = []

        def cli(argv, **kwargs):
            self.assertEqual(argv[:3], ["prime", "--plain", "sandbox"])
            self.assertEqual(argv[4], "abc123")
            self.assertNotIn("private-data", repr((argv, kwargs)))
            self.assertNotIn(str(self.path), repr(argv))
            seen.append(argv[3])
            if seen == ["run"]:
                self.path.write_bytes(b"replacement")
                self.assertIn(p.RESERVE, argv[-1])
            elif argv[3] == "upload":
                self.assertEqual(Path(argv[5]).read_bytes(), old)
                self.assertEqual(argv[6:], [p.UPLOAD])
            else:
                self.assertEqual(argv[5:], ["--", "bash", "-c", p.ROOT + p.PATHS + p.VERIFY + p.LAUNCH,
                                            "provision", self.digest])
                self.assertIn("nohup env -i", p.LAUNCH)
                self.assertIn("</dev/null", p.LAUNCH)
            return self.ok

        self.run.side_effect = cli
        with patch.dict(os.environ, {"RT_CHAT_API_KEY": "private-data", "OPENAI_API_KEY": "private-data"}):
            self.invoke(self.args, 0)
        self.assertEqual(seen, ["run", "upload", "run"])
        self.assertFalse(Path(self.run.call_args_list[1].args[0][5]).exists())

    def test_private_vision_is_explicit_and_only_reaches_detached_bootstrap(self):
        self.args[-1] = bundle(self.path, bootstrap=VISION_BOOTSTRAP)
        for extra in ([], ["--private-vision"]):
            self.run.reset_mock()
            with patch.dict(os.environ, {"RT_PRIVATE_VISION": "private-data",
                                         "RT_CHAT_API_KEY": "private-data"}):
                self.invoke(self.args + extra, 0)
            reserve, upload, start = self.run.call_args_list
            for command in (reserve, upload, start):
                self.assertNotIn("private-data", repr(command))
                self.assertNotIn("RT_PRIVATE_VISION", command.kwargs["env"])
            self.assertNotIn("RT_PRIVATE_VISION", repr((reserve, upload)))
            script = start.args[0][-3]
            self.assertEqual(script.count("RT_PRIVATE_VISION"), int(bool(extra)))
            if extra:
                self.assertIn("exec env RT_PRIVATE_VISION=1 packaging/prime/bootstrap.sh", script)
            self.assertEqual(script.replace("env RT_PRIVATE_VISION=1 ", ""),
                             p.ROOT + p.PATHS + p.VERIFY + p.LAUNCH)

    def test_private_vision_rejects_legacy_or_untrusted_bootstrap_before_prime(self):
        for script in (b"legacy", b"# " + VISION_BOOTSTRAP,
                       b'"${clean[@]}" # "RT_PRIVATE_VISION=${RT_PRIVATE_VISION-0}"',
                       b"case ${RT_PRIVATE_VISION-0} in\n", b"x" * 131072 + b"\n" + VISION_BOOTSTRAP):
            digest = bundle(self.path, bootstrap=script)
            result = self.invoke([*self.args[:-1], digest, "--private-vision"])
            self.assertIn("lacks private vision support", result)
        bundle(self.path, bootstrap=VISION_BOOTSTRAP)
        self.assertIn("SHA-256 mismatch", self.invoke([*self.args, "--private-vision"]))
        self.run.assert_not_called()

    def test_private_vision_accepts_current_bundled_bootstrap(self):
        script = Path(__file__).resolve().parents[1] / "prime/bootstrap.sh"
        digest = bundle(self.path, bootstrap=script.read_bytes())
        self.invoke([*self.args[:-1], digest, "--private-vision"], 0)
        self.assertEqual(self.run.call_count, 3)

    def test_refusals_never_retry_or_continue(self):
        for n in range(3):
            self.run.reset_mock()
            self.run.side_effect = [self.ok]*n + [self.bad]
            self.invoke(self.args)
            self.assertEqual(self.run.call_count, n+1)

    def test_status_is_one_read_only_command_with_fixed_output(self):
        for lines, code in [(b"RT_PROVISION_STATUS=started\n", 0), (b"unknown", 1),
                            (b"RT_PROVISION_STATUS=started\nRT_PROVISION_STATUS=stopped\n", 1)]:
            self.run.reset_mock()
            self.run.return_value = subprocess.CompletedProcess([], 0, b"private-data\n" + lines)
            self.invoke(["abc123", "--status"], code)
            self.run.assert_called_once()
            self.assertEqual(self.run.call_args.args[0][3:],
                             ["run", "abc123", "--", "bash", "-c", p.ROOT + p.PATHS + p.STATUS])


@unittest.skipUnless(sys.platform == "linux", "Linux sandbox guard scripts")
class RemoteGuards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.upload = self.root / ".rt-provision" / Path(p.UPLOAD).name

    def check(self, body, digest="", ok=True, gpu="NVIDIA H200, 9.0"):
        # Only pre-launch checks, with a scratch working directory and fake
        # GPU. Never execute the detached launcher, apt or the uploaded file.
        self.assertIn(body, [p.RESERVE, p.VERIFY, p.STATUS])
        self.assertNotIn("/root", body)
        header = """set -euo pipefail
umask 077
apt-get() { exit 99; }
nvidia-smi() { echo "$GPU"; }
"""
        result = subprocess.run(["bash", "-c", header + p.PATHS + body, "test", digest],
                                env=dict(PATH="/usr/bin:/bin", HOME=str(self.root), GPU=gpu),
                                cwd=self.root, capture_output=True, timeout=5)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout

    def test_reservation_and_replay(self):
        self.check(p.RESERVE, ok=False, gpu="NVIDIA A100, 8.0")
        self.check(p.RESERVE)
        self.check(p.RESERVE, ok=False)
        digest = bundle(self.upload)
        self.check(p.VERIFY, digest)
        self.assertTrue((self.root / "rt").is_dir())
        self.check(p.VERIFY, digest, ok=False)
        self.assertEqual(self.check(p.STATUS), b"RT_PROVISION_STATUS=incomplete\n")

    def test_existing_runtime_before_and_after_upload(self):
        runtime = self.root / "rt"
        runtime.symlink_to("missing")
        self.check(p.RESERVE, ok=False)
        runtime.unlink()
        self.check(p.RESERVE)
        digest = bundle(self.upload)
        runtime.mkdir()
        self.check(p.VERIFY, digest, ok=False)
        self.assertFalse((self.root / p.BUNDLE).exists())

    def test_remote_digest_and_manifest_are_both_required(self):
        self.check(p.RESERVE)
        digest = bundle(self.upload)
        self.upload.write_bytes(b"tampered")
        self.check(p.VERIFY, digest, ok=False)
        self.assertFalse((self.root / p.BUNDLE).exists())
        self.check(p.VERIFY, bundle(self.upload, corrupt=True), ok=False)
        self.assertFalse((self.root / "rt").exists())


if __name__ == "__main__":
    unittest.main()
