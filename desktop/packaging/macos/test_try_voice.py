"""Check voice shortcut ownership and cleanup without allocating a sandbox."""
import unittest
from unittest.mock import Mock, patch

import try_voice as voice


class Trial(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.sandbox = "a" * 24
        self.create = self.stub(voice, "create", self.sandbox)
        self.archive = self.stub(voice, "verified_archive", True)
        self.provision = self.stub(voice.provision, "main", 0)
        self.ready = self.stub(voice, "ready", None)
        self.connect = self.stub(voice.connect, "main", 0)
        self.stub(voice, "print", None)

    def stub(self, obj, name, result):
        context = patch.object(obj, name, return_value=result, create=True)
        self.addCleanup(context.stop)
        return context.start()

    def test_warm_never_deleted_or_reprovisioned(self):
        self.assertEqual(voice.run(self.client, self.sandbox, check_only=True), 0)
        self.create.assert_not_called()
        self.provision.assert_not_called()
        self.ready.assert_called_once_with(self.sandbox)
        self.connect.assert_called_once_with([self.sandbox, "--check-only"])
        self.client.delete.assert_not_called()

    def test_own_session_cleans_up_after_quit(self):
        self.assertEqual(voice.run(self.client), 0)
        self.client.wait_for_creation.assert_called_once_with(self.sandbox, max_attempts=90)
        self.provision.assert_called_once_with([self.sandbox, "--archive", str(voice.BUNDLE),
                                                "--sha256", voice.EXPECTED])
        self.connect.assert_called_once_with([self.sandbox], provisioned_profile="prime-small-en-v1")
        self.client.delete.assert_called_once_with(self.sandbox)

    def test_untrusted_archive_does_not_allocate(self):
        self.archive.return_value = False
        with self.assertRaises(voice.provision.Failure):
            voice.run(self.client)
        self.create.assert_not_called()
        self.client.delete.assert_not_called()

    def test_interrupted_setup_and_failed_provision_release_only_the_new_host(self):
        self.ready.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            voice.run(self.client)
        self.client.delete.assert_called_once_with(self.sandbox)
        self.client.delete.reset_mock()
        self.provision.return_value = 1
        self.assertEqual(voice.run(self.client), 1)
        self.client.delete.assert_called_once_with(self.sandbox)
        self.connect.assert_not_called()

    def test_no_retry_or_deletion_if_borrowed_gateway_drops(self):
        self.connect.return_value = 1
        self.assertEqual(voice.run(self.client, self.sandbox), 1)
        self.create.assert_not_called()
        self.client.delete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
