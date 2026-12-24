import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

from src.worker import Worker, download, preview

# Work functions run in a spawned child, so they must stay importable at module level.


def count(narrator, tag, n):
    for i in range(n):
        yield dict(type="tick", tag=tag, i=i, pid=os.getpid())


def fail(narrator, message):
    yield dict(type="tick", pid=os.getpid())
    raise ValueError(message)


def stall(narrator, seconds):
    yield dict(type="started", pid=os.getpid())
    time.sleep(seconds)
    yield dict(type="late")


def crash(narrator):
    os._exit(3)
    yield  # pragma: no cover


ENGINE = "omnivoice"
SLEEP = 60  # Far longer than any wait below, so a prompt return proves the sleep was cut short.


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker()
        self.addCleanup(self.worker.stop)

    def test_relays_events_and_ends_at_marker(self):
        events = list(self.worker.run(ENGINE, count, "a", 3))
        self.assertEqual([(e["tag"], e["i"]) for e in events], [("a", 0), ("a", 1), ("a", 2)])
        self.assertNotEqual(events[0]["pid"], os.getpid())

    def test_reuses_process_across_jobs(self):
        first = list(self.worker.run(ENGINE, count, "a", 1))
        second = list(self.worker.run(ENGINE, count, "b", 2))
        self.assertEqual([e["tag"] for e in second], ["b", "b"])
        self.assertEqual(first[0]["pid"], second[0]["pid"])

    def test_new_engine_gets_new_process(self):
        first = list(self.worker.run("omnivoice", count, "a", 1))
        second = list(self.worker.run("kokoro", count, "b", 1))
        third = list(self.worker.run("kokoro", count, "c", 1))
        self.assertNotEqual(first[0]["pid"], second[0]["pid"])
        self.assertEqual(second[0]["pid"], third[0]["pid"])
        self.assertEqual(self.worker.engine, "kokoro")

    def test_exception_becomes_error_event_and_worker_survives(self):
        events = list(self.worker.run(ENGINE, fail, "boom"))
        self.assertEqual(events[1:], [{"type": "error", "message": "boom"}])
        after = list(self.worker.run(ENGINE, count, "next", 1))
        self.assertEqual(after[0]["tag"], "next")
        self.assertEqual(after[0]["pid"], events[0]["pid"])

    def test_child_exit_raises_runtime_error(self):
        with self.assertRaisesRegex(RuntimeError, "ended unexpectedly"):
            list(self.worker.run(ENGINE, crash))
        self.assertEqual(len(list(self.worker.run(ENGINE, count, "next", 1))), 1)

    def test_kill_from_other_thread_interrupts_blocked_job(self):
        job = self.worker.run(ENGINE, stall, SLEEP)
        started = next(job)
        timer = threading.Timer(0.3, self.worker.kill)
        timer.start()
        self.addCleanup(timer.cancel)
        begin = time.monotonic()
        with self.assertRaises(RuntimeError):
            next(job)
        self.assertLess(time.monotonic() - begin, 10)
        after = list(self.worker.run(ENGINE, count, "next", 1))
        self.assertEqual(after[0]["tag"], "next")
        self.assertNotEqual(after[0]["pid"], started["pid"])

    def test_abandoned_job_does_not_leak_events(self):
        job = self.worker.run(ENGINE, count, "old", 50)
        self.assertEqual(next(job)["tag"], "old")
        job.close()
        events = list(self.worker.run(ENGINE, count, "new", 2))
        self.assertEqual([(e["tag"], e["i"]) for e in events], [("new", 0), ("new", 1)])

    def test_abandoned_blocked_job_is_killed(self):
        job = self.worker.run(ENGINE, stall, SLEEP)
        started = next(job)
        process = self.worker.process
        begin = time.monotonic()
        job.close()
        self.assertLess(time.monotonic() - begin, 10)
        process.join(timeout=5)  # kill() only signals. Reaping is left to stop() or the next run().
        self.assertEqual(process.exitcode, -signal.SIGKILL)
        after = list(self.worker.run(ENGINE, count, "next", 1))
        self.assertEqual(after[0]["tag"], "next")
        self.assertNotEqual(after[0]["pid"], started["pid"])

    def test_killed_flag_set_by_kill_and_reset_by_next_run(self):
        list(self.worker.run(ENGINE, count, "a", 1))
        self.assertFalse(self.worker.killed)
        self.worker.kill()
        self.assertTrue(self.worker.killed)
        self.assertEqual(len(list(self.worker.run(ENGINE, count, "b", 1))), 1)
        self.assertFalse(self.worker.killed)

    def test_stop_leaves_no_live_process(self):
        list(self.worker.run(ENGINE, count, "a", 1))
        process = self.worker.process
        self.assertTrue(process.is_alive())
        self.worker.stop()
        self.assertFalse(process.is_alive())
        self.assertIsNone(self.worker.process)
        self.assertIsNone(self.worker.engine)
        self.worker.stop()  # A second stop, and a stop with no process, must be harmless.
        self.assertEqual(len(list(self.worker.run(ENGINE, count, "again", 1))), 1)



class PreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "preview.wav"
        self.engine = Mock()
        self.engine.synthesize.return_value = (np.full(2400, 0.1), 24000)
        self.narrator = Mock(return_value=self.engine)

    def test_offers_the_voice_clip(self):
        self.engine.voice_sample = (np.full(1200, 0.25), 16000, "Jó estét.")
        [event] = preview(self.narrator, {"engine_name": "omnivoice", "style_prompt": "female"}, "Szia.", self.path)
        self.narrator.assert_called_once_with(engine_name="omnivoice", style_prompt="female")
        self.assertEqual(event["path"], self.path)
        self.assertTrue(self.path.is_file())
        self.assertEqual(event["voice_text"], "Jó estét.")
        self.assertEqual(event["voice_clip"].parent, self.path.parent)
        self.assertNotEqual(event["voice_clip"], self.path)
        with wave.open(str(event["voice_clip"])) as stream:
            self.assertEqual((stream.getframerate(), stream.getnframes()), (16000, 1200))

    def test_no_clip_without_voice_sample(self):
        for sample in ("not set", None):
            with self.subTest(sample):
                if sample is None:
                    self.engine.voice_sample = None
                [event] = preview(self.narrator, {"engine_name": "kokoro"}, "Hello.", self.path)
                self.assertEqual(event, {"type": "preview", "path": self.path})
                self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ["preview.wav"])



class DownloadTests(unittest.TestCase):
    SIBLINGS = [SimpleNamespace(rfilename=name, size=size) for name, size in
                [("config.json", 100), ("kokoro-v1_0.pth", 1000), ("voices/af.pt", 50), ("voices/bf.pt", 50),
                 ("README.md", 10), ("voices/notes.txt", None)]]

    def setUp(self):
        from src.catalog import repo_folder

        self.blobs = repo_folder("org/model") / "blobs"
        self.calls = []

    def fetch(self, chunks, pause=0.3, error=None):
        def snapshot_download(repo, allow_patterns=None):
            self.calls.append((repo, allow_patterns))
            self.blobs.mkdir(parents=True, exist_ok=True)
            for n, size in enumerate(chunks):
                time.sleep(pause)
                (self.blobs / f"blob{n}").write_bytes(b"x" * size)
            if error:
                raise error
            return "snapshot"
        return snapshot_download

    def run_download(self, files, fetch):
        api = Mock()
        api.return_value.model_info.return_value = SimpleNamespace(siblings=self.SIBLINGS)
        with patch("huggingface_hub.HfApi", api), patch("huggingface_hub.snapshot_download", fetch):
            events = list(download(None, "org/model", files))
        api.return_value.model_info.assert_called_once_with("org/model", files_metadata=True)
        return events

    def test_progress_then_done(self):
        files = ("config.json", "voices/*.pt")
        events = self.run_download(files, self.fetch([50, 50, 50, 50, 70]))
        self.assertEqual(self.calls, [("org/model", list(files))])
        progress = [e for e in events[:-1]]
        self.assertGreaterEqual(len(progress), 2)
        self.assertTrue(all(e["type"] == "download" and e["total"] == 200 and e["repo"] == "org/model"
                            for e in progress))
        done = [e["done"] for e in progress]
        self.assertEqual(done, sorted(done))
        self.assertLess(done[0], 200)
        self.assertEqual(done[-1], 200)  # 270 bytes on disk, capped at the total.
        self.assertEqual(events[-1], {"type": "downloaded", "repo": "org/model", "total": 200})

    def test_whole_repository(self):
        from src.catalog import file_list

        listed = []

        def fetch(repo, allow_patterns=None):
            listed.append(json.loads(file_list(repo).read_text(encoding="utf-8")))  # Written before the download.
            return self.fetch([10], pause=0)(repo, allow_patterns)

        events = self.run_download(None, fetch)
        self.assertEqual(self.calls, [("org/model", None)])
        self.assertEqual(listed, [[s.rfilename for s in self.SIBLINGS]])
        self.assertEqual(events[-1]["total"], 1210)

    def test_named_files_write_no_list(self):
        from src.catalog import file_list

        self.run_download(("config.json",), self.fetch([10], pause=0))
        self.assertFalse(file_list("org/model").exists())

    def test_errors_propagate(self):
        with self.assertRaisesRegex(OSError, "network down"):
            self.run_download(("config.json",), self.fetch([40], pause=0.1, error=OSError("network down")))
        api = Mock()
        api.return_value.model_info.side_effect = RuntimeError("no such repo")
        with patch("huggingface_hub.HfApi", api), patch("huggingface_hub.snapshot_download") as fetch:
            with self.assertRaisesRegex(RuntimeError, "no such repo"):
                list(download(None, "org/model", None))
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
