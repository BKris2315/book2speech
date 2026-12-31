import os
from pathlib import Path
import time
import unittest

from huggingface_hub import constants

from src import catalog
from src.catalog import CATALOG, Model, delete, file_list, hub_cache, repo_folder, status
from src.tts_engines import KOKORO_VOICES

WHOLE = Model("whole", "Whole", "Engine", "org/whole", "json", "x")
NAMED = Model("named", "Named", "Engine", "org/named", "json", "x", files=("config.json", "model.pth", "voices/*.pt"))


def cache(repo, snapshots=(), blobs=None, age=0):
    """A Hugging Face cache entry: blobs {name: size}, snapshots {revision: [files]}, newest last."""
    folder = repo_folder(repo)
    for name, size in (blobs or {}).items():
        (folder / "blobs").mkdir(parents=True, exist_ok=True)
        (folder / "blobs" / name).write_bytes(b"x" * size)
    for n, (revision, files) in enumerate(snapshots):
        snapshot = folder / "snapshots" / revision
        snapshot.mkdir(parents=True)
        for name in files:
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_text("file")
        stamp = time.time() - 1000 + 10 * n + age
        os.utime(snapshot, (stamp, stamp))
    return folder


class CacheTests(unittest.TestCase):
    def test_cache_location_is_the_hub_cache(self):
        self.assertEqual(hub_cache(), Path(constants.HF_HUB_CACHE))
        self.assertEqual(repo_folder("hexgrad/Kokoro-82M"), hub_cache() / "models--hexgrad--Kokoro-82M")

    def test_missing(self):
        self.assertEqual(status(WHOLE), ("missing", 0))
        cache(NAMED.repo, [("abc", [])])
        self.assertEqual(status(NAMED), ("missing", 0))

    def test_blobs_without_snapshot_are_partial(self):
        cache(WHOLE.repo, blobs={"a1": 300, "b2.incomplete": 200})
        self.assertEqual(status(WHOLE), ("partial", 500))

    def test_incomplete_blob_is_partial(self):
        cache(NAMED.repo, [("abc", ["config.json", "model.pth", "voices/af.pt"])], {"a1": 100, "b2.incomplete": 50})
        self.assertEqual(status(NAMED), ("partial", 150))
        cache(WHOLE.repo, [("abc", ["config.json"])], {"a1": 100, "b2.incomplete": 50})
        self.assertEqual(status(WHOLE), ("partial", 150))

    def test_whole_repo_with_snapshot_is_complete(self):
        cache(WHOLE.repo, [("abc", ["config.json"])], {"a1": 100, "b2": 23})
        self.assertEqual(status(WHOLE), ("complete", 123))

    def test_whole_repo_with_file_list(self):
        cache(WHOLE.repo, [("abc", ["config.json", "model.safetensors", "voices/af.pt"])], {"a1": 100})
        file_list(WHOLE.repo).write_text('["config.json", "model.safetensors", "voices/af.pt"]', encoding="utf-8")
        self.assertEqual(status(WHOLE), ("complete", 100))
        delete(WHOLE)
        # Stopped between two files: no .incomplete blob, but one listed file never arrived.
        cache(WHOLE.repo, [("abc", ["config.json", "voices/af.pt"])], {"a1": 100})
        file_list(WHOLE.repo).write_text('["config.json", "model.safetensors", "voices/af.pt"]', encoding="utf-8")
        self.assertEqual(status(WHOLE), ("partial", 100))

    def test_whole_repo_without_file_list_stays_complete(self):
        cache(WHOLE.repo, [("abc", ["config.json"])], {"a1": 100})
        self.assertFalse(file_list(WHOLE.repo).exists())
        self.assertEqual(status(WHOLE), ("complete", 100))

    def test_bad_file_list_falls_back_to_complete(self):
        cache(WHOLE.repo, [("abc", ["config.json"])], {"a1": 100})
        for content in ["", "not json", "[\"config.json\"", "null", "5", '"config.json"', '{"model.bin": 1}',
                        "[1, 2]", '[null]']:
            with self.subTest(content):
                file_list(WHOLE.repo).write_text(content, encoding="utf-8")
                self.assertEqual(status(WHOLE), ("complete", 100))

    def test_named_files_and_globs(self):
        for files, expected in [(["config.json", "model.pth", "voices/af.pt", "voices/bf.pt"], "complete"),
                                (["config.json", "voices/af.pt"], "partial"),
                                (["config.json", "model.pth"], "partial"),  # The glob matches nothing.
                                (["voices/af.pt"], "partial"),
                                (["README.md"], "partial")]:  # No wanted file, but blobs on disk.
            with self.subTest(files=files):
                delete(NAMED)
                cache(NAMED.repo, [("abc", files)], {"a1": 10})
                self.assertEqual(status(NAMED), (expected, 10))

    def test_newest_snapshot_decides(self):
        complete = ["config.json", "model.pth", "voices/af.pt"]
        cache(NAMED.repo, [("old", complete), ("new", ["config.json"])], {"a1": 10})
        self.assertEqual(status(NAMED)[0], "partial")
        delete(NAMED)
        cache(NAMED.repo, [("old", ["config.json"]), ("new", complete)], {"a1": 10})
        self.assertEqual(status(NAMED)[0], "complete")

    def test_delete(self):
        kept = cache(WHOLE.repo, [("abc", ["config.json"])], {"a1": 1})
        gone = cache(NAMED.repo, [("abc", ["config.json"])], {"a1": 1})
        delete(NAMED)
        self.assertFalse(gone.exists())
        self.assertTrue(kept.exists())
        delete(NAMED)  # Already gone: no error.
        self.assertEqual(status(NAMED), ("missing", 0))


class OfflineTests(unittest.TestCase):
    def test_values_huggingface_hub_accepts(self):
        for value, expected in [("1", True), ("true", True), ("YES", True), (" on ", True), ("True\n", True),
                                ("0", False), ("false", False), ("", False), ("no", False), ("2", False)]:
            with self.subTest(value=value):
                os.environ["HF_HUB_OFFLINE"] = value
                self.assertEqual(catalog.offline(), expected)
        del os.environ["HF_HUB_OFFLINE"]
        self.assertFalse(catalog.offline())

    def test_set_offline(self):
        self.assertFalse(catalog.offline())
        catalog.set_offline(True)
        self.assertEqual((os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]), ("1", "1"))
        self.assertTrue(catalog.offline())
        catalog.set_offline(False)
        self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        self.assertNotIn("TRANSFORMERS_OFFLINE", os.environ)
        self.assertFalse(catalog.offline())
        catalog.set_offline(False)  # Already online.
        self.assertFalse(catalog.offline())


class CatalogTests(unittest.TestCase):
    def test_entries(self):
        models = {m.key: m for m in CATALOG}
        self.assertEqual(set(models), {"omnivoice", "whisper", "kokoro", "zonos", "zonos_codec", "parler"})
        self.assertIsNone(models["omnivoice"].files)
        self.assertTrue(models["whisper"].optional)
        self.assertEqual({f for f in models["kokoro"].files if f.startswith("voices/")},
                         {f"voices/{v['id']}.pt" for v in KOKORO_VOICES})
        self.assertTrue(catalog.installed("json"))
        self.assertFalse(catalog.installed("no_such_package_for_book2speech"))


if __name__ == "__main__":
    unittest.main()
