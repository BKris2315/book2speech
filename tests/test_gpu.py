import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.audio import PAUSE
from src.gpu import FittedEngine, free_gpu_memory, out_of_memory

RATE = 100


class Fake:
    """Runs out of memory on text longer than `fits`. Each success returns a constant 1, 2, 3, …"""

    def __init__(self, fits, error="CUDA error: out of memory"):
        self.fits, self.error = fits, error
        self.done, self.failed = [], []

    def synthesize(self, text):
        if len(text) > self.fits:
            self.failed.append(len(text))
            raise RuntimeError(self.error)
        self.done.append(text)
        return np.full(3, float(len(self.done))), RATE


class OutOfMemoryTests(unittest.TestCase):
    def test_message_match(self):
        for message, expected in [("CUDA out of memory. Tried to allocate 2 GiB", True),
                                  ("CUDA error: OUT OF MEMORY", True),
                                  ("CUDA error: device-side assert triggered", False),
                                  ("", False)]:
            with self.subTest(message):
                self.assertEqual(out_of_memory(RuntimeError(message)), expected)


class FittedEngineTests(unittest.TestCase):
    TEXT = "A szél fúj odakint. " * 6

    def test_splits_until_it_fits_and_joins_with_pauses(self):
        fake = Fake(45)
        engine = FittedEngine(fake)
        with patch("src.gpu.free_gpu_memory") as free:
            audio, rate = engine.synthesize(self.TEXT)
        self.assertTrue(fake.failed)
        free.assert_called()
        self.assertTrue(all(len(piece) <= 45 for piece in fake.done))
        self.assertEqual(" ".join(fake.done).split(), self.TEXT.split())
        gap = np.zeros(int(RATE * PAUSE), dtype=np.float32)
        expected = [gap] * (2 * len(fake.done) - 1)
        expected[::2] = [np.full(3, float(n), dtype=np.float32) for n in range(1, len(fake.done) + 1)]
        self.assertEqual(rate, RATE)
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_array_equal(audio, np.concatenate(expected))

    def test_limit_is_kept_for_later_calls(self):
        fake = Fake(45)
        engine = FittedEngine(fake)
        engine.synthesize(self.TEXT)
        limit = engine.limit
        self.assertIsNotNone(limit)
        fake.failed.clear()
        engine.synthesize("Hó esik. " * 12)
        self.assertEqual(fake.failed, [])
        self.assertEqual(engine.limit, limit)
        self.assertTrue(all(len(piece) <= limit for piece in fake.done))

    def test_a_size_that_failed_does_not_fail_again(self):
        # The docstring: "The smaller size is kept for all later text, so each size fails at most once."
        text = ("Hó esik. A hegyek között lassan megindult a szél. A hegyek között lassan megindult a szél. "
                "A szél fúj odakint. Hó esik.")
        fake = Fake(45)
        engine = FittedEngine(fake)
        engine.synthesize(text)
        first = set(fake.failed)
        fake.failed.clear()
        engine.synthesize(text)
        self.assertEqual(first & set(fake.failed), set(), f"limit {engine.limit} after failures at {sorted(first)}")

    def test_other_errors_propagate(self):
        fake = Fake(10, error="CUDA error: device-side assert triggered")
        engine = FittedEngine(fake)
        with self.assertRaisesRegex(RuntimeError, "device-side assert"):
            engine.synthesize(self.TEXT)
        self.assertEqual(fake.failed, [len(self.TEXT)])
        self.assertIsNone(engine.limit)

    def test_smallest_piece_reraises(self):
        for text in ["Hó esik.", self.TEXT]:
            with self.subTest(len(text)):
                fake = Fake(0)
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    FittedEngine(fake).synthesize(text)
                self.assertLessEqual(min(fake.failed), 40)

    def test_single_part_is_returned_unchanged(self):
        result = (np.arange(5), 22050)
        inner = Mock()
        inner.synthesize.return_value = result
        engine = FittedEngine(inner)
        self.assertIs(engine.synthesize(self.TEXT), result)
        engine.limit = 500
        self.assertIs(engine.synthesize(self.TEXT), result)
        inner.synthesize.assert_called_with(self.TEXT)


class DelegationTests(unittest.TestCase):
    def test_engine_attributes_pass_through(self):
        inner = Fake(100)
        inner.voice_sample = ("audio", 24000, "Szia.")
        engine = FittedEngine(inner)
        self.assertEqual(engine.voice_sample, ("audio", 24000, "Szia."))
        self.assertIsNone(engine.limit)
        with self.assertRaises(AttributeError):
            engine.missing

    def test_no_recursion_before_init(self):
        # copy and pickle build the object without __init__, then look up attributes.
        bare = FittedEngine.__new__(FittedEngine)
        with self.assertRaises(AttributeError):
            bare.engine
        with self.assertRaises(AttributeError):
            bare.voice_sample


class FreeMemoryTests(unittest.TestCase):
    def test_does_not_import_torch(self):
        with patch.dict(sys.modules), patch("src.gpu.gc.collect") as collect:
            sys.modules.pop("torch", None)
            free_gpu_memory()
            self.assertNotIn("torch", sys.modules)
        collect.assert_called_once()

    def test_empties_cache_only_once_cuda_started(self):
        for available, initialized, emptied in [(True, True, True), (True, False, False), (False, False, False)]:
            with self.subTest(available=available, initialized=initialized):
                torch = Mock()
                torch.cuda.is_available.return_value = available
                torch.cuda.is_initialized.return_value = initialized
                with patch.dict(sys.modules, torch=torch):
                    free_gpu_memory()
                self.assertEqual(torch.cuda.empty_cache.called, emptied)


if __name__ == "__main__":
    unittest.main()
