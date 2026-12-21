"""Exercise the request contract without importing GPU dependencies."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ubb.mundo import prepare


class MundoRequestTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.request = dict(task="rgb", start=62, text="Stay on course.", seed=185, steps=6, fps=24)
        (self.root / "request.json").write_text(json.dumps(self.request))
        self.frames = np.zeros((5, 480, 864, 3), np.uint8)
        self.frames[:, :, :, 0] = np.arange(5)[:, None, None]
        np.save(self.root / "history.npy", self.frames[:2])

    def test_padding_and_chronology(self):
        np.save(self.root / "reference.npy", self.frames[2:])
        req, padded, history, length = prepare(self.root)
        self.assertEqual((req, length), (self.request, 3))
        np.testing.assert_array_equal(history, self.frames[:2])
        np.testing.assert_array_equal(padded[:length], self.frames[2:])
        np.testing.assert_array_equal(padded[:, 0, 0, 0], [2, 3, 4, 4, 4])

    def test_aligned_input(self):
        np.save(self.root / "reference.npy", self.frames)
        np.testing.assert_array_equal(prepare(self.root)[1], self.frames)

    def test_invalid_shape_or_empty_history(self):
        np.save(self.root / "reference.npy", self.frames[:, :, :640])
        with self.assertRaises(ValueError):
            prepare(self.root)
        np.save(self.root / "reference.npy", self.frames)
        np.save(self.root / "history.npy", self.frames[:0])
        with self.assertRaises(ValueError):
            prepare(self.root)
