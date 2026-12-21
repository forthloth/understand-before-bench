import unittest

import numpy as np

from ubb.flow import Flow
from ubb.stream import rollout


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.ref = np.random.default_rng(5).integers(0, 256, (8, 64, 80, 3), dtype=np.uint8)
        self.initial = np.zeros_like(self.ref[:3])
        self.initial[:, 20:40, 22:42, 0] = 255

    def test_release_history_and_partial_chunks(self):
        received = []

        class Spy:
            def generate(self, chunk):
                received.append((chunk.reference.copy(), chunk.history.copy(), chunk.reference.base))
                chunk.reference.fill(0)
                chunk.history.fill(255)
                return np.full_like(chunk.reference, chunk.start)

        before = self.ref.copy()
        output, trace = rollout(Spy(), self.ref, self.initial, "first", "rgb", 7, 4, 2,
                                {3: "second"})
        self.assertEqual([(x["start"], x["end"], x["text"], x["seed"]) for x in trace],
                         [(0, 3, "first", 7), (3, 7, "second", 10), (7, 8, "second", 14)])
        self.assertEqual([len(x["age_ms"]) for x in trace], [3, 4, 1])
        np.testing.assert_array_equal(before, self.ref)
        for (ref, history, base), row in zip(received, trace):
            self.assertIsNone(base)
            np.testing.assert_array_equal(ref, before[row["start"]:row["end"]])
            expected = np.concatenate([self.initial, output[:row["start"]]])[-2:]
            np.testing.assert_array_equal(history, expected)
        np.testing.assert_array_equal(output[:, 0, 0, 0], [0, 0, 0, 3, 3, 3, 3, 7])

    def test_invalid_predictions_and_updates(self):
        class Invalid:
            def generate(self, chunk):
                return bad

        for bad in [None, self.ref[:1], self.ref.astype(float), self.ref[:, :, :, :1]]:
            with self.assertRaises(ValueError):
                rollout(Invalid(), self.ref, self.initial, "rgb", "rgb", 0, 8, 2)
        for updates in [{-1: "text"}, {8: "text"}, {2: ""}]:
            with self.assertRaises(ValueError):
                rollout(Flow(), self.ref, self.initial, "rgb", "rgb", 0, 8, 2, updates)

    def test_rgb_causality_and_control(self):
        def render(ref, initial, chunk):
            return rollout(Flow(), ref, initial, "color", "rgb", 0, chunk, 2,
                           {3: "grayscale", 6: "color"})[0]

        output = render(self.ref, self.initial, 5)
        np.testing.assert_array_equal(output, render(self.ref, self.initial, 1))
        np.testing.assert_array_equal(output[3:6, :, :, 0], output[3:6, :, :, 1])
        self.assertFalse(np.array_equal(output[6, :, :, 0], output[6, :, :, 1]))
        self.assertFalse(np.array_equal(output[0], render(self.ref, 255 - self.initial, 5)[0]))
        edited = self.ref.copy()
        edited[2:] = 0
        other = render(edited, self.initial, 5)
        np.testing.assert_array_equal(output[:2], other[:2])
        self.assertFalse(np.array_equal(output[2], other[2]))

    def test_mask_preserves_palette_and_follows_motion(self):
        reference = np.stack([np.roll(self.ref[0], i * 3, axis=1) for i in range(4)])
        output, _ = rollout(Flow(), reference, self.initial, "mask", "seg", 0, 2, 1)
        np.testing.assert_array_equal(output[0], self.initial[-1])
        np.testing.assert_array_equal(np.unique(output.reshape(-1, 3), axis=0),
                                      [[0, 0, 0], [255, 0, 0]])
        x = np.where(output[-1, :, :, 0] == 255)[1]
        self.assertAlmostEqual(float(x.mean()), 31.5 + 9, delta=1)
