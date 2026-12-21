import unittest

import numpy as np

from ubb.eden import timeline


class EdenTimelineTests(unittest.TestCase):
    def test_first_block_pins_the_initial_frame(self):
        native, proxy, keep = timeline(62, 0)
        self.assertEqual(native, 65)
        np.testing.assert_array_equal(proxy, [*range(0, 62, 4), 61])
        np.testing.assert_array_equal(np.arange(native)[keep], np.arange(62))

    def test_continuation_drops_anchor_and_uses_current_reference_only(self):
        native, proxy, keep = timeline(62, 62)
        self.assertEqual(native, 65)
        np.testing.assert_array_equal(proxy, [0, *range(3, 62, 4), 61])
        np.testing.assert_array_equal(np.arange(native)[keep], np.arange(1, 63))

    def test_short_tail_and_arbitrary_release_sizes(self):
        for count in range(1, 126):
            for start in (0, 62):
                native, proxy, keep = timeline(count, start)
                self.assertEqual(native % 4, 1)
                self.assertEqual(len(proxy), 1 + (native - 1) // 4)
                self.assertEqual((proxy.min(), proxy.max()), (0, count - 1))
                self.assertEqual(len(range(native)[keep]), count)
                self.assertEqual(keep.start, int(start > 0))
        with self.assertRaises(ValueError):
            timeline(0, 0)
