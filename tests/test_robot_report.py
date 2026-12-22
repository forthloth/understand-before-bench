from pathlib import Path
import tempfile
import unittest
import numpy as np

from tools.long_robots import events, PALETTE
from tools.robot_report import clip, verify_score
from tools.robot_timeline import tally
from tools.score_long_robots import contrast, paired_summary


class RobotReportTests(unittest.TestCase):
    def test_timeline_skips_anchor_and_shutter_and_detects_drift(self):
        event = events(1, "straight")
        event.update(fps=4, frames=24, hide_frame=12, fully_visible_frame=18)
        ids = np.ones((24, 8, 8), np.uint8)
        ids[:, :, 4:] = 2
        rgb = PALETTE[ids]
        seg = rgb.copy()
        seg[4:8, :, :4] = [220, 0, 0]
        seg[18:] = 0
        rows = tally(event, ids, rgb[0], seg, rgb)
        self.assertEqual([r["visible"] for r in rows], [3, 4, 0, 0, 2, 4])
        self.assertEqual([r["fixed"] for r in rows], [3, 0, 0, 0, 0, 0])
        self.assertEqual([r["family"] for r in rows], [3, 4, 0, 0, 0, 0])
        self.assertEqual([r["rgb"] for r in rows], [3, 4, 0, 0, 2, 4])

    def test_check_joint_counts_from_both_routes(self):
        good = [True] * 12
        bad = [False] * 12
        same = paired_summary(good, good)
        missing = paired_summary(good, bad)
        data = dict(protocol="paired-robots-v1", gap_s=1, recovery_start=1929,
                    recovery_frames=12, pre_start=1860, routes={}, comparison=contrast(same, missing))
        for route in ("straight", "cross"):
            colors = good if route == "straight" else bad
            data["routes"][route] = dict(case=events(1, route)["case"],
                windows=dict(pre=dict(seg=good, rgb=good), post=dict(seg=good, rgb=colors)),
                comparison=contrast(same, paired_summary(good, colors)))
        self.assertEqual(verify_score(data, 1)["post"]["seg_only"], 12)
        data["comparison"] = contrast(same, same)
        with self.assertRaisesRegex(ValueError, "Inconsistent paired"):
            verify_score(data, 1)
        with self.assertRaisesRegex(ValueError, "Wrong trial"):
            verify_score(data, 2)

    def test_invalid_ref_never_becomes_a_published_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Wrong dimensions"):
                clip(root, root, root, events(64, "cross"))
