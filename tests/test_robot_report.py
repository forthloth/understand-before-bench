from pathlib import Path
import tempfile
import unittest

from tools.long_robots import events
from tools.robot_report import clip, verify_score
from tools.score_long_robots import contrast, paired_summary


class RobotReportTests(unittest.TestCase):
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
