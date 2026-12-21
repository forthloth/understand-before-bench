import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ubb.data import Case
from ubb.metrics import _confusion, _miou, _recovery, _summarize, _timing, decode, score, track
from ubb.runner import palette_for


class MetricsTests(unittest.TestCase):
    def test_identity_swap_and_temporal_pooling(self):
        gt = np.uint8([[1, 1, 2, 2, 0]])
        swapped = np.uint8([[2, 2, 1, 1, 0]])
        self.assertEqual(_miou(_confusion(gt, swapped, 3)), 0.0)
        small = np.uint8([[1, 2]])
        pooled = _confusion(gt, gt, 3) + _confusion(small, np.zeros_like(small), 3)
        self.assertAlmostEqual(_miou(pooled), 2 / 3)

    def test_color_rejection_radius(self):
        palette = np.uint8([[0, 0, 0], [255, 0, 0]])
        raw, filtered = decode(np.uint8([[[191, 0, 0], [190, 0, 0]]]), palette, 64)
        np.testing.assert_array_equal(raw, [[1, 1]])
        np.testing.assert_array_equal(filtered, [[1, 0]])

    def test_majority_error_proxy_distinguishes_loss_swap_and_ambiguity(self):
        gt = np.uint8([[1, 1, 2, 2]])
        pred = np.uint8([[0, 0, 1, 1]])
        tie = np.uint8([[1, 2, 2, 2]])
        counts = np.stack([_confusion(gt, p, 3) for p in (gt, pred, tie)])
        result = {}
        _, majority = _summarize(result, "x", counts, [1], 24)
        np.testing.assert_array_equal(majority, [0, 1, -1, 2])
        self.assertEqual(result["x_wrong_id_proxy"], 0.25)
        self.assertEqual(result["x_loss_proxy"], 0.25)
        self.assertEqual(result["x_cross_chunk"], 0.0)

    def test_recovery_requires_previous_sighting(self):
        visible = np.array([0, 1, 1, 0, 1, 1, 1], bool)[:, None]
        hit = np.array([0, 1, 1, 0, 0, 1, 1], bool)[:, None]
        self.assertIsNone(_recovery(visible[:3], hit[:3], 2))
        self.assertEqual(_recovery(visible, hit, 2), 0.5)

    def test_tracker_never_sees_future_rgb(self):
        frames = np.random.default_rng(3).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
        first = (frames[0, :, :, 0] > 127).astype(np.uint8)
        prefix = track(frames[:3], first)
        np.testing.assert_array_equal(prefix, track(frames, first)[:3])

    def test_timing_rejects_missing_frames(self):
        trace = [dict(start=0, end=2, seconds=0.1, ready_s=0.15, age_ms=[150, 100])]
        with self.assertRaises(ValueError):
            _timing(trace, 3)
        result = _timing(trace, 2)
        self.assertEqual(result["ttff_s"], 0.15)
        self.assertEqual(result["rgb_fps"], 20)
        self.assertEqual(result["age_p95_ms"], 147.5)

    def test_score_excludes_first_frame_and_decodes_permuted_ids(self):
        ids = np.zeros((3, 64, 64), np.uint8)
        ids[:, 10:22, 9:24] = 1
        ids[:, 24:36, 29:38] = 2
        palette = np.uint8([[0, 0, 0], [255, 0, 0], [0, 0, 255]])
        rgb = palette[ids]
        case = Case("test", rgb, rgb[0], "motion", ids, palette, ("one", "two"))
        trace = [dict(start=i, end=i + 1, seconds=0.2, ready_s=(i + 1) * 0.2, age_ms=[200])
                 for i in range(3)]
        config = dict(lanes=["rgb", "seg_a", "seg_b"], fps=24, threshold=64)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for lane in config["lanes"]:
                (folder / f"{lane}.json").write_text(json.dumps(trace))
                if lane != "rgb":
                    frames = palette_for(case, lane)[ids]
                    frames[0] = 0
                    np.save(folder / f"{lane}.npy", frames)
            with patch("ubb.metrics.read_video", return_value=rgb), patch("ubb.metrics.write_video"):
                result = score(case, config, folder)
        json.dumps(result, allow_nan=False)
        for name in ("seg_a_miou", "seg_b_miou", "ab_miou", "both_correct", "seg_a_boundary_f"):
            self.assertEqual(result[name], 1.0, name)
        self.assertEqual(result["chunk_count"], len(rgb))
        self.assertIsNone(result["x_recovery"])
