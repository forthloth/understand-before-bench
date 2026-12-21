import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.score_revisit import HEIGHT, WIDTH, color_diagnostic, directional, geometry, score
from ubb.media import write_video


class RevisitTests(unittest.TestCase):
    def test_directional_search_keeps_all_pairs_near_border(self):
        grid = np.eye(3, dtype=np.float32)
        source = grid[[0, 0, 2, 1]][None]
        target = grid[[1, 0, 2]][None]
        a = np.array([[0, 0], [3, 0]])
        b = np.zeros_like(a)
        self.assertEqual(directional(source, target, a, b), 1.0)
        self.assertEqual(directional(target, source, b, a), 0.5)

    def test_color_matches_bottom_partial_row_and_reports_flat_output(self):
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        image[:14, :14] = 255
        other = np.zeros_like(image)
        other[-12:, -14:] = 255
        pairs = np.array([[0, 0, 95, 54], [1, 0, 0, 0]])
        result = color_diagnostic(image, other, pairs)
        self.assertEqual(result["aligned_mae"], 0.0)
        self.assertGreater(result["shuffle_gain"], 0.0)
        self.assertFalse(result["near_flat_support"])
        image.fill(20)
        result = color_diagnostic(image, image, pairs)
        self.assertEqual(result["shuffle_gain"], 0.0)
        self.assertTrue(result["near_flat_support"])

    def test_rejects_incomplete_projection(self):
        meta = dict(target_samples=3, support_count=2, patch_pair_count=1, search={"min_support": 1})
        xy = np.array([[1.0, 1.0], [14.0, 0.0]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "correspondences.npz"
            np.savez(path, history_xy=xy, revisit_xy=xy, sample_indices=[0, 2],
                     target_samples=3, patch_pairs=[[0, 0, 0, 0]])
            with self.assertRaisesRegex(ValueError, "projection"):
                geometry(path, meta)

    def test_clip_uses_local_indices_and_rejects_wrong_frame_count(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "cv_024"
            public = root / "cross_view/cases" / key
            private = root / "cross_view/eval" / key
            public.mkdir(parents=True)
            private.mkdir(parents=True)
            case = dict(case_id=key, frames=242, tier=0, fps=24, clean_span=[0, 360],
                        crop_start=23, crop_stop=265)
            ep = dict(history_frame=24, revisit_frame=240, history_local_frame=1,
                      revisit_local_frame=217, target_samples=1, support_count=1,
                      patch_pair_count=1, search=dict(delta_s=1, endpoint_stride_frames=24, min_support=1))
            (public / "case.json").write_text(json.dumps(case))
            (private / "endpoints.json").write_text(json.dumps(ep))
            np.savez(private / "correspondences.npz", target_samples=1, sample_indices=[0],
                     history_xy=[[1., 1.]], revisit_xy=[[1., 1.]], patch_pairs=[[0, 0, 0, 0]])
            path = root / "generated.mp4"
            frames = np.zeros((242, 32, 32, 3), dtype=np.uint8)
            frames[217] = 255
            write_video(path, frames)
            result = score(root, key, path)
            self.assertGreater(result["color_diagnostic"]["aligned_mae"], 0.95)
            self.assertEqual(result["surface_absence_s"], 7)
            self.assertFalse(result["official_submission"])
            self.assertNotIn("dino", result)
            write_video(path, frames[:-1])
            with self.assertRaisesRegex(ValueError, "Expected 242"):
                score(root, key, path)
