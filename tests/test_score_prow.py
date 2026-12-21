import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools import score_prow as prow


def write_clip(path, size, count, *, fps=24, jump=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Unable to open test video writer")
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    try:
        for index in range(count):
            if index == jump:
                frame.fill(255)
            writer.write(frame)
    finally:
        writer.release()


class ProwScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "rgb.mp4"
        self.reference = self.root / "Cases/prow_park/code_video.mp4"

    def test_full_length_cli_jump_at_first_boundary(self):
        write_clip(self.reference, (96, 54), 720)
        write_clip(self.video, (864, 480), 720, jump=120)
        output = self.root / "out/diagnostics.json"
        subprocess.run([sys.executable, str(Path(prow.__file__)), "--data", self.root,
                        "--video", self.video, "--output", output], check=True, capture_output=True)
        report = json.loads(output.read_text())
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["official_appearance_gt"])
        self.assertEqual(report["transitions"], 719)
        self.assertEqual([b["frame"] for b in report["boundaries"]], [120, 240, 360, 480, 600])
        self.assertGreater(report["boundaries"][0]["motion_mae"], .95)
        self.assertAlmostEqual(report["motion_mae"], 1 / 719, delta=.05 / 719)
        self.assertEqual(report["generated"]["near_static_fraction"], 718 / 719)
        self.assertEqual(report["reference"]["near_static_fraction"], 1)
        self.assertTrue(report["generated"]["boundary_above_within_mean"])
        self.assertIsNone(report["reference"]["boundary_to_within_ratio"])

    def test_spatially_disjoint_changes_have_nonzero_motion_mae(self):
        black = np.zeros((2, 2), np.uint8)
        left = np.array([[255, 0], [255, 0]], np.uint8)
        right = np.fliplr(left).copy()
        with patch.object(prow, "FRAMES", 3), patch.object(prow, "gray_frames", side_effect=[
                (frame for frame in (black, left, black)),
                (frame for frame in (black, right, black)),
        ]):
            rows = prow.changes(self.video, self.reference)
        np.testing.assert_allclose(rows, [[.5, .5, 1], [.5, .5, 1]])

    def test_boundary_metadata_and_ratio(self):
        (self.root / "config.json").write_text('{"chunk": 240}')
        self.assertEqual(prow.boundaries(self.root), ([240, 480], "config.json"))
        trace = self.root / "trace.json"
        trace.write_text('[{"start":0,"end":300},{"start":300,"end":720}]')
        self.assertEqual(prow.boundaries(self.root), ([300], "trace.json"))
        trace.write_text('[{"start":0,"end":300},{"start":301,"end":720}]')
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            prow.boundaries(self.root)
        result = prow.summarize(np.array([1, 4, 3]) / 255, np.array([False, True, False]))
        self.assertEqual(result["boundary_to_within_ratio"], 2)
        self.assertEqual(result["near_static_fraction"], 1 / 3)

    def test_bad_streams(self):
        for generated in (False, True):
            for count, fps, reason in [(4, 30, "24 fps"), (3, 24, "decoded 3"), (5, 24, "more than 4")]:
                with self.subTest(generated=generated, count=count, fps=fps), patch.object(prow, "FRAMES", 4):
                    write_clip(self.video, (864, 480), count if generated else 4, fps=fps if generated else 24)
                    write_clip(self.reference, (96, 54), 4 if generated else count, fps=24 if generated else fps)
                    with self.assertRaisesRegex(ValueError, reason):
                        prow.score(self.root, self.video)
        write_clip(self.video, (96, 54), 4)
        with self.assertRaisesRegex(ValueError, "864x480"):
            prow.score(self.root, self.video)
