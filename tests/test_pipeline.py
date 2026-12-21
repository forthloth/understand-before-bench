import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from ubb.h3 import aligned_reference
from ubb.media import write_video, read_video


class PipelineTest(unittest.TestCase):
    def test_h3_padding_is_last_released_frame(self):
        for n, expected in ((1, 107), (62, 107), (107, 107), (124, 124), (360, 362)):
            frames = np.arange(n, dtype=np.uint8)[:, None, None, None]
            padded = aligned_reference(frames)
            self.assertEqual(len(padded), expected)
            np.testing.assert_array_equal(padded[:n], frames)
            self.assertTrue(np.all(padded[n:] == frames[-1]))
        with self.assertRaises(ValueError):
            aligned_reference(np.zeros((361, 1, 1, 3), dtype=np.uint8))

    def test_generation_to_rescore(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            frames = np.zeros((6, 64, 96, 3), dtype=np.uint8)
            frames[:, 8:20, 8:20, 0] = 240
            frames[:, 35:48, 72:84, 2] = 240
            for key in ("tagged", "untagged"):
                folder = home / "Cases" / key
                folder.mkdir(parents=True)
                write_video(folder / "code_video.mp4", frames)
                cv2.imwrite(str(folder / "reference.png"), frames[0, :, :, ::-1])
                (folder / "prompt.txt").write_text("Render two squares")
            (home / "labels").mkdir()
            ids = (frames[..., 0] > 0) + 2 * (frames[..., 2] > 0)
            np.savez(home / "labels/tagged.npz", ids=ids.astype(np.uint8),
                     palette=np.uint8([[0, 0, 0], [255, 0, 0], [0, 0, 255]]), names=["a", "b"])
            cmd = [sys.executable, "-m", "ubb", "--data", tmp, "--output", tmp]
            subprocess.run(cmd + ["run", "--name", "test", "--case", "all", "--chunk", "4"],
                           check=True, capture_output=True)
            run = home / "test"
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["groups"], 2)
            self.assertEqual(summary["metrics"]["seg_a_miou"]["n"], 1)
            self.assertEqual(summary["metrics"]["ab_miou"]["mean"], 1.0)
            self.assertEqual(summary["metrics"]["rgb_fps"]["n"], 2)
            self.assertFalse((run / "untagged/123/x.mp4").exists())
            self.assertFalse((run / "tagged/123/x.mp4").exists())
            self.assertNotIn("RGB 跟踪", (run / "index.html").read_text())
            self.assertEqual(len(read_video(run / "tagged/123/seg_b.mp4")), 6)
            self.assertIn("tagged/123", (run / "index.html").read_text())
            subprocess.run(cmd + ["score", str(run)], check=True, capture_output=True)
            (home / "Cases/tagged/prompt.txt").write_text("changed")
            res = subprocess.run(cmd + ["score", str(run)], capture_output=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(b"Dataset changed", res.stderr)
