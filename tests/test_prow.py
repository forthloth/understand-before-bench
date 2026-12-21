import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools import prepare_prow as prow
from ubb.media import read_video, write_video


class ProwImportTest(unittest.TestCase):
    def test_reject_corrupted_cache_before_use(self):
        with TemporaryDirectory() as tmp, patch.object(prow, "urlopen") as network:
            for filename in ("video.mp4", "prompts.c2r.json", "sample.json", "manifest.json"):
                (Path(tmp) / filename).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                prow.fetch(Path(tmp))
            network.assert_not_called()

    def test_causal_sampling_and_private_metadata(self):
        # Distinct luminances expose a one-frame lookahead at 30 -> 24 fps.
        levels = np.arange(10, dtype=np.uint8) * 20 + 16
        source = np.broadcast_to(levels[:, None, None, None], (10, 64, 96, 3))
        first_frame = prow.first_frame
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "provenance/prow_park"
            meta.mkdir(parents=True)
            write_video(meta / "video.mp4", source, fps=30)
            (meta / "prompts.c2r.json").write_text('[{"text":"future event"}]')
            with patch.object(prow, "fetch"), patch.object(
                    prow, "first_frame", side_effect=lambda p: first_frame(p, 8, (96, 64))):
                case = prow.prepare(root)
            self.assertEqual(case, root / "Cases/prow_park")
            self.assertEqual({p.name for p in case.iterdir()}, {"reference.png", "prompt.txt", "code_video.mp4"})
            frames = read_video(case / "code_video.mp4", fps=24)
            np.testing.assert_allclose(frames.mean(axis=(1, 2, 3)), levels[np.arange(8) * 30 // 24], atol=5)
            np.testing.assert_array_equal(frames[0, :, :, ::-1], cv2.imread(str(case / "reference.png")))
            self.assertEqual((case / "prompt.txt").read_text().strip(), prow.PROMPT)
            self.assertNotRegex(prow.PROMPT.lower(), r"park|revisit|future|second|landmark|\d")
            self.assertEqual(json.loads((meta / "import.json").read_text())["revision"], prow.REVISION)
            with self.assertRaisesRegex(ValueError, "expected 720"):
                first_frame(case / "code_video.mp4", size=(96, 64))
