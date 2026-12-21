import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from tools.long_robots import events, GAPS, PALETTE, Scene
from tools.score_long_robots import (appearance_test, color_family, contrast, frames, identity_hit,
                                     onset, paired_summary, score)
from ubb.metrics import _confusion
from ubb.media import dump, read_video, write_video


def write_lane(root, clip, split):
    rows = []
    for start, end in ((0, split), (split, len(clip))):
        folder = root / "chunks" / f"{start:05d}"
        folder.mkdir(parents=True)
        path = folder / "result.mp4"
        write_video(path, np.concatenate([clip[start:end], np.full_like(clip[:2], 255)]))
        logical = read_video(path)[:end - start]
        row = dict(start=start, end=end, output_sha256=hashlib.sha256(logical).hexdigest())
        dump(folder / "committed.json", row)
        rows.append(row)
    dump(root / "trace.json", rows)


class RobotScoring(unittest.TestCase):
    def test_family_handles_paint_drift_and_rejects_swaps(self):
        image = np.uint8([[[224, 0, 0], [0, 71, 223], [220, 221, 219], [0, 255, 0]]])
        truth = np.uint8([[1, 2, 0, 0]])
        decoded = color_family(image)
        np.testing.assert_array_equal(decoded, truth)
        self.assertTrue(identity_hit(_confusion(truth, decoded, 3)))
        decoded[0, :2] = (2, 1)
        self.assertFalse(identity_hit(_confusion(truth, decoded, 3)))

    def test_paired_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "labels").mkdir()
            for route in ("straight", "cross"):
                event = events(1, route)
                event.update(frames=80, width=64, height=32, hide_frame=42,
                             exit_frame=66, fully_visible_frame=67)
                key = event["case"]
                case = data / "Cases" / key
                case.mkdir(parents=True)
                dump(case / "events.json", event)
                ids = np.zeros((80, 32, 64), np.uint8)
                ids[0, :, :32] = 1
                ids[0, :, 32:] = 2
                ids[1:42, :, :32], ids[1:42, :, 32:] = event["exit_ids"]
                ids[66:, :, :32], ids[66:, :, 32:] = event["exit_ids"]
                np.savez_compressed(data / "labels" / f"{key}.npz", ids=ids, palette=PALETTE)
                clip = PALETTE[ids]
                cv2.imwrite(str(case / "reference.png"), clip[0, :, :, ::-1])
                root = data / "run" / key
                rgb = clip.copy()
                if route == "straight":
                    rgb[71:77] = PALETTE[3 - ids[71:77]]
                write_lane(root / "rgb", rgb, 68)
                clip[0] = clip[66] = clip[79] = 0
                clip[42] = PALETTE[1]
                if route == "straight":
                    clip[67] = 0
                else:
                    clip[68] = PALETTE[3 - ids[68]]
                    clip[69] = (0, 255, 0)
                write_lane(root / "seg_a", clip, 70)
            result = score(data, data / "run", 1)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["paired_both_correct_rate"], 9 / 12)
            comparison = result["comparison"]
            self.assertEqual(comparison["pre"]["both"], 12)
            self.assertEqual(comparison["post"]["rgb"], .5)
            self.assertEqual(comparison["post"]["seg_only"], 6)
            self.assertEqual(comparison["post"]["rgb_only"], 3)
            self.assertTrue(comparison["candidate"])
            straight = result["routes"]["straight"]["seg_a"]
            self.assertEqual(straight["both_correct_rate"], 11 / 12)
            self.assertEqual(straight["recovery_majority_rate"]["missing"], 1 / 12)
            self.assertEqual(straight["hidden_any_foreground_rate"], 1 / 24)
            self.assertAlmostEqual(straight["recovery_miou"], 11 / 12)
            cross = result["routes"]["cross"]
            self.assertEqual(cross["seg_a"]["both_correct_rate"], 10 / 12)
            self.assertEqual(cross["seg_a"]["recovery_majority_rate"]["wrong_id"], 1 / 12)
            self.assertEqual(cross["seg_a"]["recovery_majority_rate"]["off_palette"], 1 / 12)
            self.assertEqual(cross["rgb"]["1"]["expected"], 1)
            self.assertEqual(cross["rgb"]["2"]["expected"], 1)

    def test_template_translation_and_wrong_paint(self):
        scene = Scene()
        for gap in GAPS:
            event = events(gap, "cross")
            frame, ids = scene.draw(event, 0, personalized=True)
            templates = {k: frame[ids == k] for k in (1, 2)}
            for i in (event["hide_frame"] - 36, event["hide_frame"] - 25, 1929, 1940):
                frame, ids = scene.draw(event, i, personalized=True)
                for k in (1, 2):
                    pixels = frame[ids == k]
                    test = appearance_test(k, pixels, templates)
                    self.assertTrue(test["hit"])
                    self.assertEqual(test["symbol_agreement"], 1)
                    self.assertFalse(appearance_test(3 - k, pixels, templates)["hit"])

    def test_onset_requires_controls_and_consecutive_bins(self):
        good = [True] * 12
        baseline = paired_summary(good, good)
        separated = paired_summary(good, [False] * 4 + good[:8])
        failed = contrast(separated, paired_summary(good, [False] * 12))
        self.assertFalse(failed["eligible"])
        normal = contrast(baseline, baseline)
        hit = contrast(baseline, separated)
        self.assertIsNone(onset({1: normal, 4: hit, 8: hit}))
        self.assertIsNone(onset({1: failed, 2: hit, 4: hit}))
        self.assertIsNone(onset({1: hit, 2: normal, 4: hit}))
        self.assertEqual(onset({1: normal, 2: hit, 4: hit}), 2)

    def test_reject_changed_and_incomplete_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            event = dict(frames=4, width=32, height=32, fps=24)
            write_lane(root, np.zeros((4, 32, 32, 3), np.uint8), 2)
            trace = root / "trace.json"
            rows = json.loads(trace.read_text())
            dump(trace, rows[:1])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                list(frames(root, event))
            rows[1]["output_sha256"] = "corrupt"
            dump(trace, rows)
            with self.assertRaisesRegex(ValueError, "receipt"):
                list(frames(root, event))
            dump(root / "chunks/00002/committed.json", rows[1])
            with self.assertRaisesRegex(ValueError, "hash"):
                list(frames(root, event))


if __name__ == "__main__":
    unittest.main()
