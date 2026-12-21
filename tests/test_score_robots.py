import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.long_robots import events, PALETTE
from tools.score_long_robots import frames, score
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
    def test_paired_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "labels").mkdir()
            for route in ("straight", "cross"):
                event = events(1, route)
                event.update(frames=40, width=64, height=32, hide_frame=2,
                             exit_frame=26, fully_visible_frame=27)
                key = event["case"]
                case = data / "Cases" / key
                case.mkdir(parents=True)
                dump(case / "events.json", event)
                ids = np.zeros((40, 32, 64), np.uint8)
                ids[:2, :, :32] = 1
                ids[:2, :, 32:] = 2
                ids[26:, :, :32], ids[26:, :, 32:] = event["exit_ids"]
                np.savez_compressed(data / "labels" / f"{key}.npz", ids=ids, palette=PALETTE)
                clip = PALETTE[ids]
                root = data / "run" / key
                write_lane(root / "rgb", clip, 28)
                clip[0] = clip[26] = clip[39] = 0
                clip[2] = PALETTE[1]
                if route == "straight":
                    clip[27] = 0
                else:
                    clip[28] = PALETTE[3 - ids[28]]
                    clip[29] = (0, 255, 0)
                write_lane(root / "seg_a", clip, 30)
            result = score(data, data / "run", 1)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["paired_both_correct_rate"], 9 / 12)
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
