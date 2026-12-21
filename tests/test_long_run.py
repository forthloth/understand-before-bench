from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ubb import long_run
from ubb.media import read_video, write_video


def fake_generate(model, chunk):
    directory = model.folder / f"{chunk.start:05d}"
    directory.mkdir(parents=True)
    inputs = []
    for i, frame in enumerate(chunk.history, 1):
        image = directory / f"history_{i}.png"
        cv2.imwrite(str(image), frame[:, :, ::-1])
        inputs.append(image)
    inputs.append(directory / "condition.mp4")
    long_run.record(directory / "request.json", dict(
        conditions=[dict(uri=p.resolve().as_uri()) for p in inputs], prompt=chunk.text, seed=chunk.seed))
    result = directory / "result.mp4"
    write_video(result, 255 - chunk.reference)
    return read_video(result)


class LongRunTest(unittest.TestCase):
    def test_retrieve_ignores_recent_and_uses_latest_close_match(self):
        query = np.zeros((5, 27, 48, 3), dtype=np.uint8)
        query[2] = 120
        samples = {i: np.full_like(query[0], v)
                   for i, v in [(0, 120), (6, 121), (12, 123), (18, 120), (24, 120)]}
        result = long_run.retrieve(samples, 24, query, 12)
        self.assertEqual((result["index"], result["query"], result["candidates"]), (6, 26, 3))
        with self.assertRaises(ValueError):
            long_run.retrieve(samples, 24, query, 27)

    def test_verified_prefix_intervention_resume_and_tampering(self):
        with TemporaryDirectory() as tmp, \
                patch.object(long_run.H3, "call", return_value={"data": [{"id": "test-h3"}]}), \
                patch.object(long_run.H3, "generate", autospec=True, side_effect=fake_generate) as generate:
            root = Path(tmp)
            data = root / "Cases" / "trial"
            data.mkdir(parents=True)
            video = np.zeros((14, 48, 64, 3), dtype=np.uint8)
            video[1:8] = 80
            video[6] = 160
            write_video(data / "code_video.mp4", video)
            cv2.imwrite(str(data / "reference.png"), video[0])
            (data / "prompt.txt").write_text("Paint the square")
            args = Namespace(case="trial", data=root, lane="rgb", chunk=4, steps=6, seed=123,
                             endpoint="local", output=root / "recent", fork_at=None, fork_from=None,
                             min_age=0)
            long_run.run(args)
            self.assertEqual(generate.call_count, 4)
            base = args.output / "trial/rgb"
            args.fork_at, args.fork_from, args.output = 8, args.output, root / "fork"
            long_run.run(args)
            self.assertEqual(generate.call_count, 6)
            branch = args.output / "trial/rgb"
            trace = json.loads((branch / "trace.json").read_text())
            self.assertEqual(trace[:2], json.loads((base / "trace.json").read_text())[:2])
            self.assertEqual(trace[2]["history_indices"], [0, 7])
            self.assertEqual(trace[3]["history_indices"], [10, 11])
            input_frame = cv2.imread(str(branch / "chunks/00008/history_1.png"))[:, :, ::-1]
            generated = read_video(base / "chunks/00000/result.mp4")[0]
            np.testing.assert_array_equal(input_frame, generated)
            self.assertGreater(input_frame.mean(), 240)
            self.assertEqual(len(read_video(branch / "rgb.mp4")), 14)
            long_run.run(args)
            self.assertEqual(generate.call_count, 6)
            args.seed = 111
            with self.assertRaisesRegex(ValueError, "matching"):
                long_run.run(args)
            args.seed = 123
            receipt = base / "chunks/00000/committed.json"
            long_run.record(receipt, {**json.loads(receipt.read_text()), "output_sha256": "bad"})
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                long_run.run(args)
            self.assertEqual(generate.call_count, 6)
