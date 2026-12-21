import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ubb.compare import compare, EFFICIENCY, LANES, MODELS, QUALITY, SEGMENT
from ubb.media import dump


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.out = home / "comparison"
        self.runs = [home / name for name in MODELS]
        self.cfg = dict(case="unit", seed=1, threshold=64, frames=2, size=[4, 4], fps=24,
                        chunk=2, history=1, lanes=LANES, updates={}, history_sha256="a" * 64,
                        inputs={k: "b" * 64 for k in ("prompt.txt", "reference.png", "code_video.mp4", "unit.npz")})
        scores = {k: 0.0 for k in (*QUALITY, *EFFICIENCY)}
        scores.update(chunk_count=1, id_names=["a", "b"], x_miou=0, both_correct=0)
        for lane in LANES[1:]:
            scores.update({f"{lane}_{k}": None for k in SEGMENT})
            scores[f"{lane}_per_id"] = [0.1, None]
        for run in self.runs:
            p = run / "unit/1"
            p.mkdir(parents=True)
            dump(p / "config.json", dict(self.cfg, model=run.name))
            dump(p / "scores.json", scores)
            for lane in LANES:
                dump(p / f"{lane}.json", [dict(start=0, end=2, seed=1, history=1, text="</script><p>")])
            for name in (*LANES, "reference", "gt", "x"):
                (p / f"{name}.mp4").touch()
        # Only the packaging and protocol are under test here, no decoders or model inference.
        media = patch("ubb.compare._video")
        self.addCleanup(media.stop)
        media.start()

    def test_portable_whitelisted_bundle(self):
        compare(self.runs[::-1], self.out)
        for run in self.runs:
            shutil.rmtree(run)
        html = (self.out / "index.html").read_text()
        self.assertNotIn("</script><p>", html)
        self.assertNotIn("x_miou", html)
        self.assertNotIn("both_correct", html)
        self.assertNotIn(str(self.out.parent), html)
        self.assertIn('href="metrics.csv"', html)
        self.assertEqual(len(list(self.out.rglob("*.mp4"))), 11)
        for key in MODELS:
            path = self.out / key
            self.assertTrue((path / "config.json").exists())
            self.assertNotIn("x_miou", json.loads((path / "scores.json").read_text()))
            self.assertFalse((path / "x.mp4").exists())
            for lane in LANES:
                self.assertTrue((path / f"{lane}.json").exists())
        with (self.out / "metrics.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["metric", "MiniMax-H3", "EdenLive 5B", "Mundo-H3"])
        self.assertIn(["seg_b_id_2", "", "", ""], rows)

    def test_mismatch_rejected_before_export(self):
        path = self.runs[1] / "unit/1/config.json"
        for field, value in dict(case="other", seed=2, threshold=63, frames=3, size=[8, 8],
                                 fps=25, chunk=4, history=2, lanes=["rgb"], updates={"1": "go"},
                                 history_sha256="e"*64, inputs={k: "c"*64 for k in self.cfg["inputs"]}).items():
            with self.subTest(field=field):
                dump(path, dict(self.cfg, model="eden", **{field: value}))
                with self.assertRaises(ValueError):
                    compare(self.runs, self.out)
                self.assertFalse(self.out.exists())

    def test_duplicate_or_missing_model_and_unmatched_text(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(self.runs[:2] + self.runs[:1], self.out)
        with self.assertRaises(ValueError):
            compare(self.runs[:2], self.out)
        path = self.runs[2] / "unit/1/seg_a.json"
        trace = json.loads(path.read_text())
        trace[0]["text"] = "different"
        dump(path, trace)
        with self.assertRaisesRegex(ValueError, "conditioning"):
            compare(self.runs, self.out)
