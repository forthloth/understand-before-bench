import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ubb.audit import audit_worker
from ubb.cli import main
from ubb.media import write_video


class WorkerTest(unittest.TestCase):
    def test_isolated_worker_and_history_audit(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            case = home / "Cases" / "sample"
            case.mkdir(parents=True)
            frames = np.zeros((4, 64, 64, 3), dtype=np.uint8)
            frames[:, 4:15, 6:12] = [124, 211, 82]
            write_video(case / "code_video.mp4", frames)
            cv2.imwrite(str(case / "reference.png"), frames[0])
            (case / "prompt.txt").write_text("First")
            (home / "schedule.json").write_text('{"2":"Second"}')
            captures = []

            # Replace only the GPU call. Retain the real file protocol, video I/O and scoring.
            def run(cmd, **kwargs):
                if cmd[0] != "test-eden-python":
                    return real_run(cmd, **kwargs)
                root = Path(cmd[-1])
                req = json.loads((root / "request.json").read_text())
                captures.append((req["text"], req["seed"], req["steps"], kwargs["env"]["PYTHONPATH"]))
                self.assertEqual(Path(cmd[2]).name, "eden.py")
                ref = np.load(root / "reference.npy")
                self.assertEqual(ref.shape, (2, 480, 864, 3))
                np.save(root / "output.npy", np.full_like(ref, req["seed"]))

            from subprocess import run as real_run
            args = ["ubb", "--data", tmp, "--output", tmp, "run", "--case", "sample",
                    "--model", "eden", "--name", "demo", "--updates", str(home / "schedule.json")]
            env = {"UBB_EDEN_PYTHON": "test-eden-python", "UBB_EDEN_PYTHONPATH": "upstream"}
            with patch.dict(os.environ, env), patch("sys.argv", args), patch("ubb.worker.subprocess.run", run):
                main()
            self.assertEqual(captures, [("First", 123, 4, "upstream"), ("Second", 125, 4, "upstream")])
            folder = home / "demo/sample/123"
            checks = audit_worker(home, folder)
            self.assertEqual([r["history"] for r in checks], [1, 2])
            self.assertEqual([r["used_history"] for r in checks], [1, 1])
            block = folder / "rgb/00002"
            for key in ("history", "reference"):
                with self.subTest(key=key):
                    path = block / f"{key}.npy"
                    original = np.load(path)
                    np.save(path, 255 - original)
                    with self.assertRaisesRegex(ValueError, key):
                        audit_worker(home, folder)
                    np.save(path, original)
            path = block / "request.json"
            req = json.loads(path.read_text())
            path.write_text(json.dumps(dict(req, text="First")))
            with self.assertRaisesRegex(ValueError, "request mismatch"):
                audit_worker(home, folder)
