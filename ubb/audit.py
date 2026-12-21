"""Check H3 inputs against the reference release schedule and the actual prior output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .data import load
from .h3 import aligned_reference
from .media import read_video, write_video
from .runner import input_hashes, palette_for


def audit_h3(data, folder):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["model"] != "h3" or cfg["inputs"] != input_hashes(data, cfg["case"]):
        raise ValueError(f"{folder}: expected H3 and the original dataset")
    case = load(data, cfg["case"], tuple(cfg["size"]), cfg["frames"])
    checks = []
    for lane in cfg["lanes"]:
        trace = json.loads((folder / f"{lane}.json").read_text())
        history = None
        cursor = 0
        for row in trace:
            start, end = row["start"], row["end"]
            root = folder / lane / f"{start:05d}"
            request = json.loads((root / "request.json").read_text())
            if not (start == cursor < end <= min(start + cfg["chunk"], cfg["frames"])):
                raise ValueError(f"{root}: invalid release interval")
            if request["seed"] != cfg["seed"] + start or not request["prompt"].endswith(row["text"]):
                raise ValueError(f"{root}: seed or text mismatch")
            pictures = np.stack([cv2.imread(str(root / f"history_{i+1}.png"))[:, :, ::-1]
                                 for i in range(row["history"])])
            if start == 0:
                if lane == "rgb":
                    # The initial context may be an external history video.
                    import hashlib
                    if hashlib.sha256(pictures.tobytes()).hexdigest() != cfg["history_sha256"]:
                        raise ValueError(f"{root}: initial history mismatch")
                elif not np.array_equal(pictures, palette_for(case, lane)[case.ids[:1]]):
                    raise ValueError(f"{root}: seed mask mismatch")
            elif not np.array_equal(pictures, history):
                raise ValueError(f"{root}: committed history mismatch")

            allowed = aligned_reference(case.reference[start:end])
            # Compare decoded pixels after identical encoding, including repeated tail frames.
            with TemporaryDirectory() as tmp:
                replay = Path(tmp) / "condition.mp4"
                write_video(replay, allowed, silence=True)
                if not np.array_equal(read_video(replay), read_video(root / "condition.mp4")):
                    raise ValueError(f"{root}: unexpected reference pixels")
            output = read_video(root / "result.mp4")
            if output.shape != allowed.shape:
                raise ValueError(f"{root}: incomplete H3 output")
            history = np.concatenate((pictures, output[:end-start]))[-cfg["history"]:].copy()
            checks.append(dict(lane=lane, start=start, end=end, history=len(pictures),
                               tail_padding=len(output) - (end-start)))
            cursor = end
        if cursor != len(case.reference):
            raise ValueError(f"Incomplete {lane} trace")
    return checks
