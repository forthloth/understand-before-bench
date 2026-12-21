"""Check model inputs against the release schedule and the actual prior output."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .data import load
from .h3 import aligned_reference
from .media import read_video, write_video
from .runner import MASK_PROMPT, input_hashes, palette_for


def audit_worker(data, folder):
    """Validate the lossless request/response files retained by the isolated workers."""
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["model"] not in ("eden", "mundo") or cfg["inputs"] != input_hashes(data, cfg["case"]):
        raise ValueError(f"{folder}: expected an isolated run and original dataset")
    case = load(data, cfg["case"], tuple(cfg["size"]), cfg["frames"])
    checks = []
    for lane in cfg["lanes"]:
        cursor, previous = 0, None
        rgb = lane == "rgb"
        text = case.prompt if rgb else MASK_PROMPT
        changes = {int(k): v for k, v in cfg["updates"].items()} if rgb else {}
        labels = None if rgb else np.load(folder / f"{lane}.npy", mmap_mode="r")
        for row in json.loads((folder / f"{lane}.json").read_text()):
            start, end = row["start"], row["end"]
            root = folder / lane / f"{start:05d}"
            if start != cursor or end != min(start + cfg["chunk"], cfg["frames"],
                                              *(t for t in changes if t > start)):
                raise ValueError(f"{root}: release interval mismatch")
            text = changes.get(start, text)
            request = json.loads((root / "request.json").read_text())
            expected = dict(start=start, seed=cfg["seed"] + start, text=text, fps=cfg["fps"],
                            steps=cfg["steps"], model=cfg["model"], task="rgb" if rgb else "seg")
            if (any(request.get(k) != v for k, v in expected.items())
                    or row["text"] != text or row["seed"] != expected["seed"]):
                raise ValueError(f"{root}: request mismatch")
            reference, history, output = (np.load(root / f"{k}.npy", mmap_mode="r")
                                          for k in ("reference", "history", "output"))
            if (reference.dtype != np.uint8 or output.dtype != np.uint8
                    or not np.array_equal(reference, case.reference[start:end])
                    or output.shape != reference.shape):
                raise ValueError(f"{root}: reference or output mismatch")
            if previous is None:
                valid = (hashlib.sha256(history.tobytes()).hexdigest() == cfg["history_sha256"]
                         if rgb else np.array_equal(history, palette_for(case, lane)[case.ids[:1]]))
            else:
                valid = np.array_equal(history, previous)
            if (not valid or history.dtype != np.uint8 or history.shape[1:] != reference.shape[1:]
                    or not 1 <= len(history) == row["history"] <= cfg["history"]):
                raise ValueError(f"{root}: history mismatch")
            if labels is not None and not np.array_equal(output, labels[start:end]):
                raise ValueError(f"{root}: scored masks differ from worker output")
            checks.append(dict(lane=lane, start=start, end=end, history=len(history),
                               used_history=1 if cfg["model"] == "eden" else len(history),
                               output_sha256=hashlib.sha256(output).hexdigest()))
            previous = np.concatenate([history, output[-cfg["history"]:]])[-cfg["history"]:].copy()
            cursor = end
        if cursor != len(case.reference):
            raise ValueError(f"Incomplete {lane} trace")
    return checks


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
