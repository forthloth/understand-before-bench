"""Descriptive per-second diagnostics on fully visible frames of a single baseline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tools.long_robots import events, GAPS
from tools.score_long_robots import (appearance_test, color_family, frames, identity_hit, masks,
                                     RADIUS)
from ubb.media import dump
from ubb.metrics import _confusion, decode


def tally(event, ids, appearance, segmentation, rgb):
    fps = event["fps"]
    rows = [dict(second=t, visible=0, fixed=0, family=0, rgb=0)
            for t in range(event["frames"] // fps)]
    palette = np.uint8(event["palette"])
    for i, (truth, seg, rendered) in enumerate(zip(ids, segmentation, rgb, strict=True)):
        if i == 0:
            templates = {obj: appearance[truth == obj] for obj in (1, 2)}
            continue
        # Skip the entire closing second and all frames before full reappearance.
        if event["hide_frame"] - fps <= i < event["fully_visible_frame"]:
            continue
        row = rows[i // fps]
        row["visible"] += 1
        _, fixed = decode(seg, palette, RADIUS)
        row["fixed"] += int(identity_hit(_confusion(truth, fixed, 3)))
        row["family"] += int(identity_hit(_confusion(truth, color_family(seg), 3)))
        row["rgb"] += int(all(appearance_test(k, rendered[truth == k], templates)["hit"]
                              for k in (1, 2)))
    return rows


def measure(data, run, event):
    key = event["case"]
    case = data / "Cases" / key
    if json.loads((case / "events.json").read_text()) != event:
        raise ValueError(f"Unexpected {key} metadata")
    folders = [run / key / lane for lane in ("seg_a", "rgb")]
    for folder in folders:
        config = json.loads((folder / "config.json").read_text())
        state = json.loads((folder / "progress.json").read_text())
        if (state["state"] != "complete" or config["policy"] != "recent_2"
                or config["case"] != key or config["lane"] != folder.name):
            raise ValueError(f"Expected complete baseline at {folder}")
    rgb = cv2.imread(str(case / "reference.png"))[:, :, ::-1]
    ids = masks(data / "labels" / f"{key}.npz", event)
    rows = tally(event, ids, rgb, *(frames(folder, event) for folder in folders))
    target = run / key / "timeline.json"
    tmp = target.with_suffix(".tmp")
    dump(tmp, dict(case=key, fps=event["fps"], rows=rows))
    tmp.replace(target)
    print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gap", type=int, choices=GAPS, nargs="+", default=GAPS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for gap in args.gap:
        for route in ("straight", "cross"):
            measure(args.data, args.run, events(gap, route))
