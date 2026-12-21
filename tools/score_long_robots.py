"""CPU scoring for paired long_robots rollouts from ubb.long_run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ubb.media import dump, read_video
from ubb.metrics import _confusion, _ious, _miou, decode


WINDOW = 12
RADIUS = 64
DOMINANCE = 45


def frames(root, event):
    """Ignore native H3 padding and verify logical RGB pixels before scoring."""
    cursor = 0
    for row in json.loads((root / "trace.json").read_text()):
        start, end = row["start"], row["end"]
        if start != cursor or not start < end <= event["frames"]:
            raise ValueError(f"{root}: noncontiguous trace at {cursor}")
        directory = root / "chunks" / f"{start:05d}"
        receipt = json.loads((directory / "committed.json").read_text())
        if any(row[k] != receipt[k] for k in ("start", "end", "output_sha256")):
            raise ValueError(f"{directory}: trace differs from receipt")
        clip = read_video(directory / "result.mp4", fps=event["fps"], limit=end - start)
        if clip.shape[1:] != (event["height"], event["width"], 3):
            raise ValueError(f"{directory}: wrong frame size")
        if hashlib.sha256(clip).hexdigest() != row["output_sha256"]:
            raise ValueError(f"{directory}: output hash mismatch")
        yield from clip
        cursor = end
    if cursor != event["frames"]:
        raise ValueError(f"{root}: incomplete trace")


def masks(path, event):
    # The uncompressed ids.npy is nearly 1 GB. Read one C-order plane at a time.
    with zipfile.ZipFile(path) as archive, archive.open("ids.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"{path}: expected v1.0 masks")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if fortran or dtype != np.uint8 or shape != (event["frames"], event["height"], event["width"]):
            raise ValueError(f"{path}: invalid masks")
        count, height, width = shape
        for _ in range(count):
            yield np.frombuffer(stream.read(height * width), dtype).reshape(height, width)


def inspect_target(obj, truth, counts, seg, rgb):
    """Separate wrong ID, missing (near black), and rejected off-palette colors."""
    region = truth == obj
    total = counts[obj].sum()
    if not total:
        raise ValueError(f"Missing GT id {obj} in recovery window")
    missing = (np.square(seg[region].astype(np.int32)).sum(axis=1) <= RADIUS ** 2).sum()
    categories = {"correct_color": counts[obj, obj], "wrong_id": counts[obj, 3 - obj],
                  "missing": missing, "off_palette": counts[obj, 0] - missing}
    votes = {k: float(v / total) for k, v in categories.items()}
    r, g, b = rgb[region].astype(np.int16).T
    red = float(np.mean(r - np.maximum(g, b) >= DOMINANCE))
    blue = float(np.mean(b - np.maximum(r, g) >= DOMINANCE))
    return votes, dict(red=red, blue=blue, valid=red + blue, expected=red if obj == 1 else blue)


def average(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def score_route(data, run, event):
    key = event["case"]
    labels = data / "labels" / f"{key}.npz"
    with np.load(labels, allow_pickle=False) as z:
        palette = z["palette"]
    if palette.shape != (3, 3) or palette[0].any():
        raise ValueError(f"{key}: expected black and two ID colors")
    hide, exit_at, first = (event[k] for k in ("hide_frame", "exit_frame", "fully_visible_frame"))
    if not 0 < hide < exit_at <= first <= event["frames"] - WINDOW:
        raise ValueError(f"{key}: invalid recovery window")
    full = np.zeros((3, 3), np.int64)
    recovery = np.zeros_like(full)
    hits, votes, hidden = [], [], []
    appearance = {1: [], 2: []}
    lanes = [frames(run / key / lane, event) for lane in ("seg_a", "rgb")]
    for i, (truth, seg, rgb) in enumerate(zip(masks(labels, event), *lanes, strict=True)):
        if not i:
            continue
        _, pred = decode(seg, palette, RADIUS)
        counts = _confusion(truth, pred, 3)
        full += counts
        if hide <= i < exit_at:
            if counts[1:].any():
                raise ValueError(f"{key}: visible GT during gap at {i}")
            hidden.append(np.count_nonzero(pred) / pred.size)
        if first <= i < first + WINDOW:
            recovery += counts
            for obj in (1, 2):
                vote, colors = inspect_target(obj, truth, counts, seg, rgb)
                votes.append(vote)
                appearance[obj].append(colors)
            hits.append(bool(np.all(_ious(counts) >= .5)) and
                        all(v["correct_color"] > .5 for v in votes[-2:]))
    majority = {k: float(np.mean([v[k] > .5 for v in votes])) for k in votes[0]}
    majority["mixed"] = sum(max(v.values()) <= .5 for v in votes) / len(votes)
    seg_stats = dict(both_correct_rate=float(np.mean(hits)), both_correct=hits,
                     miou=_miou(full), recovery_miou=_miou(recovery),
                     recovery_pixel_fraction=average(votes), recovery_majority_rate=majority,
                     hidden_foreground_fraction=float(np.mean(hidden)),
                     hidden_any_foreground_rate=float(np.mean(np.array(hidden) > 0)))
    return dict(case=key, seg_a=seg_stats,
                rgb={str(obj): average(rows) for obj, rows in appearance.items()})


def score(data, run, gap):
    events = {}
    for route in ("straight", "cross"):
        key = f"long_robots_{gap:02d}s_{route}"
        event = json.loads((data / "Cases" / key / "events.json").read_text())
        if (event["case"], event["route"], event["gap_s"]) != (key, route, gap):
            raise ValueError(f"{key}: unexpected case metadata")
        if event["exit_frame"] - event["hide_frame"] != gap * event["fps"]:
            raise ValueError(f"{key}: inconsistent gap")
        events[route] = event
    for field in ("fps", "frames", "width", "height", "exit_frame", "fully_visible_frame"):
        if events["straight"][field] != events["cross"][field]:
            raise ValueError(f"Unpaired {field}")
    routes = {route: score_route(data, run, event) for route, event in events.items()}
    paired = np.logical_and(*(r["seg_a"]["both_correct"] for r in routes.values()))
    return dict(gap_s=gap, recovery_start=events["straight"]["fully_visible_frame"],
                recovery_frames=WINDOW, paired_both_correct_rate=float(paired.mean()),
                paired_both_correct=paired.tolist(), routes=routes,
                segmentation=f"Fixed IDs, RGB radius {RADIUS}. Both need IoU >= 0.5 and >50% "
                             "correct GT color. Full mIoU excludes frame zero and background. "
                             "Missing means near-black GT pixels. Off-palette means rejected colors.",
                appearance=f"Recovery only. GT mask fractions with red or blue ahead by >= {DOMINANCE}. "
                           "Valid sums both. Expected is red for 1 and blue for 2. "
                           "These proxies cannot track motion or verify object identity.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gap", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.data, args.run, args.gap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, result)
    print(f"paired_both_correct_rate={result['paired_both_correct_rate']:.4f}")


if __name__ == "__main__":
    main()
