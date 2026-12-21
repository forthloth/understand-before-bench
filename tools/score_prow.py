"""Streaming CPU diagnostics for the 30-second PROWBench white proxy rollout."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import cv2
import numpy as np


FPS = 24
FRAMES = 720
SIZE = (864, 480)
NEAR_STATIC = 1 / 255


def boundaries(folder):
    """Use actual rollout boundaries when available, even for unequal chunks."""
    trace = folder / "trace.json"
    if trace.exists():
        cursor, starts = 0, []
        for row in json.loads(trace.read_text()):
            if row["start"] != cursor or not cursor < row["end"] <= FRAMES:
                raise ValueError(f"{trace}: noncontiguous trace at frame {cursor}")
            starts.append(cursor)
            cursor = row["end"]
        if cursor != FRAMES:
            raise ValueError(f"{trace}: incomplete trace")
        return starts[1:], "trace.json"
    config = folder / "config.json"
    if config.exists():
        chunk = json.loads(config.read_text())["chunk"]
        if type(chunk) is not int or chunk < 2:
            raise ValueError(f"{config}: invalid chunk")
        return list(range(chunk, FRAMES, chunk)), "config.json"
    return list(range(120, FRAMES, 120)), "assumed ubb.long_run default of 120 frames"


def gray_frames(path, *, reference):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS), FPS, abs_tol=.001):
            raise ValueError(f"{path}: expected readable {FPS} fps video")
        for i in range(FRAMES):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"{path}: decoded {i} frames, expected {FRAMES}")
            if reference:
                frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
            elif frame.shape[1::-1] != SIZE:
                raise ValueError(f"{path}: expected {SIZE[0]}x{SIZE[1]} at frame {i}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if cap.grab():
            raise ValueError(f"{path}: more than {FRAMES} frames")
    finally:
        cap.release()


def changes(video, reference):
    # Keep only one scalar per metric per transition, never a full decoded clip.
    rows = np.empty((FRAMES - 1, 3), dtype=np.float64)
    with closing(gray_frames(video, reference=False)) as generated, \
            closing(gray_frames(reference, reference=True)) as proxy:
        prev, ref = next(generated), next(proxy)
        for i, (cur, target) in enumerate(zip(generated, proxy, strict=True)):
            a, b = cv2.absdiff(cur, prev), cv2.absdiff(target, ref)
            rows[i] = (cv2.mean(a)[0] / 255, cv2.mean(b)[0] / 255,
                       cv2.norm(a, b, cv2.NORM_L1) / (a.size * 255))
            prev, ref = cur, target
    return rows


def summarize(values, boundary):
    at = float(values[boundary].mean()) if boundary.any() else None
    within = float(values[~boundary].mean()) if (~boundary).any() else None
    comparable = at is not None and within is not None
    return dict(mean_abs_change=float(values.mean()),
                near_static_fraction=float((values <= NEAR_STATIC).mean()),
                boundary_mean=at, within_mean=within,
                boundary_above_within_mean=at > within if comparable else None,
                boundary_to_within_ratio=at / within if comparable and within else None)


def score(data, video):
    starts, source = boundaries(video.parent)
    rows = changes(video, data / "Cases" / "prow_park" / "code_video.mp4")
    boundary = np.isin(np.arange(1, FRAMES), starts)
    return dict(
        case="prow_park", fps=FPS, frames=FRAMES, size=list(SIZE), transitions=len(rows),
        diagnostic_only=True, official_appearance_gt=False,
        scope="The white proxy has no official appearance ground truth. These motion diagnostics "
              "cannot establish visual quality, identity or recall.",
        method="Resize the proxy to the generated size with INTER_AREA. Mean absolute change uses "
               "consecutive grayscale frames scaled to [0,1]. Motion MAE compares their absolute "
               "change maps pixel by pixel. Near-static means mean change <= threshold. Boundary "
               "means use the transition into each zero-based start frame. A higher mean is "
               "descriptive only. Null indicates an empty group or zero denominator.",
        near_static_threshold=NEAR_STATIC, boundary_source=source,
        motion_mae=float(rows[:, 2].mean()),
        generated=summarize(rows[:, 0], boundary), reference=summarize(rows[:, 1], boundary),
        boundaries=[dict(frame=i, time_s=i / FPS, generated=float(rows[i - 1, 0]),
                         reference=float(rows[i - 1, 1]), motion_mae=float(rows[i - 1, 2]))
                    for i in starts],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.data, args.video)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"motion_mae={result['motion_mae']:.6f}")


if __name__ == "__main__":
    main()
