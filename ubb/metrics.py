"""Identity diagnostics. All comparisons exclude frame zero and preserve ID order."""
import json

import cv2
import numpy as np

from .media import read_video, write_video
from .runner import palette_for


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _timing(trace, frames):
    starts = [row["start"] for row in trace]
    if not starts or starts[0] != 0 or [r["end"] for r in trace] != starts[1:] + [frames]:
        raise ValueError("RGB trace must cover each frame exactly once")
    if any(r["end"] <= r["start"] or len(r["age_ms"]) != r["end"] - r["start"] for r in trace):
        raise ValueError("Each chunk needs one age per generated frame")
    ages = [age for row in trace for age in row["age_ms"]]
    seconds = sum(row["seconds"] for row in trace)
    return dict(rgb_fps=frames / seconds if seconds else None, rgb_seconds=seconds,
                chunk_count=len(trace), ttff_s=trace[0]["ready_s"],
                age_p95_ms=float(np.percentile(ages, 95)))


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def _motion_mae(rgb, reference):
    prev, ref = _gray(rgb[0]), _gray(reference[0])
    errors = []
    for frame, target in zip(rgb[1:], reference[1:]):
        cur, nxt = _gray(frame), _gray(target)
        errors.append(cv2.norm(cv2.absdiff(prev, cur), cv2.absdiff(ref, nxt), cv2.NORM_L1)
                      / (prev.size * 255))
        prev, ref = cur, nxt
    return _mean(errors)


def track(rgb, first):
    """X is a proxy anchored on the first mask, without S or later labels."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    grid = np.indices(first.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
    ids = np.empty((len(rgb), *first.shape), np.uint8)
    ids[0] = first
    prev = _gray(rgb[0])
    for i in range(1, len(rgb)):
        cur = _gray(rgb[i])
        coords = grid + flow.calc(cur, prev, None)
        ids[i] = cv2.remap(ids[i - 1], coords, None, cv2.INTER_NEAREST)
        prev = cur
    return ids


def decode(frame, palette, threshold):
    """Return nearest-label IDs and IDs after rejecting colors outside the radius."""
    pixels = frame.astype(np.float32)
    best = np.full(frame.shape[:2], np.inf, dtype=np.float32)
    ids = np.zeros(best.shape, dtype=np.uint8)
    for i, color in enumerate(palette):
        r, g, b = cv2.split(cv2.subtract(pixels, tuple(map(float, color))))
        distance = r * r + g * g + b * b
        ids[distance < best] = i
        np.minimum(best, distance, out=best)
    return ids, np.where(best <= threshold ** 2, ids, np.uint8(0))


def _confusion(truth, prediction, n):
    pair = truth.astype(np.int32) * n + prediction
    return np.bincount(pair.ravel(), minlength=n * n).reshape(n, n)


def _ious(counts):
    common = counts.diagonal(axis1=-2, axis2=-1)[..., 1:]
    union = (counts.sum(-1) + counts.sum(-2))[..., 1:] - common
    return np.divide(common, union, out=np.full(common.shape, np.nan), where=union > 0)


def _miou(counts):
    values = _ious(counts)
    return _mean(values[np.isfinite(values)])


def _boundary_f(truth, prediction, n):
    # Micro-average matches across frames per object, then average foreground IDs.
    radius = max(1, round(np.hypot(*truth.shape[1:]) * 0.005))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    scores = []
    for obj in range(1, n):
        gt_count = pred_count = gt_hits = pred_hits = 0
        for a, b in zip(truth[1:], prediction[1:]):
            gt, pred = cv2.compare(a, obj, cv2.CMP_EQ), cv2.compare(b, obj, cv2.CMP_EQ)
            gt -= cv2.erode(gt, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            pred -= cv2.erode(pred, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            gt_count += cv2.countNonZero(gt)
            pred_count += cv2.countNonZero(pred)
            gt_hits += cv2.countNonZero(gt & cv2.dilate(pred, kernel))
            pred_hits += cv2.countNonZero(pred & cv2.dilate(gt, kernel))
        if gt_count or pred_count:
            denom = gt_hits * pred_count + pred_hits * gt_count
            scores.append(2 * gt_hits * pred_hits / denom if denom else 0.0)
    return _mean(scores)


def _recovery(visible, hit, window):
    events = []
    for obj in range(visible.shape[1]):
        seen = visible[:, obj]
        for t in np.flatnonzero(~seen[:-1] & seen[1:]) + 1:
            if seen[:t].any():
                span = slice(t, t + window)
                events.append(hit[span, obj][seen[span]].mean())
    return _mean(events)


def _summarize(result, lane, counts, starts, fps):
    total = counts[1:].sum(axis=0)
    visible = counts.sum(axis=2)[:, 1:] > 0
    hit = _ious(counts) >= 0.5
    result[f"{lane}_miou"] = _miou(total)
    result[f"{lane}_per_id"] = [float(v) if np.isfinite(v) else None for v in _ious(total)]
    result[f"{lane}_cross_chunk"] = _mean(hit[starts][visible[starts]])
    result[f"{lane}_recovery"] = _recovery(visible, hit, round(fps / 2))
    # A strict majority on the true object distinguishes background loss and
    # reassignment to another ID. A split vote has no majority (code -1).
    rows = counts[1:, 1:][visible[1:]]
    majority = np.where(2 * rows.max(1) > rows.sum(1), rows.argmax(1), -1)
    obj = np.nonzero(visible[1:])[1] + 1
    result[f"{lane}_loss_proxy"] = _mean(majority == 0)
    result[f"{lane}_wrong_id_proxy"] = _mean((majority > 0) & (majority != obj))
    return hit[1:][visible[1:]], majority


def score(case, config, folder):
    rgb = read_video(folder / "rgb.mp4")
    if rgb.shape != case.reference.shape:
        raise ValueError("RGB shape or frame count differs from reference")
    trace = json.loads((folder / "rgb.json").read_text())
    result = _timing(trace, len(rgb))
    result["motion_mae"] = _motion_mae(rgb, case.reference)
    if case.ids is None:
        return result

    truth = case.ids
    n = len(case.palette)
    x = track(rgb, truth[0])
    del rgb
    write_video(folder / "x.mp4", case.palette[x])
    counts = np.stack([_confusion(a, b, n) for a, b in zip(truth, x)])
    del x
    result["x_tracker"] = "DIS optical flow proxy"
    result["id_names"] = list(case.names)
    starts = [r["start"] for r in trace[1:]]
    x_hit, x_majority = _summarize(result, "x", counts, starts, config["fps"])
    result["static_miou"] = _miou(sum(_confusion(a, truth[0], n) for a in truth[1:]))

    for lane in ("seg_a", "seg_b"):
        if lane not in config["lanes"]:
            continue
        palette = palette_for(case, lane)
        frames = np.load(folder / f"{lane}.npy", mmap_mode="r")
        if frames.shape != case.reference.shape or frames.dtype != np.uint8:
            raise ValueError(f"Invalid {lane} shape or dtype")
        pred = np.empty_like(truth)
        raw_counts = np.zeros((n, n), dtype=np.int64)
        for i, frame in enumerate(frames):
            raw, pred[i] = decode(frame, palette, config["threshold"])
            if i:
                raw_counts += _confusion(truth[i], raw, n)
        result[f"{lane}_nearest_miou"] = _miou(raw_counts)
        counts = np.stack([_confusion(a, b, n) for a, b in zip(truth, pred)])
        starts = [r["start"] for r in json.loads((folder / f"{lane}.json").read_text())[1:]]
        hit, majority = _summarize(result, lane, counts, starts, config["fps"])
        result[f"{lane}_boundary_f"] = _boundary_f(truth, pred, n)
        if lane == "seg_a":
            seg_a = pred
            both_wrong = ~hit & ~x_hit
            result.update(both_correct=_mean(hit & x_hit), seg_only=_mean(hit & ~x_hit),
                          x_only=_mean(~hit & x_hit), both_wrong=_mean(both_wrong),
                          both_wrong_same_code=_mean(both_wrong & (majority == x_majority)),
                          both_wrong_diff_code=_mean(both_wrong & (majority != x_majority)))
        else:
            result["ab_miou"] = _miou(sum(_confusion(a, b, n) for a, b in zip(seg_a[1:], pred[1:])))
    return result
