"""CPU scoring for paired long_robots rollouts from ubb.long_run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ubb.media import dump, read_video
from ubb.metrics import _confusion, _ious, _miou, decode
from tools.long_robots import GAPS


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


def inspect_target(obj, truth, counts, seg):
    """Separate wrong ID, missing (near black), and rejected off-palette colors."""
    region = truth == obj
    total = counts[obj].sum()
    if not total:
        raise ValueError(f"Missing GT id {obj} in recovery window")
    missing = (np.square(seg[region].astype(np.int32)).sum(axis=1) <= RADIUS ** 2).sum()
    categories = {"correct_color": counts[obj, obj], "wrong_id": counts[obj, 3 - obj],
                  "missing": missing, "off_palette": counts[obj, 0] - missing}
    return {k: float(v / total) for k, v in categories.items()}


def colors(obj, pixels):
    r, g, b = pixels.astype(np.int16).T
    red = float(np.mean(r - np.maximum(g, b) >= DOMINANCE))
    blue = float(np.mean(b - np.maximum(r, g) >= DOMINANCE))
    return dict(red=red, blue=blue, valid=red + blue, expected=red if obj == 1 else blue)


def color_family(image):
    """Fixed red/blue sensitivity check. No fitting to GT or generated pixels."""
    r, g, b = cv2.split(image)
    labels = np.zeros(r.shape, np.uint8)
    labels[cv2.subtract(r, cv2.max(g, b)) >= DOMINANCE] = 1
    labels[cv2.subtract(b, cv2.max(r, g)) >= DOMINANCE] = 2
    return labels


def identity_hit(counts):
    return bool(np.all(_ious(counts) >= .5) and
                np.all(2 * counts.diagonal()[1:] > counts[1:].sum(axis=1)))


def appearance_test(obj, pixels, templates):
    # The silhouettes translate without rotation or scale in both evaluation windows.
    own, other = templates[obj], templates[3 - obj]
    if not len(pixels) or pixels.shape != own.shape or own.shape != other.shape:
        raise ValueError("Expected both fully visible robots in scoring window")
    observed = colors(obj, pixels)
    initial = colors(obj, own)["expected"]
    if not initial:
        raise ValueError("Missing initial paint")
    mae = float(cv2.norm(pixels, own, cv2.NORM_L1) / (255 * pixels.size))
    alt = float(cv2.norm(pixels, other, cv2.NORM_L1) / (255 * pixels.size))
    paint = observed["expected"]
    # Only the chest emblems differ in white ink between the two templates.
    def white(image):
        return (image >= 210).all(axis=1)
    mark = white(own) != white(other)
    evidence = white(pixels)[mark] == white(own)[mark]
    symbol = float(evidence.mean()) if evidence.size else .5
    hit = paint >= initial / 2 and paint > observed["valid"] - paint and mae < alt
    return dict(**observed, initial=initial, mae=mae, alternate_mae=alt,
                symbol_agreement=symbol, hit=bool(hit))


def paired_summary(seg, rgb):
    if len(seg) != WINDOW or len(rgb) != WINDOW:
        raise ValueError("Incomplete paired window")
    a, b = np.asarray(seg, bool), np.asarray(rgb, bool)
    return dict(seg=float(a.mean()), rgb=float(b.mean()),
                delta_pp=100 * (int(a.sum()) - int(b.sum())) / WINDOW,
                both=int((a & b).sum()), seg_only=int((a & ~b).sum()),
                rgb_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))


def contrast(pre, post):
    # Preserve the observed post gap even if the pre-occlusion control failed.
    net = post["delta_pp"] - pre["delta_pp"]
    valid = pre["both"] >= 9
    return dict(pre=pre, post=post, net_pp=net, eligible=valid,
                candidate=valid and post["delta_pp"] >= 25 and net >= 25)


def onset(results):
    """Consecutive bins, in increasing order. Never bridge missing or invalid controls."""
    prior = None
    for gap in GAPS:
        trial = results.get(gap)
        if not trial or not trial["eligible"]:
            return None
        if trial["candidate"] and prior:
            return prior
        prior = gap if trial["candidate"] else None
    return None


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
    before = hide - event["fps"] - WINDOW
    if not 0 < before < hide < exit_at <= first <= event["frames"] - WINDOW:
        raise ValueError(f"{key}: invalid recovery window")
    image = cv2.imread(str(data / "Cases" / key / "reference.png"))
    if image is None or image.shape[:2] != (event["height"], event["width"]):
        raise ValueError(f"{key}: invalid appearance template")
    full = np.zeros((3, 3), np.int64)
    recovery = np.zeros_like(full)
    votes, hidden = [], []
    windows = {name: dict(seg=[], rgb=[]) for name in ("pre", "post")}
    family_windows = {name: dict(seg=[], rgb=windows[name]["rgb"]) for name in windows}
    family_ious = {name: [] for name in windows}
    pre_votes = []
    appearance = {name: {1: [], 2: []} for name in windows}
    lanes = [frames(run / key / lane, event) for lane in ("seg_a", "rgb")]
    for i, (truth, seg, rgb) in enumerate(zip(masks(labels, event), *lanes, strict=True)):
        if not i:
            templates = {obj: image[truth == obj][:, ::-1].copy() for obj in (1, 2)}
            continue
        _, pred = decode(seg, palette, RADIUS)
        counts = _confusion(truth, pred, 3)
        full += counts
        if hide <= i < exit_at:
            if counts[1:].any():
                raise ValueError(f"{key}: visible GT during gap at {i}")
            hidden.append(np.count_nonzero(pred) / pred.size)
        if before <= i < before + WINDOW or first <= i < first + WINDOW:
            phase = "pre" if i < hide else "post"
            current = []
            for obj in (1, 2):
                current.append(inspect_target(obj, truth, counts, seg))
                appearance[phase][obj].append(appearance_test(obj, rgb[truth == obj], templates))
            windows[phase]["seg"].append(identity_hit(counts))
            family_counts = _confusion(truth, color_family(seg), 3)
            family_windows[phase]["seg"].append(identity_hit(family_counts))
            family_ious[phase].append(_ious(family_counts))
            windows[phase]["rgb"].append(all(rows[-1]["hit"] for rows in appearance[phase].values()))
            if phase == "post":
                recovery += counts
                votes.extend(current)
            else:
                pre_votes.extend(current)
    hits = windows["post"]["seg"]
    majority = {k: float(np.mean([v[k] > .5 for v in votes])) for k in votes[0]}
    majority["mixed"] = sum(max(v.values()) <= .5 for v in votes) / len(votes)
    seg_stats = dict(both_correct_rate=float(np.mean(hits)), both_correct=hits,
                     miou=_miou(full), recovery_miou=_miou(recovery),
                     pre_pixel_fraction=average(pre_votes),
                     recovery_pixel_fraction=average(votes), recovery_majority_rate=majority,
                     hidden_foreground_fraction=float(np.mean(hidden)),
                     hidden_any_foreground_rate=float(np.mean(np.array(hidden) > 0)))
    family = dict(windows=family_windows,
                  comparison=contrast(**{k: paired_summary(**v) for k, v in family_windows.items()}),
                  per_id_iou={p: np.mean(v, axis=0).tolist() for p, v in family_ious.items()})
    return dict(case=key, seg_a=seg_stats, windows=windows, family=family,
                comparison=contrast(**{k: paired_summary(**v) for k, v in windows.items()}),
                rgb={str(obj): average(rows) for obj, rows in appearance["post"].items()},
                rgb_pre={str(obj): average(rows) for obj, rows in appearance["pre"].items()})


def joint_windows(routes):
    return {phase: {lane: np.logical_and(*(r["windows"][phase][lane] for r in routes.values()))
                    for lane in ("seg", "rgb")} for phase in ("pre", "post")}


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
    for field in ("fps", "frames", "width", "height", "hide_frame", "exit_frame", "fully_visible_frame"):
        if events["straight"][field] != events["cross"][field]:
            raise ValueError(f"Unpaired {field}")
    routes = {route: score_route(data, run, event) for route, event in events.items()}
    windows = joint_windows(routes)
    family = joint_windows({k: v["family"] for k, v in routes.items()})
    paired = windows["post"]["seg"]
    comparison = contrast(**{k: paired_summary(**v) for k, v in windows.items()})
    return dict(gap_s=gap, recovery_start=events["straight"]["fully_visible_frame"],
                pre_start=events["straight"]["hide_frame"] - events["straight"]["fps"] - WINDOW,
                comparison=comparison, protocol="paired-robots-v1",
                family=dict(comparison=contrast(**{k: paired_summary(**v) for k, v in family.items()}),
                            criterion=f"Post hoc sensitivity check. Red or blue leads by >= {DOMINANCE}. "
                                      "Same IoU and coverage criteria. No recoloring or ID remapping."),
                recovery_frames=WINDOW, paired_both_correct_rate=float(paired.mean()),
                paired_both_correct=paired.tolist(), routes=routes,
                segmentation=f"Fixed IDs, RGB radius {RADIUS}. Both need IoU >= 0.5 and >50% "
                             "correct GT color. Full mIoU excludes frame zero and background. "
                             "Missing means near-black GT pixels. Off-palette means rejected colors.",
                appearance=f"GT mask red/blue dominance >= {DOMINANCE}. Require >= half initial "
                           "paint coverage, more expected than opposite paint and lower RGB MAE "
                           "to own template. White emblem agreement is a separate diagnostic. "
                           "Misalignment can lower these proxies for appearance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gap", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.data, args.run, args.gap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    dump(tmp, result)
    tmp.replace(args.output)
    print(f"paired_both_correct_rate={result['paired_both_correct_rate']:.4f}")


if __name__ == "__main__":
    main()
