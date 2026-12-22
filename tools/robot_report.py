"""Build a static, frame-locked four-view report from a paired robot run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2

from tools.long_robots import events, ffmpeg, FPS, FRAMES, GAPS, W, H
from tools.score_long_robots import paired_summary, contrast, onset


ROUTES = ("straight", "cross")
LANES = ("seg_a", "rgb")


def video_length(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if (not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != FPS
                or (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (W, H)):
            raise ValueError(f"Wrong dimensions or fps: {path}")
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def mosaic(inputs, target, size, crf):
    width, height = size
    args = [ffmpeg(), "-nostdin", "-v", "error", "-y"]
    filters = []
    for i, path in enumerate(inputs):
        if path is None:
            args += ["-f", "lavfi", "-i", f"color=black:s={width}x{height}:r={FPS}:d={FRAMES/FPS}"]
        else:
            args += ["-threads", "2", "-i", str(path)]
        filters.append(f"[{i}:v]scale={width}:{height},setsar=1,format=yuv420p,"
                       f"tpad=stop_mode=add:stop={FRAMES},trim=end_frame={FRAMES},setpts=PTS-STARTPTS[v{i}]")
    filters.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[out]")
    temp = target.with_suffix(".part.mp4")
    subprocess.run([*args, "-filter_complex_threads", "3", "-filter_complex", ";".join(filters),
                    "-map", "[out]", "-an", "-threads", "5", "-c:v", "libx264", "-g", "36",
                    "-crf", str(crf), "-preset", "veryfast", "-movflags", "+faststart", str(temp)],
                   check=True)
    cap = cv2.VideoCapture(str(temp))
    try:
        if (cap.get(cv2.CAP_PROP_FRAME_COUNT) != FRAMES or cap.get(cv2.CAP_PROP_FPS) != FPS
                or cap.get(cv2.CAP_PROP_FRAME_WIDTH) != 2 * width
                or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) != 2 * height):
            raise ValueError(f"Bad mosaic: {temp}")
    finally:
        cap.release()
    if temp.stat().st_size > 24_000_000:
        temp.unlink()
        return False
    temp.replace(target)
    return True


def clip(run, cache, dest, event):
    key = event["case"]
    paths = [run / "public" / key / f"{lane}.mp4" for lane in ("reference", "gt")]
    lengths = [video_length(p) for p in paths]
    if lengths != [FRAMES, FRAMES]:
        raise ValueError(f"Short reference: {key}")
    for lane in LANES:
        directory = run / key / lane
        path = directory / f"{lane}.mp4"
        preview = run / "preview" / key / f"{lane}.mp4"
        if path.is_file():
            progress = json.loads((directory / "progress.json").read_text())
            config = json.loads((directory / "config.json").read_text())
            if (progress["state"] != "complete" or progress["committed"] != FRAMES
                    or config["case"] != key or config["lane"] != lane or config["policy"] != "recent_2"
                    or config["steps"] != 6 or config["seed"] != 123 or config["chunk"] != 120
                    or video_length(path) != FRAMES):
                raise ValueError(f"Invalid baseline: {path}")
            count = FRAMES
        elif preview.is_file():
            path = preview
            count = video_length(path)
            if not 0 < count < FRAMES:
                raise ValueError(f"Invalid preview: {path}")
        else:
            path, count = None, 0
        paths.append(path)
        lengths.append(count)
    fingerprint = hashlib.sha256(b"robot-mosaic-1")
    for path in paths:
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest() if path else bytes(32))
    filename = f"{key}-{fingerprint.hexdigest()[:12]}.mp4"
    target = cache / filename
    if not target.is_file():
        for size, crf in [((W, H), 17), ((648, 360), 21), ((576, 320), 25)]:
            if mosaic(paths, target, size, crf):
                break
        else:
            raise ValueError(f"Exceeds per-file limit: {target}")
    shutil.copyfile(target, dest / filename)
    print(key, lengths, flush=True)
    return dict(src=filename, lengths=lengths)


def verify_score(result, gap, *, family=False):
    if (result["protocol"] != "paired-robots-v1" or result["gap_s"] != gap
            or result["recovery_start"] != 1929 or result["recovery_frames"] != 12
            or result["pre_start"] != 1920 - gap * FPS - 36):
        raise ValueError("Wrong trial or recovery window")
    rows = {}
    for route in ROUTES:
        source = result["routes"][route]
        if source["case"] != events(gap, route)["case"]:
            raise ValueError("Wrong route")
        row = rows[route] = source["family"] if family else source
        if any(row["windows"][p]["rgb"] != source["windows"][p]["rgb"] for p in ("pre", "post")):
            raise ValueError("RGB changed across decoders")
        for window in row["windows"].values():
            for flags in window.values():
                if len(flags) != 12 or any(type(b) is not bool for b in flags):
                    raise ValueError("Invalid trial outcomes")
        if row["comparison"] != contrast(**{p: paired_summary(**v) for p, v in row["windows"].items()}):
            raise ValueError("Inconsistent route score")
    def joint(phase, lane):
        return [all(pair) for pair in zip(*(rows[r]["windows"][phase][lane] for r in ROUTES), strict=True)]
    summary = contrast(**{p: paired_summary(joint(p, "seg"), joint(p, "rgb")) for p in ("pre", "post")})
    if (result["family"] if family else result)["comparison"] != summary:
        raise ValueError("Inconsistent paired score")
    return summary


def timeline(path, event):
    result = json.loads(path.read_text())
    if (result["case"] != event["case"] or result["fps"] != FPS or len(result["rows"]) != FRAMES // FPS):
        raise ValueError(f"Unexpected time series: {path}")
    for second, row in enumerate(result["rows"]):
        n = sum(0 < i < event["hide_frame"] - FPS or i >= event["fully_visible_frame"]
                for i in range(second * FPS, (second + 1) * FPS))
        if row["second"] != second or row["visible"] != n or any(
                type(row[k]) is not int or not 0 <= row[k] <= n for k in ("fixed", "family", "rgb")):
            raise ValueError(f"Invalid second {second} in {path}")
    return result["rows"]


def build(run, cache, dest):
    cache.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run / "public/appearance.png", dest / "appearance.png")
    cases, results, families, exports, times = {}, {}, {}, [], []
    complete = 0
    for gap in reversed(GAPS):
        cases[gap] = {r: clip(run, cache, dest, events(gap, r)) for r in ROUTES}
        for route in ROUTES:
            event = events(gap, route)
            raw = run / event["case"] / "timeline.json"
            if not raw.is_file():
                continue
            if min(cases[gap][route]["lengths"]) != FRAMES:
                raise ValueError("Time series without both complete tracks")
            rows = timeline(raw, event)
            cases[gap][route]["timeline"] = rows
            times.extend(dict(gap_s=gap, route=route, **row) for row in rows)
        n = sum(v == FRAMES for row in cases[gap].values() for v in row["lengths"][2:])
        complete += n
        path = run / f"robots-{gap:02d}-scores.json"
        if not path.is_file():
            continue
        if n != 4:
            raise ValueError("Scores present without all generated videos")
        result = json.loads(path.read_text())
        results[gap] = verify_score(result, gap)
        families[gap] = verify_score(result, gap, family=True)
        for route in ROUTES:
            cases[gap][route]["comparison"] = result["routes"][route]["comparison"]
            cases[gap][route]["family"] = result["routes"][route]["family"]["comparison"]
        shutil.copyfile(path, dest / path.name)
        for decoder, summary in (("comparison", results[gap]), ("family", families[gap])):
            for route in ("paired", *ROUTES):
                item = summary if route == "paired" else cases[gap][route][decoder]
                exports.append(dict(gap_s=gap, route=route, decoder=decoder, **{phase + "_" + name: value
                                    for phase in ("pre", "post") for name, value in item[phase].items()},
                                    net_pp=item["net_pp"], eligible=item["eligible"], candidate=item["candidate"]))
    if exports:
        with (dest / "scores.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(exports[0]))
            writer.writeheader()
            writer.writerows(sorted(exports, key=lambda row: row["gap_s"]))
    if times:
        with (dest / "timeline.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(times[0]))
            writer.writeheader()
            writer.writerows(sorted(times, key=lambda row: row["gap_s"]))
    manifest = dict(gaps=GAPS, cases=cases, scores=results, onset=onset(results), complete=complete,
                    family_scores=families, family_onset=onset(families))
    text = json.dumps(manifest, allow_nan=False, separators=(",", ":"))
    (dest / "results.json").write_text(text)
    page = Path(__file__).with_name("robots.html").read_text()
    (dest / "index.html").write_text(page.replace("__REPORT__", text))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args()
    build(args.run, args.cache, args.dest)
