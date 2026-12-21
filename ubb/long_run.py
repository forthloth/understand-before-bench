"""Restartable H3 rollouts with one optional, matched-budget history intervention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

from .data import identifier
from .h3 import H3, aligned_reference
from .media import dump, read_video
from .runner import MASK_PROMPT, input_hashes
from .stream import Chunk


SIZE = (864, 480)
FPS = 24


def record(path, data):
    tmp = path.with_suffix(".tmp")
    dump(tmp, data)
    tmp.replace(path)


def blocks(path, length):
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 2 or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
            raise ValueError(f"{path}: expected a 24 fps video")
        for start in range(0, count, length):
            clip = np.empty((min(count - start, length), SIZE[1], SIZE[0], 3), np.uint8)
            for img in clip:
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"{path}: truncated stream")
                cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB, dst=img)
            yield start, clip, count
        if cap.grab():
            raise ValueError(f"{path}: frame count mismatch")
    finally:
        cap.release()


def initial(data, key, lane):
    folder = data / "Cases" / key
    if lane == "rgb":
        img = cv2.imread(str(folder / "reference.png"))
        text = (folder / "prompt.txt").read_text().strip()
        if img is None or not text:
            raise ValueError(key)
        return cv2.resize(img, SIZE)[:, :, ::-1].copy(), text
    with np.load(data / "labels" / f"{key}.npz", allow_pickle=False) as z:
        palette = z["palette"]
        if lane == "seg_b":
            palette[1:] = np.roll(palette[1:], 1, axis=0)
        return palette[cv2.resize(z["ids"][0], SIZE, interpolation=cv2.INTER_NEAREST_EXACT)], MASK_PROMPT


def pixels(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def verify_input(directory, chunk):
    request = json.loads((directory / "request.json").read_text())
    if request["seed"] != chunk.seed or not request["prompt"].endswith(chunk.text):
        raise ValueError(f"{directory}: wrong seed or prompt")
    images = [directory / f"history_{i+1}.png" for i in range(len(chunk.history))]
    uris = [x["uri"] for x in request["conditions"]]
    if uris != [p.resolve().as_uri() for p in images + [directory / "condition.mp4"]]:
        raise ValueError(f"{directory}: unexpected conditions")
    for i, path in enumerate(images):
        if not np.array_equal(cv2.imread(str(path))[:, :, ::-1], chunk.history[i]):
            raise ValueError(f"{directory}: unexpected history frame {i}")


def commit(model, chunk, indices, *, shared=False):
    directory = model.folder / f"{chunk.start:05d}"
    receipt = directory / "committed.json"
    spec = dict(start=chunk.start, end=chunk.start + len(chunk.reference), seed=chunk.seed,
                history_indices=indices, reference_sha256=pixels(chunk.reference),
                history_sha256=pixels(chunk.history))
    if directory.is_symlink() != shared:
        raise ValueError(f"Unexpected shared checkpoint: {directory}")
    if receipt.exists():
        row = json.loads(receipt.read_text())
        verify_input(directory, chunk)
        output = read_video(directory / "result.mp4")[:len(chunk.reference)]
        if any(row[k] != v for k, v in spec.items()) or pixels(output) != row["output_sha256"]:
            raise ValueError(f"Checkpoint changed: {directory}")
        return output, row
    if shared:
        raise ValueError(f"Missing parent checkpoint: {directory}")
    if directory.exists():
        # Preserve interrupted attempts and their server job IDs.
        directory.rename(directory.with_name(f"{directory.name}.incomplete-{time.time_ns()}"))
    then = time.monotonic()
    output = model.generate(chunk)
    verify_input(directory, chunk)
    row = dict(**spec, seconds=time.monotonic() - then, output_sha256=pixels(output),
               tail_padding=len(aligned_reference(chunk.reference)) - len(chunk.reference))
    record(receipt, row)
    return output, row


def thumbnail(frame):
    return cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)


def retrieve(samples, start, clip, age):
    """Match the middle of the released block to distant past proxy frames."""
    offset = len(clip) // 2
    query = thumbnail(clip[offset])
    errors = {i: cv2.norm(img, query, cv2.NORM_L1) / query.size for i, img in samples.items()
              if i < start - 2 and i <= start + offset - age}
    if not errors:
        raise ValueError("Insufficient history at intervention")
    best = min(errors.values())
    index = max(i for i, error in errors.items() if error <= best + 2)
    return dict(query=start + offset, index=index, mae=errors[index], best_mae=best,
                candidates=len(errors))


def history_frame(pieces, index):
    for directory, row in pieces:
        if row["start"] <= index < row["end"]:
            video = read_video(directory / "result.mp4", limit=row["end"] - row["start"])
            if pixels(video) != row["output_sha256"]:
                raise ValueError(f"Changed historical output: {directory}")
            return video[index - row["start"]].copy()
    raise ValueError(f"Frame {index} not in the committed prefix")


def share(parent, destination):
    source = parent / "chunks" / destination.name
    if not (source / "committed.json").is_file():
        raise ValueError(f"Expected a committed baseline chunk at {source}")
    if not destination.is_symlink():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(os.path.relpath(source.resolve(), destination.parent.resolve()),
                               target_is_directory=True)
    if destination.resolve() != source.resolve():
        raise ValueError(f"Unexpected prefix link: {destination}")


def prefix_candidates(output, root, cfg):
    """Only identical conditions on completed trajectories from this run are eligible."""
    fields = ("seed", "chunk", "steps", "fps", "size", "lane", "model", "text", "policy", "first_sha256")
    result = []
    for parent in sorted(output.glob("*/" + cfg["lane"])):
        if parent == root or not (parent / "progress.json").exists():
            continue
        if json.loads((parent / "progress.json").read_text())["state"] != "complete":
            continue
        other = json.loads((parent / "config.json").read_text())
        if all(other[k] == cfg[k] for k in fields):
            result.append(parent)
    return result


def match_prefix(candidates, chunk, indices):
    reference, history = pixels(chunk.reference), pixels(chunk.history)
    compatible = []
    for candidate in candidates:
        path = candidate / "chunks" / f"{chunk.start:05d}" / "committed.json"
        if not path.is_file():
            continue
        row = json.loads(path.read_text())
        if (row["reference_sha256"], row["history_sha256"], row["history_indices"],
                row["seed"], row["start"], row["end"]) == (
                reference, history, indices, chunk.seed, chunk.start, chunk.start + len(chunk.reference)):
            compatible.append(candidate)
    return compatible


def encode(path, pieces):
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = path.with_suffix(".part.mp4")
    cmd = [exe, "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-s", "864x480",
           "-pix_fmt", "rgb24", "-r", "24", "-i", "pipe:0", "-an", "-c:v", "libx264",
           "-threads", "3", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for folder, row in pieces:
            clip = read_video(folder / "result.mp4")[:row["end"] - row["start"]]
            if pixels(clip) != row["output_sha256"]:
                raise ValueError(f"Output changed: {folder}")
            proc.stdin.write(clip)
    if proc.returncode:
        raise RuntimeError(f"Encoding failed: {tmp}")
    tmp.replace(path)


def run(args):
    key = identifier(args.case)
    if not 2 <= args.chunk <= 345 or args.steps < 1:
        raise ValueError("Invalid chunk or step count")
    lane = args.lane
    root = args.output / key / lane
    fork = args.fork_at
    if (fork is None) != (args.fork_from is None):
        raise ValueError("Specify both --fork-from and --fork-at")
    if fork is not None and (fork < args.chunk or fork % args.chunk or args.min_age < 0):
        raise ValueError("Expected a positive chunk boundary and a nonnegative minimum age")
    root.mkdir(parents=True, exist_ok=True)
    model = H3(args.endpoint, root / "chunks", args.steps)
    first, text = initial(args.data, key, lane)
    folder = args.data / "Cases" / key
    cfg = dict(case=key, seed=args.seed, chunk=args.chunk, steps=args.steps, fps=FPS, size=list(SIZE),
               inputs=input_hashes(args.data, key), lane=lane, model=model.model, text=text,
               policy="recent_2", first_sha256=pixels(first))
    if fork is not None:
        parent = args.fork_from / key / lane
        if (parent.resolve() == root.resolve() or
                json.loads((parent / "config.json").read_text()) != cfg or
                json.loads((parent / "progress.json").read_text())["state"] != "complete"):
            raise ValueError("Need a completed and matching recent_2 baseline in a separate directory")
        cfg.update(policy="retrieved_once", fork_at=fork, min_age_s=args.min_age,
                   stride=6, resolution=[48, 27], mae_tolerance=2)
    config = root / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError(f"Use a new directory for changed inputs: {root}")
    record(config, cfg)
    history, indices = first[None], []
    pieces, samples = [], {}
    candidates = (prefix_candidates(args.output, root, cfg)
                  if getattr(args, "reuse_prefix", False) and fork is None else [])
    expected = folder / "source.json"
    for start, clip, total in blocks(folder / "code_video.mp4", args.chunk):
        if expected.exists() and total != json.loads(expected.read_text())["frames"]:
            raise ValueError("Wrong reference length")
        if fork is not None and fork >= total:
            raise ValueError("Intervention outside the video")
        if shutil.disk_usage(root).free < 3 * 1024**3:
            raise RuntimeError("Less than 3 GiB free")
        info = dict(case=key, lane=lane, committed=start, frames=total, current_start=start,
                    updated=time.time(), state="running")
        record(root / "progress.json", info)
        directory = model.folder / f"{start:05d}"
        shared = fork is not None and start < fork
        if shared:
            share(parent, directory)
            for i in range(-start % cfg["stride"], len(clip), cfg["stride"]):
                samples[start + i] = thumbnail(clip[i])
        elif start == fork:
            choice = retrieve(samples, start, clip, args.min_age * FPS)
            indices = [choice["index"], start - 1]
            history = np.stack([history_frame(pieces, indices[0]), history[-1]])
            record(root / "retrieval.json", choice)
        task = "rgb" if lane == "rgb" else "seg"
        chunk = Chunk(start, clip, history, text, args.seed + start, task)
        if candidates:
            candidates = match_prefix(candidates, chunk, indices)
            if directory.is_symlink():
                targets = [(p / "chunks" / directory.name).resolve() for p in candidates]
                if directory.resolve() not in targets:
                    raise ValueError(f"Unverified prefix: {directory}")
                shared = True
            elif directory.exists():
                candidates = []
            elif candidates:
                share(candidates[0], directory)
                shared = True
        output, row = commit(model, chunk, indices, shared=shared)
        if shared:
            row = dict(row, reused_from=str(directory.resolve().relative_to(args.output.resolve()
                       if fork is None else args.fork_from.resolve())))
        pieces.append((directory, row))
        end = row["end"]
        history = (output[-2:].copy() if len(output) >= 2
                   else np.stack([history[-1], output[-1]]))
        indices = [end - 2, end - 1]
        print(f"{key} {lane} committed {end}/{total} ({row['seconds']:.1f}s)", flush=True)
        info.update(committed=end, updated=time.time(), state="encoding" if end == total else "running")
        record(root / "progress.json", info)
    encode(root / f"{lane}.mp4", pieces)
    record(root / "trace.json", [row for _, row in pieces])
    info.update(state="complete", updated=time.time(), seconds=sum(row["seconds"] for _, row in pieces),
                new_block_seconds=sum(row["seconds"] for _, row in pieces if "reused_from" not in row))
    record(root / "progress.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lane", choices=["rgb", "seg_a", "seg_b"], default="rgb")
    parser.add_argument("--endpoint", default=os.environ.get("UBB_H3", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--chunk", type=int, default=120)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--fork-from", type=Path, help="Completed recent_2 output root")
    parser.add_argument("--fork-at", type=int, help="First frame of the block to intervene on")
    parser.add_argument("--min-age", type=int, default=60, help="Minimum age in seconds at the query frame")
    parser.add_argument("--reuse-prefix", action="store_true",
                        help="Share fully matching prefix blocks from completed same-lane baselines")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
