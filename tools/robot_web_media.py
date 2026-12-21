"""Export seekable, display-only copies of the actual reference and ID planes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from tools.long_robots import GAPS, events, ffmpeg
from tools.score_long_robots import masks


def export(data, output, event):
    key = event["case"]
    source = data / "Cases" / key
    if json.loads((source / "events.json").read_text()) != event:
        raise ValueError(f"Unexpected metadata for {key}")
    dest = output / key
    dest.mkdir(parents=True, exist_ok=True)
    appearance = output / "appearance.png"
    if not appearance.exists():
        shutil.copyfile(source / "reference.png", appearance)
    if appearance.read_bytes() != (source / "reference.png").read_bytes():
        raise ValueError(f"Different initial appearance: {key}")
    width, height, fps = (event[k] for k in ("width", "height", "fps"))
    labels = data / "labels" / (key + ".npz")
    lut = np.zeros((256, 1, 3), np.uint8)
    with np.load(labels) as archive:
        lut[:3, 0] = archive["palette"]
    if lut[:3, 0].tolist() != event["palette"]:
        raise ValueError(f"Incorrect palette: {key}")
    for lane in ("reference", "gt"):
        path = dest / (lane + ".mp4")
        temp = path.with_suffix(".part.mp4")
        feed = lane == "gt"
        source_args = (["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                        "-r", str(fps), "-i", "pipe:0"] if feed else
                       ["-threads", "2", "-i", str(source / "code_video.mp4")])
        cmd = [ffmpeg(), "-v", "error", "-nostdin", "-y", *source_args, "-an", "-c:v",
               "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "3", "-g",
               str(fps), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE if feed else None) as proc:
            if feed:
                for plane in masks(labels, event):
                    proc.stdin.write(cv2.applyColorMap(plane, lut))
        if proc.returncode:
            raise RuntimeError(f"Video export failed: {path}")
        cap = cv2.VideoCapture(str(temp))
        try:
            if (cap.get(cv2.CAP_PROP_FRAME_COUNT) != event["frames"]
                    or cap.get(cv2.CAP_PROP_FPS) != fps):
                raise ValueError(f"Invalid timing for {path}")
        finally:
            cap.release()
        temp.replace(path)
    print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for gap in reversed(GAPS):
        for route in ("straight", "cross"):
            export(args.data, args.output, events(gap, route))
