"""All arrays in the model interface are uint8 RGB, time first."""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def dump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_video(path, size=None, *, fps=24, limit=None):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise ValueError(f"{path}: expected a readable {fps} fps video")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while limit is None or len(frames) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames or len(frames) != (limit or count):
        raise ValueError(f"{path}: decoded {len(frames)} frames, expected {limit or count}")
    return np.stack(frames)


def write_video(path, frames, fps=24, *, silence=False):
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames.shape[1:3]
    cmd = [exe, "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    if silence:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
