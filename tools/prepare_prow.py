"""Prepare PROWBench's first-person urban park white proxy for UBB.

Run `python tools/prepare_prow.py --data /path/to/data`. The long-video
release provides no RGB appearance anchor. Use the decoded proxy first frame
and a fixed neutral prompt. Keep the official timed text outside Cases.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2


REVISION = "b2475c4dd7134f3fb0493576a90d279391b6ea57"
URL = (f"https://huggingface.co/datasets/AlayaLab/PROWBench/resolve/{REVISION}/"
       "episodes/long_video/urban-park-revisit/")
WHITE = "views/first-person/white/"
SOURCES = {
    WHITE + "video.mp4": "7d9521841f7cf762e17a1cbf1d540bf70958b8aa904661749e1f047153661d1d",
    WHITE + "sample.json": "4ae2eafb6fbe46cd2169786126a59a9ebfe9900675a1043254a9722375e18591",
    WHITE + "prompts.c2r.json": "d75c565e88cccd48567aeb263239b2c44a92db15c4ebfc41e99c7754df7bf1ca",
    "manifest.json": "56f7f6c6419a16657832bef0c7313afcb552ba97a3278d26b43a9bbc0387a5eb",
}
PROMPT = ("Render natural colors and realistic materials under neutral lighting. "
          "Follow the visible geometry, camera motion and object motion of the reference. "
          "Keep appearances consistent.")


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCES.items():
        dest = folder / Path(name).name
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urlopen(URL + name, timeout=90) as response:
                data = response.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {name}")
        if not dest.exists():
            dest.write_bytes(data)


def convert(source, dest):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # At output time i/24 take source frame floor(30*i/24). Dropping the fifth
    # of each five avoids interpolation and never samples beyond this timestamp.
    subprocess.run([
        ffmpeg, "-nostdin", "-loglevel", "error", "-xerror",
        "-i", str(source), "-map", "0:v:0", "-an",
        "-vf", "select='lt(mod(n,5),4)',settb=1/24,setpts=N", "-r", "24",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-threads", "3",
        "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest),
    ], check=True)


def first_frame(path, expected_frames=720, size=(1280, 720)):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, first = cap.read()
        if not ok or first.shape[1::-1] != size or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > .001:
            raise ValueError(f"Invalid size or frame rate: {path}")
        count = 1
        while cap.grab():
            count += 1
        if count != expected_frames:
            raise ValueError(f"Decoded {count} frames, expected {expected_frames}")
        return first
    finally:
        cap.release()


def prepare(root):
    provenance = root / "provenance" / "prow_park"
    case = root / "Cases" / "prow_park"
    fetch(provenance)
    case.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        video = stage / "code_video.mp4"
        convert(provenance / "video.mp4", video)
        if not cv2.imwrite(str(stage / "reference.png"), first_frame(video)):
            raise OSError("Failed to save first frame")
        (stage / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()}
        if case.exists():
            if any(not (case / name).is_file() or hashlib.sha256((case / name).read_bytes()).hexdigest() != digest
                   for name, digest in inputs.items()):
                raise FileExistsError(f"Different inputs already exist at {case}")
        else:
            stage.rename(case)
    metadata = {
        "source": URL, "revision": REVISION, "source_sha256": SOURCES, "inputs_sha256": inputs,
        "fps": 24, "frames": 720, "duration_s": 30, "source_frame": "floor(30 * i / 24)",
        "reference": "First frame of the neutral white proxy. No official RGB photo is provided.",
        "prompt": "Fixed appearance and motion instructions without location, times or future events.",
        "excluded": "Official timed prompts, episode metadata and future frames are not prompt inputs.",
    }
    (provenance / "import.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="UBB data root (parent of Cases)")
    print(prepare(parser.parse_args().data))
