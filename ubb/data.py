"""CodeVideoBench Cases plus optional program-rendered annotations."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
from urllib.parse import quote

import cv2
import numpy as np

from .media import read_video

REVISION = "dc00c44a3b8719b0b94ef92c34d738aa6d5dea83"
REPO = "code-video-model/CodeVideoBench"
ROBOT = "robotics_simulation_01_a"
FILES = ("prompt.txt", "reference.png", "code_video.mp4")


def identifier(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid identifier: {name!r}")
    return name


def fetch(root, case):
    """Only fetch media/text, never run downloaded scene programs."""
    with urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true",
                 timeout=60) as response:
        tree = {row["path"]: row for row in json.load(response)}
    ids = sorted(p.split("/")[1] for p in tree if p.startswith("Cases/") and
                 p.endswith("/code_video.mp4")) if case == "all" else [case]
    for key in ids:
        for name in FILES:
            rel = f"Cases/{identifier(key)}/{name}"
            row, target = tree[rel], root / rel
            if target.exists():
                buf = target.read_bytes()
            else:
                url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(rel)}"
                with urlopen(url, timeout=120) as response:
                    buf = response.read()
            if "lfs" in row:
                valid = hashlib.sha256(buf).hexdigest() == row["lfs"]["oid"]
            else:
                valid = hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest() == row["oid"]
            if not valid or len(buf) != row["size"]:
                raise ValueError(f"Snapshot mismatch: {rel}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(buf)
        print(key, flush=True)


def import_dense(folder: Path, root: Path):
    """Import existing renderer output. R is visible object ID, G is linear depth."""
    meta = json.loads((folder / "render.json").read_text())
    key = identifier(meta["id"])
    frames = []
    for idx, (_, expected) in enumerate(meta["frames"]):
        path = folder / f"id_z{idx}.png"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid frame hash: {path}")
        frames.append(cv2.imread(str(path))[:, :, 2])
    dest = root / "labels"
    dest.mkdir(parents=True, exist_ok=True)
    palette = [list(bytes.fromhex(rgb)) for rgb in meta["palette"]]
    np.savez_compressed(dest / f"{key}.npz", ids=np.stack(frames),
                        palette=np.uint8(palette), names=meta["names"])
    print(key, len(frames))


@dataclass
class Case:
    key: str
    reference: np.ndarray
    appearance: np.ndarray
    prompt: str
    ids: np.ndarray | None = None
    palette: np.ndarray | None = None
    names: tuple = ()


def load(root, key, size, limit=None):
    folder = root / "Cases" / identifier(key)
    image = cv2.imread(str(folder / "reference.png"))
    prompt = (folder / "prompt.txt").read_text().strip()
    if image is None or not prompt:
        raise ValueError(f"{key}: missing image or text")
    video = read_video(folder / "code_video.mp4", size, limit=limit)
    case = Case(key, video, cv2.resize(image, size)[:, :, ::-1].copy(), prompt)
    labels = root / "labels" / f"{key}.npz"
    if labels.exists():
        with np.load(labels, allow_pickle=False) as z:
            ids, colors = z["ids"][:limit], z["palette"]
            case.names = tuple(z["names"].tolist())
        if (len(ids) != len(video) or ids.ndim != 3 or ids.dtype != np.uint8 or
                colors.dtype != np.uint8 or colors.shape != (len(case.names) + 1, 3) or
                len(colors) < 2 or len(colors) != len(np.unique(colors, axis=0)) or
                ids.max() >= len(colors) or colors[0].any()):
            raise ValueError(f"{labels}: check frame count, IDs and palette")
        case.ids = np.stack([cv2.resize(x, size, interpolation=cv2.INTER_NEAREST_EXACT) for x in ids])
        case.palette = colors
    return case
