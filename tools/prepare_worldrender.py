"""Download versioned Cross-View proxy inputs and isolated eval metadata."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REPO = "abc235/WorldRender-bench"
REV = "0a6894a887da9458a5f3e92019b0f94d5a658306"
FILES = {
    "cases": ("case.json", "first_frame.png", "proxy_white.mp4", "captions.json"),
    "eval": ("endpoints.json", "correspondences.npz"),
}


def fetch(dest, case):
    if len(case) != 6 or not case.startswith("cv_") or not case[3:].isdigit():
        raise ValueError(case)
    for part, names in FILES.items():
        directory = f"cross_view/{part}/{case}"
        api = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{directory}"
        with urlopen(api, timeout=60) as response:
            tree = {x["path"]: x for x in json.load(response)}
        for name in names:
            rel = f"{directory}/{name}"
            entry, path = tree[rel], dest / rel
            if path.exists():
                data = path.read_bytes()
            else:
                with urlopen(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{rel}",
                             timeout=180) as response:
                    data = response.read()
            if "lfs" in entry:
                valid = hashlib.sha256(data).hexdigest() == entry["lfs"]["oid"]
            else:
                valid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == entry["oid"]
            if not valid or len(data) != entry["size"]:
                raise ValueError(f"Content mismatch in {rel}")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            print(rel, len(data), flush=True)
    # All clips get the same instruction. Source captions can give away return appearance.
    output = dest / "Cases" / case
    output.mkdir(parents=True, exist_ok=True)
    for source, name in [("proxy_white.mp4", "code_video.mp4"), ("first_frame.png", "reference.png")]:
        path = output / name
        target = Path("../../cross_view/cases") / case / source
        if not path.is_symlink():
            path.symlink_to(target)
        if path.readlink() != target:
            raise ValueError(f"Unexpected link for {path}")
    (output / "prompt.txt").write_text(
        "Render a realistic 3D environment. Preserve the same materials, colors, lighting "
        "and appearance of surfaces across camera motion and revisits. No cuts or text.\n")
    meta = json.loads((dest / "cross_view" / "cases" / case / "case.json").read_text())
    if meta["case_id"] != case or meta["fps"] != 24:
        raise ValueError(case)
    (output / "source.json").write_text(json.dumps(dict(repo=REPO, revision=REV, frames=meta["frames"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", nargs="+", default=["cv_024", "cv_045"])
    args = parser.parse_args()
    for key in args.case:
        fetch(args.data, key)
