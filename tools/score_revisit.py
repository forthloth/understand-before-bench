"""CPU diagnostics for one WorldRender Cross-View generated-history rollout.

Protocol and reference implementation: TencentARC/WorldRender, benchmark/
at e710c8c5c13506b9346e0d08f4d90820129ad3e0. No eval input is used by generation.
"""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np


WIDTH, HEIGHT, PATCH = 1344, 768, 14


def geometry(path, endpoints):
    """Reject filtered, misordered or incorrectly quantized geometric support."""
    with np.load(path, allow_pickle=False) as z:
        pairs = z["patch_pairs"]
        xy = z["history_xy"], z["revisit_xy"]
        indices = z["sample_indices"]
        target = int(z["target_samples"])
    n = endpoints["support_count"]
    if (target != endpoints["target_samples"] or not endpoints["search"]["min_support"] <= n <= target
            or indices.shape != (n,) or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= target or len(np.unique(indices)) != n
            or any(x.shape != (n, 2) or not ((x >= 0) & (x < [WIDTH, HEIGHT])).all() for x in xy)):
        raise ValueError("Incomplete or invalid Cross-View support")
    projected = np.unique(np.floor(np.column_stack(xy) / PATCH).astype(np.int64), axis=0)
    if (pairs.shape != (endpoints["patch_pair_count"], 4) or pairs.dtype.kind not in "iu"
            or not np.array_equal(pairs, projected)):
        raise ValueError("Patch pairs differ from the fixed geometric projection")
    return projected


def read_endpoints(video, indices, count):
    """Stream through the entire submission, retaining only the two selected frames."""
    capture = cv2.VideoCapture(str(video))
    frames = {}
    seen = 0
    previous = -np.inf
    size = None
    try:
        while capture.grab():
            current = (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if size is not None and size != current:
                raise ValueError("Changing video resolution")
            size = current
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
            if not np.isfinite(timestamp) or timestamp <= previous:
                raise ValueError("Expected strictly increasing video timestamps")
            previous = timestamp
            if seen in indices:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {seen}")
                frames[seen] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            seen += 1
    finally:
        capture.release()
    if seen != count or frames.keys() != set(indices):
        raise ValueError(f"Expected {count} decoded frames, found {seen}")
    return [frames[i] for i in indices]


def patch_rgb(image, xy):
    # Clip the last patch row to the 12 pixels visible on the 768-pixel canvas.
    x, y = (xy * PATCH).T
    right, bottom = x + PATCH, np.minimum(y + PATCH, HEIGHT)
    integral = cv2.integral(image, sdepth=cv2.CV_64F)
    total = integral[bottom, right] - integral[y, right] - integral[bottom, x] + integral[y, x]
    return total / (PATCH * (bottom - y)[:, None]) / 255


def color_diagnostic(history, revisit, pairs):
    """Compare mean RGB at exact pairs to the same patches under random reassignment."""
    a = patch_rgb(history, pairs[:, :2])
    b = patch_rgb(revisit, pairs[:, 2:])
    aligned = float(np.abs(a - b).mean())
    rng = np.random.default_rng(123)
    shuffled = float(np.mean([np.abs(a - rng.permutation(b)).mean() for _ in range(64)]))
    spread = [float(x.std(axis=0).mean()) for x in (a, b)]
    return dict(aligned_mae=aligned, shuffled_mae=shuffled, shuffle_gain=shuffled - aligned,
                history_rgb_std=spread[0], revisit_rgb_std=spread[1],
                near_flat_support=min(spread) <= 1 / 255)


def directional(source, target, xy, uv):
    """Maximum cosine over valid target neighbors, averaged over all fixed pairs."""
    vectors = source[xy[:, 1], xy[:, 0]]
    padded = np.pad(target, ((1, 1), (1, 1), (0, 0)), mode="edge")
    best = np.full(len(xy), -np.inf, dtype=np.float32)
    for dy, dx in np.ndindex(3, 3):
        neighbor = padded[uv[:, 1] + dy, uv[:, 0] + dx]
        np.maximum(best, np.einsum("ij,ij->i", vectors, neighbor), out=best)
    return float(best.mean(dtype=np.float64))


def dino_features(model_path, frames):
    """Offline fallback when the optional upstream benchmark package is absent."""
    import torch
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(model_path, local_files_only=True).cpu().eval()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.inference_mode():
        for frame in frames:
            image = torch.from_numpy(frame).permute(2, 0, 1).float() / 255
            inputs = torch.nn.functional.pad(((image - mean) / std)[None],
                                             (0, 0, 0, -HEIGHT % PATCH), mode="replicate")
            tokens = model(pixel_values=inputs).last_hidden_state[0, 1:]
            features = torch.nn.functional.normalize(tokens, dim=-1)
            yield features.reshape(inputs.shape[-2] // PATCH, WIDTH // PATCH, -1).numpy()


def score_dino(model_path, raw, pairs):
    config = json.loads((model_path / "config.json").read_text())
    if config["model_type"] != "dinov2" or config["patch_size"] != PATCH:
        raise ValueError("Expected a local DINOv2 checkpoint with 14 px patches")
    try:
        from worldrender_bench.feature_metrics import DinoFeatures, bidirectional_dino
    except ModuleNotFoundError as error:
        if error.name != "worldrender_bench":
            raise
        from PIL import Image

        # Match upstream PIL bilinear scaling for the feature inputs.
        frames = [np.array(Image.fromarray(f).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
                  for f in raw]
        h, r = dino_features(model_path, frames)
        a, b = pairs[:, :2], pairs[:, 2:]
        forward, backward = directional(h, r, a, b), directional(r, h, b, a)
        result = dict(dino_forward=forward, dino_backward=backward,
                      dino_bidirectional=(forward + backward) / 2)
        implementation = "compatible"
    else:
        extract = DinoFeatures(str(model_path), "cpu")
        result = bidirectional_dino(extract(raw[0]), extract(raw[1]), pairs)
        implementation = "worldrender_bench"
    return dict(implementation=implementation, checkpoint=model_path.name,
                reference_backbone="facebook/dinov2-large@47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                hidden_size=config["hidden_size"], **result)


def score(data, case, video, dino_model=None):
    if not re.fullmatch(r"cv_[0-9]{3}", case):
        raise ValueError("Expected Cross-View case ID such as cv_024")
    root = data / "cross_view"
    meta = json.loads((root / "cases" / case / "case.json").read_text())
    private = root / "eval" / case
    ep = json.loads((private / "endpoints.json").read_text())
    h, r = ep["history_local_frame"], ep["revisit_local_frame"]
    count, start = meta["frames"], meta["crop_start"]
    first, last = meta["clean_span"]
    stride = ep["search"]["endpoint_stride_frames"]
    gap = (r - h) / 24
    absence = gap - 2 * ep["search"]["delta_s"]
    if (meta["case_id"] != case or meta["fps"] != 24 or count != meta["crop_stop"] - start
            or not 0 <= first <= start < meta["crop_stop"] <= last + 1
            or stride < 1 or any((f + start - first) % stride for f in (h, r))
            or not 0 < h < r < count - 1 or absence < 7
            or meta["tier"] != int(absence >= 15) + int(absence >= 30)
            or (ep["history_frame"], ep["revisit_frame"]) != (h + start, r + start)):
        raise ValueError("Cross-View endpoint binding differs from the case timeline")
    pairs = geometry(private / "correspondences.npz", ep)
    raw = read_endpoints(video, (h, r), count)
    history, revisit = (cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) for f in raw)
    result = dict(case_id=case, frames=count, tier=meta["tier"], history_local_frame=h,
                  revisit_local_frame=r, endpoint_gap_s=gap, surface_absence_s=absence,
                  support_count=ep["support_count"], patch_pair_count=len(pairs),
                  comparison="generated_history_vs_generated_revisit", official_submission=False,
                  color_protocol="Non-official RGB [0,1], 64 permutations, seed 123, flat threshold 1/255",
                  color_diagnostic=color_diagnostic(history, revisit, pairs))
    if dino_model:
        result["dino"] = score_dino(dino_model.resolve(strict=True), raw, pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dino-model", type=Path, help="Local DINOv2 directory. Official backbone is Large.")
    args = parser.parse_args()
    report = score(args.data, args.case, args.video, args.dino_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
