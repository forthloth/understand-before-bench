"""Rendition orchestration. Never share session state between RGB and either mask."""
import hashlib
import importlib
import json
from time import perf_counter

import numpy as np

from .data import FILES, identifier, load
from .media import dump, read_video, write_video
from .report import report
from .stream import rollout

MASK_PROMPT = ("Generate flat segmentation of only the visible pixels of the objects "
               "labelled in the picture. Keep each object's original label color "
               "throughout, including after occlusion. Everything else is solid black. "
               "No texture, outlines, shadows or text.")


def palette_for(case, lane):
    palette = case.palette.copy()
    if lane == "seg_b":
        palette[1:] = np.roll(palette[1:], 1, axis=0)
    return palette


def make_model(args, path):
    if args.model in ("eden", "mundo"):
        from .worker import Worker
        return Worker(args.model, path, args.weights, args.steps)
    if args.model == "h3":
        from .h3 import H3
        return H3(args.endpoint, path, args.steps)
    if args.model == "flow":
        from .flow import Flow
        return Flow()
    module, factory = args.model.split(":")
    return getattr(importlib.import_module(module), factory)(weights=args.weights)


def input_hashes(data, key):
    paths = [data / "Cases" / key / name for name in FILES]
    labels = data / "labels" / f"{key}.npz"
    if labels.exists():
        paths.append(labels)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run_case(args, key, seed, folder):
    native = args.model in ("h3", "eden", "mundo")
    size = (864, 480) if native or args.full else (432, 240)
    case = load(args.data, key, size, args.frames)
    lanes = ["rgb"]
    if case.ids is not None and not args.rgb_only:
        lanes.append("seg_a")
        if len(case.names) >= 2:
            lanes.append("seg_b")
    updates = {}
    if args.updates:
        updates = {int(t): s for t, s in json.loads(args.updates.read_text()).items()}
    initial = (case.appearance[None] if not args.history_video else
               read_video(args.history_video, size)[-args.history:])
    folder.mkdir(parents=True)
    config = dict(case=key, seed=seed, model=args.model, size=size, fps=24, frames=len(case.reference),
                  chunk=args.chunk, history=args.history, lanes=lanes, updates=updates,
                  inputs=input_hashes(args.data, key), threshold=args.threshold,
                  history_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                  steps=args.steps if native else None)
    dump(folder / "config.json", config)
    for lane in lanes:
        print(f"{key} seed={seed} {lane}", flush=True)
        if lane == "rgb":
            context, prompt, changes, task = initial, case.prompt, updates, "rgb"
        else:
            context = palette_for(case, lane)[case.ids[0]][None]
            prompt, changes, task = MASK_PROMPT, {}, "seg"
        model = make_model(args, folder / lane)
        frames, trace = rollout(model, case.reference, context, prompt, task, seed,
                                args.chunk, args.history, changes)
        dump(folder / f"{lane}.json", trace)
        write_video(folder / f"{lane}.mp4", frames)
        # Keep the exact mask colors for rescoring. Preview encodes can perturb small objects.
        if task == "seg":
            np.save(folder / f"{lane}.npy", frames)
        print(f"  {len(frames)} frames, {sum(x['seconds'] for x in trace):.2f}s", flush=True)
        del model, frames
    return evaluate(args.data, folder)


def evaluate(data, folder):
    from .metrics import score
    config = json.loads((folder / "config.json").read_text())
    if config["inputs"] != input_hashes(data, config["case"]):
        raise ValueError(f"Dataset changed since generation: {folder}")
    case = load(data, config["case"], tuple(config["size"]), config["frames"])
    before = perf_counter()
    result = score(case, config, folder)
    result["evaluation_s"] = perf_counter() - before
    dump(folder / "scores.json", result)
    write_video(folder / "reference.mp4", case.reference)
    if case.ids is not None:
        write_video(folder / "gt.mp4", case.palette[case.ids])
    return result


def run(args):
    keys = [identifier(k) for k in args.case]
    if keys == ["all"]:
        keys = sorted(identifier(p.name) for p in (args.data / "Cases").iterdir() if p.is_dir())
    if not keys or len(set(keys)) != len(keys) or len(set(args.seed)) != len(args.seed):
        raise ValueError("Specify unique cases and seeds")
    if min(args.chunk, args.history, args.steps) < 1 or (args.frames is not None and args.frames < 2):
        raise ValueError("Check chunk, history, steps and frame limit")
    if args.threshold < 0:
        raise ValueError("Negative label distance")
    if (args.history_video or args.updates) and len(keys) > 1:
        raise ValueError("Use one case per custom history or text schedule")
    folder = args.output / identifier(args.name)
    folder.mkdir(parents=True, exist_ok=False)
    for key in keys:
        for seed in args.seed:
            run_case(args, key, seed, folder / key / str(seed))
            report(folder)
    print(folder / "index.html")
