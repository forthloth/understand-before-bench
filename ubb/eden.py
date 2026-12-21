"""Run one released block in the EdenLive 5B environment, without UBB dependencies."""
import json
import os
from pathlib import Path
import sys

import numpy as np


def timeline(frames, start):
    """Wan decodes 1 + 4n frames. Only the first block emits its condition frame."""
    if frames < 1 or start < 0:
        raise ValueError("Invalid block length or start")
    skip = int(start != 0)
    native = 1 + 4 * max(1, (frames + skip + 2) // 4)
    # Proxy-DINO samples every fourth frame. Pad using only this block's endpoints.
    proxy = np.clip(np.arange(0, native, 4) - skip, 0, frames - 1)
    return native, proxy, slice(skip, frames + skip)


def generate(req, reference, history):
    import torch
    import yaml
    import edenlive
    from edenlive.core.factory import build_model_adapter, build_runtime_plugins
    from edenlive.core.types import ConditionBundle, ModalityPayload, RuntimeContext
    from edenlive.inference.engine import InferenceEngine
    from edenlive.inference.request import GenerationRequest
    from edenlive.runtime.precision import attach_runtime_precision

    if req["steps"] != 4 or req["fps"] != 24:
        raise ValueError("EdenLive 5B few-step requires the four-step, 24 fps profile")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU to the worker using CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    torch.manual_seed(req["seed"])
    default = Path(edenlive.__file__).parent / "configs/wan22_5b_720p_few_step.yaml"
    config = yaml.safe_load(Path(os.environ.get("UBB_EDEN_CONFIG", default)).read_text())
    root = Path(os.environ.get("UBB_EDEN_WEIGHTS", Path(req["weights"]) / "EdenLive"))
    config["model"]["pretrained_dir"] = str(root.resolve(strict=True))
    native, indices, keep = timeline(len(reference), req["start"])
    _, height, width, _ = reference.shape
    params = config["inference"]
    if (params["strategy"] != "chunk_causal" or params["num_inference_steps"] != 4
            or not params["pack_first_frame"] or not params["use_image_condition"]
            or config["model"]["proxy_dino"]["video_context_time_axis"] != "latent"):
        raise ValueError("Expected EdenLive 5B few-step config with latent proxy and image condition")
    params.update(height=height, width=width, num_frames=native, fps=req["fps"], seed=req["seed"])

    runtime = RuntimeContext(device=torch.device("cuda", 0))
    runtime.extras["mode"] = "inference"
    attach_runtime_precision(runtime, compute_dtype=torch.bfloat16, param_dtype=torch.bfloat16)
    model = build_model_adapter(config)
    plugins = build_runtime_plugins(config)
    for plugin in plugins:
        runtime = plugin.attach(model, runtime)
    model.load_components(runtime)
    order = {"torch_compile": 0, "sequence_parallel": 1, "fsdp2": 2}
    for plugin in sorted(plugins, key=lambda p: order.get(p.name, 1)):
        plugin.prepare_model(model, runtime)

    image = torch.from_numpy(history[-1:]).permute(0, 3, 1, 2).float() / 127.5 - 1
    proxy = torch.from_numpy(reference[indices]).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    conditions = ConditionBundle(items={
        "text": ModalityPayload("text", [req["text"]]),
        "image": ModalityPayload("image", image.contiguous()),
        "video_context": ModalityPayload("video_context", proxy.contiguous(), metadata={
            "num_frames": native, "fps": req["fps"], "value_range": "-1,1",
        }),
    })
    engine = InferenceEngine(model, runtime_context=runtime, config=params)
    request = GenerationRequest(conditions=conditions, strategy=params["strategy"],
                                outputs=("video",), params=params)
    with torch.no_grad():
        decoded = engine.generate(request).outputs.items["video"].data
        if tuple(decoded.shape) != (1, 3, native, height, width):
            raise ValueError(f"Unexpected EdenLive decoder shape: {decoded.shape}")
        pixels = decoded[0, :, keep].permute(1, 2, 3, 0).float()
        if not torch.isfinite(pixels).all().item():
            raise ValueError("Non-finite EdenLive output")
        return ((pixels + 1) * 127.5).clamp_(0, 255).round_().byte().cpu().numpy()


def main(folder):
    req = json.loads((folder / "request.json").read_text())
    reference = np.load(folder / "reference.npy", allow_pickle=False)
    history = np.load(folder / "history.npy", allow_pickle=False)
    for array in (reference, history):
        if array.ndim != 4 or array.shape[1:] != (480, 864, 3) or array.dtype != np.uint8 or not len(array):
            raise ValueError("Expected nonempty uint8 RGB [T,480,864,3]")
    result = generate(req, reference, history)
    np.save(folder / "output.npy", result, allow_pickle=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
