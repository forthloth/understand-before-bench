"""Isolated single-GPU Mundo worker. Run with the upstream interpreter and a request directory."""
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def prepare(root):
    request = json.loads((root / "request.json").read_text())
    ref, history = (np.load(root / name, allow_pickle=False)
                    for name in ("reference.npy", "history.npy"))
    if request["fps"] != 24 or request["task"] not in {"rgb", "seg"} or request["steps"] < 1:
        raise ValueError("Expected a 24 fps rgb or seg request with positive steps")
    for frames in (ref, history):
        if frames.shape[1:] != (480, 864, 3) or frames.dtype != np.uint8 or len(frames) == 0:
            raise ValueError("Expected nonempty uint8 RGB frames [T,480,864,3]")
    if len(history) > 12:
        raise ValueError("Mundo supports up to 12 context views")
    pad = (5 - len(ref)) % 17
    proxy = np.concatenate([ref, np.repeat(ref[-1:], pad, axis=0)])
    return request, proxy, history, len(ref)


def encode(root, request, proxy, history, weights, vae, device):
    import torch
    from mundo.render import conditions
    from mundo.render.prompt import system_prompt

    # Only this subprocess sees the chunk-specific geometry. Supply raw RGB to
    # the upstream encoder without a lossy video round trip.
    conditions.CHUNK, conditions.H, conditions.W = proxy.shape[:3]
    inputs = {"reference.npy": torch.from_numpy(proxy)}
    contexts = []
    for i, picture in enumerate(history, 1):
        contexts.append(f"history_{i}")
        inputs[contexts[-1]] = torch.from_numpy(picture[None])
    conditions.read = lambda ref: inputs[ref.path.name]
    names = ", ".join(f"<Picture {i}>" for i in range(1, len(history) + 1))
    role = "previous frames in chronological order" if request["start"] else "initial appearance"
    prompt = (f"Use {names} as {role}. Follow the motion, camera and timing of <Video 1>. "
              + request["text"])
    manifest = dict(proxy="reference.npy", contexts=contexts, references=[],
                    prompt=prompt, system_prompt=system_prompt())
    (root / "chunk.json").write_text(json.dumps(manifest, indent=2))
    encoder = conditions.ConditionEncoder(
        weights / "H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
        weights / "processor", vae, device=device)
    condition = encoder.encode(root)
    if condition["roles"] != ["proxy"] + ["context"] * len(history):
        raise RuntimeError("Missing Mundo conditions")
    return condition


def transformer(weights, device):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from mundo.render import weights as adapter
    from mundo.render.h3.model import MiniMaxH3Model, parse_h3_transformer_config

    base = weights / "H3/diffusion_models/minimax_h3_ref2va_bf16.safetensors"
    lora = weights / "Mundo/mundo_lora.safetensors"
    with safe_open(str(base), "pt") as handle:
        config = parse_h3_transformer_config(handle.metadata())
    model = MiniMaxH3Model(config, attn_mode="torch", split_attn=False,
                           dtype=torch.bfloat16, device="meta")
    state = load_file(str(base), device=str(device))
    update = load_file(str(lora), device=str(device))
    count = sum(k.endswith(".lora_down.weight") for k in update)
    if not count:
        raise ValueError("Empty Mundo LoRA")
    adapter.merge_lora(state, update)
    model.reference_view_embedding = torch.nn.Parameter(update[adapter.EMBEDDING], requires_grad=False)
    state[adapter.EMBEDDING] = update[adapter.EMBEDDING]
    model.load_state_dict(state, strict=True, assign=True)
    model._execution_device = device
    # The upstream sampler normally uses precomputed projection tables.
    # With unsliced weights, match MiniMaxH3Model.forward's time embedding cast.
    model.time_embedder.register_forward_hook(lambda module, inputs, y: y.to(torch.bfloat16))
    print(f"Merged {count} Mundo LoRA updates", flush=True)
    return model.eval().requires_grad_(False), count


def denoise(condition, request, model, device):
    import torch
    from mundo.render import sampler
    from mundo.render.h3.sampling import augment_condition_latents, initialize_target_latents

    # Keep upstream attention tensor ordering, using PyTorch SDPA across GPU architectures.
    def attention(q, k, v):
        result = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return result.transpose(1, 2)

    sampler.flash_attn_func = attention
    layout = condition["layout"]
    target = layout.target_video
    video, audio = initialize_target_latents(
        video_shape=(1, 24, target.frames, target.height, target.width),
        audio_shape=(1, 32, 2, layout.target_audio_frames), seed=request["seed"],
        device=device, video_dtype=torch.float32, audio_dtype=torch.float32)
    visual, _ = augment_condition_latents(condition["visual"], (), seed=request["seed"],
                                         visual_clean=sampler.CLEAN, audio_clean=1.0, device=device)
    video, _ = sampler.sample(sampler.Chunk(model, condition, visual), video, audio, request["steps"])
    return video


def main(root):
    request, proxy, history, length = prepare(root)
    weights = Path(os.environ.get("UBB_MUNDO_WEIGHTS") or request["weights"])
    source = Path(os.environ["UBB_MUNDO_SRC"]).resolve()
    if not (source / "mundo/render/h3/model.py").is_file():
        raise ValueError("UBB_MUNDO_SRC must point to a complete Mundo checkout")
    sys.path.insert(0, str(source))
    import torch
    from mundo.render.h3.video_vae import load_video_vae

    device = torch.device("cuda:0")
    torch.manual_seed(request["seed"])
    vae = weights / "H3/vae/minimax_h3_video_vae_fp16.safetensors"
    times = {}
    tick = perf_counter()

    def finish(stage):
        nonlocal tick
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        times[stage] = perf_counter() - tick
        print(f"{stage} {times[stage]:.2f}s", flush=True)
        tick = perf_counter()

    with torch.no_grad():
        condition = encode(root, request, proxy, history, weights, vae, device)
        finish("encode")
        model, count = transformer(weights, device)
        finish("load_and_merge")
        latent = denoise(condition, request, model, device)
        del model, condition
        finish("denoise")
        decoder = load_video_vae(str(vae), device=device, dtype=torch.float16)
        video = decoder.decode(latent.half())[0, :, :length].permute(1, 2, 3, 0)
        if tuple(video.shape) != (length, *proxy.shape[1:]) or not torch.isfinite(video).all():
            raise ValueError("Mundo returned an invalid clip")
        rgb = ((video.float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        finish("decode")
    record = dict(seconds=times, lora_updates=count, input_frames=length,
                  padded_frames=len(proxy), history_frames=len(history),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (root / "mundo.json").write_text(json.dumps(record, indent=2))
    np.save(root / "output.npy", rgb)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
