"""SGLang MiniMax H3 Ref2VA with independent requests and committed picture history."""
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .media import dump, read_video, write_video
from .stream import Chunk


def aligned_reference(reference):
    """H3 accepts 4-15 seconds at 24 fps and emits 17k+5 frames."""
    n = len(reference)
    if not 1 <= n <= 360:
        raise ValueError("H3 requires a chunk of 1..360 frames")
    target = max(n, 96)
    aligned = target + (5 - target) % 17
    return np.pad(reference, ((0, aligned - n), (0, 0), (0, 0), (0, 0)), mode="edge")


class H3:
    def __init__(self, endpoint, folder, steps):
        self.url = endpoint.rstrip("/")
        self.folder = folder
        self.steps = steps
        self.model = self.call("/models")["data"][0]["id"]

    def call(self, path, payload=None, *, binary=False):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=180) as response:
                return response.read() if binary else json.load(response)
        except HTTPError as error:
            raise RuntimeError(error.read().decode(errors="replace")[:2000]) from error

    def generate(self, chunk: Chunk):
        root = self.folder.resolve() / f"{chunk.start:05d}"
        root.mkdir(parents=True)
        conditions = []
        for i, frame in enumerate(chunk.history, 1):
            path = root / f"history_{i}.png"
            if not cv2.imwrite(str(path), frame[:, :, ::-1]):
                raise IOError(path)
            conditions.append(dict(type="image", role="reference", uri=path.as_uri()))
        video = root / "condition.mp4"
        condition = aligned_reference(chunk.reference)
        write_video(video, condition, chunk.fps, silence=True)
        conditions.append(dict(type="video", role="reference", uri=video.as_uri(), start_time_seconds=0.0))
        hints = ", ".join(f"<Picture {i}>" for i in range(1, len(chunk.history) + 1))
        role = "initial appearance" if chunk.start == 0 else "previous frames in temporal order"
        prompt = (f"Use {hints} as {role}. Generate the next clip following <Video 1> "
                  f"exactly in motion, camera, framing and timing. {chunk.text}")
        n = len(chunk.reference)
        aligned = len(condition)
        payload = dict(model=self.model, task="ref2va", conditions=conditions,
                       target=dict(aspect_ratio="16:9", short_edge=480,
                                   duration_seconds=min(15, aligned / chunk.fps)),
                       prompt=prompt, seed=chunk.seed, num_inference_steps=self.steps,
                       enhance_prompt=False, quality="exact", reference_resize_mode="max",
                       num_outputs_per_prompt=1, flow_shift=12.0, audio_flow_shift=3.0)
        dump(root / "request.json", payload)
        job = self.call("/videos", payload)
        dump(root / "job.json", job)
        path = "/videos/" + job["id"]
        deadline = time.monotonic() + 3600
        while True:
            status = self.call(path)
            if status["status"] == "completed":
                break
            if status["status"] in ("failed", "cancelled", "canceled"):
                raise RuntimeError(status)
            if time.monotonic() >= deadline:
                raise TimeoutError(job["id"])
            time.sleep(1)
        dump(root / "status.json", status)
        result = root / "result.mp4"
        result.write_bytes(self.call(path + "/content", binary=True))
        frames = read_video(result)
        if len(frames) != aligned or frames.shape[1:] != chunk.reference.shape[1:]:
            raise ValueError(f"Unexpected H3 result: {frames.shape}, expected {aligned} frames at 864x480")
        return frames[:n]
