"""One session per rendition. Only released conditioning reaches generate()."""
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Chunk:
    start: int
    reference: np.ndarray
    history: np.ndarray
    text: str
    seed: int
    task: str
    fps: int = 24


class Model(Protocol):
    def generate(self, chunk: Chunk) -> np.ndarray:
        """Return exactly T new RGB frames for T reference frames, in playback order."""
        ...


def rollout(model: Model, reference, initial, text, task, seed, chunk_size, history_size,
            updates=None):
    if min(chunk_size, history_size, len(reference), len(initial)) < 1:
        raise ValueError("Need positive chunk, history, reference and initial lengths")
    if initial.shape[1:] != reference.shape[1:]:
        raise ValueError("History and reference dimensions must match")
    updates = updates or {}
    if any(not (0 <= t < len(reference)) or not s.strip() for t, s in updates.items()):
        raise ValueError("Invalid text update or timestamp")

    history = initial[-history_size:].copy()
    output = np.empty_like(reference)
    trace = []
    start = 0
    ready = 0.0
    while start < len(reference):
        text = updates.get(start, text)
        end = min(start + chunk_size, len(reference), *(t for t in updates if t > start))
        # Copies prevent a plugin from retrieving future frames via ndarray.base
        # or modifying pixels that have already been committed.
        chunk = Chunk(start, reference[start:end].copy(), history.copy(), text, seed + start, task)
        before = perf_counter()
        frames = model.generate(chunk)
        elapsed = perf_counter() - before
        if not isinstance(frames, np.ndarray) or frames.shape != output[start:end].shape or frames.dtype != np.uint8:
            raise ValueError(f"Bad model output at {start}, expected uint8 {output[start:end].shape}")
        output[start:end] = frames
        # Simulate a serial consumer paced by the source clock. No sleeping in benchmarks.
        ready = max(ready, (end - 1) / chunk.fps) + elapsed
        trace.append(dict(start=start, end=end, history=len(history), seed=chunk.seed,
                          text=text, seconds=elapsed, ready_s=ready,
                          age_ms=[1000 * (ready - i / chunk.fps) for i in range(start, end)]))
        history = np.concatenate([history, output[start:end]])[-history_size:].copy()
        start = end
    return output, trace
