"""Pass released arrays to a model's own Python / CUDA environment."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .media import dump


class Worker:
    def __init__(self, name, folder, weights, steps):
        if name not in ("eden", "mundo"):
            raise ValueError("Unknown worker")
        self.name = name
        self.folder = folder.resolve()
        self.weights = str(weights.resolve())
        self.steps = steps

    def generate(self, chunk):
        root = self.folder / f"{chunk.start:05d}"
        root.mkdir(parents=True)
        request = dict(model=self.name, start=chunk.start, seed=chunk.seed,
                       fps=chunk.fps, text=chunk.text, task=chunk.task,
                       weights=self.weights, steps=self.steps)
        dump(root / "request.json", request)
        for key in ("reference", "history"):
            np.save(root / f"{key}.npy", getattr(chunk, key), allow_pickle=False)
        prefix = f"UBB_{self.name.upper()}_"
        interpreter = os.environ.get(prefix + "PYTHON", sys.executable)
        env = os.environ.copy()
        if prefix + "PYTHONPATH" in env:
            env["PYTHONPATH"] = env[prefix + "PYTHONPATH"]
        script = Path(__file__).with_name(f"{self.name}.py")
        print(f"  {self.name} frame {chunk.start}, {len(chunk.reference)} frames", flush=True)
        subprocess.run([interpreter, "-u", str(script), str(root)], env=env, check=True)
        return np.load(root / "output.npy", allow_pickle=False)
