"""Deterministic CPU baseline for testing the stream. Only recognizes 'grayscale'."""
import cv2
import numpy as np

from .stream import Chunk


class Flow:
    def __init__(self):
        self.previous = None

    def generate(self, chunk: Chunk) -> np.ndarray:
        if chunk.start == 0:
            self.previous = None
        mask = chunk.task == "seg"
        grayscale = "grayscale" in chunk.text.lower()
        frame = chunk.history[-1]
        height, width = frame.shape[:2]
        grid = np.indices((height, width), dtype=np.float32)[::-1].transpose(1, 2, 0)
        output = np.empty_like(chunk.reference)
        for i, reference in enumerate(chunk.reference):
            gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
            if self.previous is not None:
                # Map each current pixel back into the last committed rendition.
                flow = cv2.calcOpticalFlowFarneback(gray, self.previous, None, .5, 3, 17, 3, 5, 1.2, 0)
                frame = cv2.remap(frame, grid + flow, None,
                                  cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)
            self.previous = gray
            if not mask:
                frame = cv2.addWeighted(frame, .75, reference, .25, 0)
                if grayscale:
                    frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            output[i] = frame
        return output
