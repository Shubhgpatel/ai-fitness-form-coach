"""Joint angle math + per-joint smoothing. SRS F-02 / FR-02.1 - FR-02.3."""

from collections import deque

import numpy as np


def calculate_angle(a, b, c) -> float:
    """Angle (degrees) at vertex B formed by rays BA and BC.

    Uses dot product. Returns NaN if either ray has zero length.
    Inputs are 2D or 3D points (array-like with len 2 or 3).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-9 or norm_bc < 1e-9:
        return float("nan")
    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


class AngleSmoother:
    """Per-key rolling-average smoother to reduce frame-to-frame jitter."""

    def __init__(self, window: int = 5):
        self.window = max(1, int(window))
        self._buffers = {}

    def update(self, key: str, value: float) -> float:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            buf = self._buffers.get(key)
            return float(np.mean(buf)) if buf else float("nan")
        buf = self._buffers.setdefault(key, deque(maxlen=self.window))
        buf.append(value)
        return float(np.mean(buf))

    def reset(self) -> None:
        self._buffers.clear()
