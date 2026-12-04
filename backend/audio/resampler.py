"""Audio resampling utilities (48 kHz <-> 16 kHz) with zero-click polyphase filtering."""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def downsample_48k_to_16k(samples_48k: np.ndarray) -> np.ndarray:
    """Exact 3:1 anti-aliased polyphase decimation (960 samples -> 320 samples = 20ms @ 16kHz)."""
    if samples_48k.size == 0:
        return np.zeros(0, dtype=np.float32)
    return resample_poly(samples_48k, up=1, down=3).astype(np.float32)
