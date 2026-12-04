from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import STATE_NAMES


def create_session(path: Path, threads: int = 0) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FrontendRunner:
    def __init__(self, session: ort.InferenceSession):
        self.session = session

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        samples = np.ascontiguousarray(waveform, dtype=np.float32)
        return self.session.run(None, {"waveform": samples})[0][0]


class AudioRunner:
    def __init__(self, session: ort.InferenceSession):
        self.session = session

    def __call__(self, features: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(features[None], dtype=np.float32)
        return self.session.run(None, {"features": batch})[0][0]


class DecoderRunner:
    def __init__(self, session: ort.InferenceSession):
        self.session = session
        self.state_inputs = {i.name: i for i in session.get_inputs() if i.name in STATE_NAMES}

    def empty_state(self):
        return tuple(
            np.zeros(
                [0 if isinstance(d, str) else d for d in self.state_inputs[name].shape],
                dtype=np.float32,
            )
            for name in STATE_NAMES
        )

    def __call__(self, input_ids, audio_embeds, audio_mask, state):
        feeds = {
            "input_ids": np.ascontiguousarray(input_ids, dtype=np.int64),
            "audio_embeds": np.ascontiguousarray(audio_embeds, dtype=np.float32),
            "audio_mask": np.ascontiguousarray(audio_mask, dtype=bool),
        }
        feeds.update(zip(STATE_NAMES, state, strict=True))
        return tuple(self.session.run(None, feeds))
