import subprocess
from pathlib import Path

import numpy as np

from .config import MAX_BLOCK, SAMPLE_RATE
from .onnx_session import AudioRunner, DecoderRunner, FrontendRunner, create_session
from .packing import run_blocks, splice_audio
from .questions import QuestionPack

CHUNK_SAMPLES = 2560
WINDOW_FRAMES = 6000
MAX_TOKENS = 2048


def probabilities(task: str, count: int, choice, noul, score):
    if task == "noul":
        return float(1.0 / (1.0 + np.exp(-noul)))
    logits = (choice if task == "choice" else score)[:count].astype(np.float64)
    weights = np.exp(logits - logits.max())
    return (weights / weights.sum()).tolist()


class JevOnnxPipeline:
    def __init__(self, onnx_dir: Path, threads: int = 0):
        self.frontend = FrontendRunner(
            create_session(onnx_dir / "frontend" / "frontend.onnx", threads)
        )
        self.audio = AudioRunner(create_session(onnx_dir / "audio" / "audio.onnx", threads))
        self.decoder = DecoderRunner(create_session(onnx_dir / "decoder" / "decoder.onnx", threads))
        self.hidden_size = self.decoder.session.get_inputs()[1].shape[-1]

    def encode(self, waveform: np.ndarray) -> np.ndarray:
        features = self.frontend(waveform)
        return np.concatenate(
            [
                self.audio(features[start : start + WINDOW_FRAMES])
                for start in range(0, len(features), WINDOW_FRAMES)
            ]
        )

    def predict(self, waveform: np.ndarray, pack: QuestionPack):
        acoustic = self.encode(waveform)
        input_ids = np.array(
            [pack.single_prefix_ids + [0] * len(acoustic) + pack.single_suffix_ids]
        )
        if input_ids.shape[1] > MAX_TOKENS:
            raise ValueError("Audio is too long for the context; shorten the clip")
        embeds, mask = splice_audio(
            input_ids, [acoustic], [len(pack.single_prefix_ids)], [len(acoustic)], self.hidden_size
        )
        choice, noul, score, _ = run_blocks(
            self.decoder, input_ids, embeds, mask, self.decoder.empty_state(), MAX_BLOCK
        )
        return probabilities(pack.task, len(pack.labels), choice[0, -1], noul[0, -1], score[0, -1])

    def stream(self, pack: QuestionPack) -> "StreamingSession":
        return StreamingSession(self, pack)


class StreamingSession:
    def __init__(self, pipeline: JevOnnxPipeline, pack: QuestionPack):
        self.pipeline, self.pack = pipeline, pack
        prefix = np.array([pack.stream_prefix_ids])
        embeds, mask = splice_audio(prefix, [], [], [], pipeline.hidden_size)
        *_, self.state = run_blocks(
            pipeline.decoder, prefix, embeds, mask, pipeline.decoder.empty_state(), MAX_BLOCK
        )
        self.tokens = prefix.shape[1]
        self.buffer = np.zeros(0, dtype=np.float32)
        self.step_ids = np.array([[0, pack.stream_marker_id]])
        self.step_mask = np.array([[True, False]])

    def push(self, samples: np.ndarray) -> list:
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, dtype=np.float32)])
        results = []
        while self.buffer.size >= CHUNK_SAMPLES:
            chunk, self.buffer = self.buffer[:CHUNK_SAMPLES], self.buffer[CHUNK_SAMPLES:]
            results.append(self._decide(chunk))
        return results

    def finish(self) -> list:
        if not self.buffer.size:
            return []
        return self.push(np.zeros(CHUNK_SAMPLES - self.buffer.size, dtype=np.float32))

    def _decide(self, chunk: np.ndarray):
        if self.tokens + 2 > MAX_TOKENS:
            raise ValueError("Streaming context is full; start a new session")
        embedding = self.pipeline.audio(self.pipeline.frontend(chunk))
        embeds = np.zeros((1, 2, self.pipeline.hidden_size), dtype=np.float32)
        embeds[0, 0] = embedding[0]
        choice, noul, score, *state = self.pipeline.decoder(
            self.step_ids, embeds, self.step_mask, self.state
        )
        self.state, self.tokens = tuple(state), self.tokens + 2
        return probabilities(
            self.pack.task, len(self.pack.labels), choice[0, -1], noul[0, -1], score[0, -1]
        )


def load_waveform(path: Path) -> np.ndarray:
    command = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.float32).copy()
