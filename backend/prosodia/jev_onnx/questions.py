import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from qwen_audio_jev.protocol import (
    DECISION_TOKEN,
    STREAMING_DECISION_TOKEN,
    _prompt_bundle,
    criteria_for,
    score_values_for,
)
from tokenizers import Tokenizer

from .config import MODEL_DIR

AUDIO_START, AUDIO_END = "<|audio_start|>", "<|audio_end|>"
CHECKPOINT = {"variant": "qwen-audio-3.1-jev-tiny"}


@dataclass
class QuestionPack:
    task: str
    question_id: str
    labels: list
    bundle: dict
    single_prefix_ids: list = field(default_factory=list)
    single_suffix_ids: list = field(default_factory=list)
    stream_prefix_ids: list = field(default_factory=list)
    stream_marker_id: int = -1

    def save(self, path: Path):
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> "QuestionPack":
        return cls(**json.loads(Path(path).read_text()))


@lru_cache(maxsize=2)
def _tokenizer(model_dir: Path) -> Tokenizer:
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def _labels(task: str, criteria) -> list:
    return ["true"] if task == "noul" else list(criteria)


def _bundles(task, question, criteria, question_id, score_values):
    state = [{"id": "audio_0", "role": "input"}]
    span = [f"{AUDIO_START}<|FUNAUDIO:0|>{AUDIO_END}"]
    single = _prompt_bundle(task, question, criteria, question_id, state, {}, span)
    stream = _prompt_bundle(task, question, criteria, question_id, state, {}, span, streaming=True)
    for bundle in (single, stream):
        if score_values is not None:
            bundle["score_values"] = score_values_for(task, criteria, score_values)
        bundle["checkpoint"] = dict(CHECKPOINT)
    stream["streaming"] = True
    return single, stream


def build_question_pack(
    task: str,
    question: str,
    criteria=None,
    *,
    question_id: str = "q1",
    score_values=None,
    model_dir: Path = MODEL_DIR,
) -> QuestionPack:
    criteria = [0, 1] if criteria is None and task == "noul" else criteria
    criteria = criteria_for(task, criteria)
    single, stream = _bundles(task, question, criteria, question_id, score_values)
    tokenizer = _tokenizer(model_dir)

    def encode(text: str) -> list:
        return tokenizer.encode(text, add_special_tokens=False).ids

    def system_ids(bundle: dict) -> list:
        system = bundle["example"]["messages"][0]["content"]
        return encode(f"<|im_start|>system\n{system}<|im_end|>\n") + encode("<|im_start|>user\n")

    return QuestionPack(
        task=task,
        question_id=question_id,
        labels=_labels(task, criteria),
        bundle={"single": single, "streaming": stream},
        single_prefix_ids=system_ids(single) + encode(AUDIO_START),
        single_suffix_ids=encode(AUDIO_END + DECISION_TOKEN),
        stream_prefix_ids=system_ids(stream) + encode(AUDIO_START),
        stream_marker_id=tokenizer.token_to_id(STREAMING_DECISION_TOKEN),
    )
