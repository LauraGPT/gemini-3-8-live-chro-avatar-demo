from collections.abc import Callable, Sequence

import numpy as np

from .config import MAX_BLOCK

DecoderStep = Callable[[np.ndarray, np.ndarray, np.ndarray, tuple], tuple]


def splice_audio(
    input_ids: np.ndarray,
    acoustic: Sequence[np.ndarray],
    starts: Sequence[int],
    counts: Sequence[int],
    hidden_size: int,
):
    length = input_ids.shape[-1]
    embeds = np.zeros((1, length, hidden_size), dtype=np.float32)
    mask = np.zeros((1, length), dtype=bool)
    for value, start, count in zip(acoustic, starts, counts, strict=True):
        if len(value) != count or start < 0 or start + count > length:
            raise ValueError("Audio embedding length does not match its placeholders")
        embeds[0, start : start + count] = value
        mask[0, start : start + count] = True
    return embeds, mask


def run_blocks(
    step: DecoderStep, input_ids, audio_embeds, audio_mask, state, block: int = MAX_BLOCK
):
    if not 1 <= block <= MAX_BLOCK:
        raise ValueError(f"Block size must be within 1..{MAX_BLOCK}")
    outputs = []
    for start in range(0, input_ids.shape[-1], block):
        end = start + block
        *logits, state = _split(
            step(
                input_ids[:, start:end],
                audio_embeds[:, start:end],
                audio_mask[:, start:end],
                state,
            )
        )
        outputs.append(logits)
    choice, noul, score = (np.concatenate(parts, axis=1) for parts in zip(*outputs, strict=True))
    return choice, noul, score, state


def _split(result):
    choice, noul, score, *state = result
    return choice, noul, score, tuple(state)
