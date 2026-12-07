"""Prosodia / AudioJev streaming turn-taking and backchannel suppression engine.

Uses Qwen-Audio-3.1-Jev-Tiny ONNX INT8 (14 ms/step on Apple Silicon CPU) for:
  1. Streaming speech detection (`streaming_vad`, 160 ms resolution)
  2. Backchannel vs. genuine barge-in gating while the avatar is speaking
  3. Semantic end-of-turn prediction (`turn_completion`, SmartTurn-v3.2 trained)
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .jev_onnx.pipeline import CHUNK_SAMPLES, JevOnnxPipeline
from .jev_onnx.questions import build_question_pack

DecisionAction = Literal[
    "none",
    "activity_start",
    "barge_in_start",
    "activity_end",
    "backchannel_suppressed",
    "hold_turn",
]


@dataclass
class ProsodiaEvent:
    action: DecisionAction = "none"
    p_speech: float = 0.0
    p_turn_complete: float | None = None
    step_latency_ms: float = 0.0
    speech_duration_ms: int = 0
    state: str = "idle"
    reason: str = ""
    audio_to_flush: list[bytes] = field(default_factory=list)


class ProsodiaModelBundle:
    """Shared ONNX Runtime AudioJev pipeline and pre-compiled QuestionPacks."""

    def __init__(self, model_dir: Path, threads: int = 4):
        self.model_dir = model_dir
        self.pipeline = JevOnnxPipeline(model_dir, threads=threads)
        self.vad_pack = build_question_pack(
            "noul",
            "Is human speech active now?",
            question_id="streaming_vad",
            model_dir=model_dir,
        )
        self.turn_pack = build_question_pack(
            "noul",
            "Has the speaker finished their current conversational turn by the end of this audio?",
            {
                "true": "The speaker has finished their turn.",
                "false": "The speaker has not finished their turn.",
            },
            question_id="turn_completion",
            model_dir=model_dir,
        )
        self.speech_activity_pack = build_question_pack(
            "noul",
            "Does this audio contain at least 0.2 seconds of spoken words?",
            {"true": "Yes.", "false": "No."},
            question_id="speech_activity",
            model_dir=model_dir,
        )


class ProsodiaTurnManager:
    """Per-session streaming Prosodia (AudioJev) turn-taking & backchannel state machine.

    States:
      - idle: waiting for user speech; keeps 400 ms pre-roll ring buffer
      - backchannel_probe: avatar is speaking and brief vocalization started;
        holds barge-in for up to 640 ms to distinguish backchannels ("mm-hmm", "okay", "yeah")
        from genuine substantive interruptions
      - speaking: active user turn streaming denoised 20 ms 16 kHz PCM to Gemini 3.8 Live
    """

    STEP_MS = 160
    PREROLL_CHUNKS = 20           # 20 * 20 ms = 400 ms pre-roll buffer
    SPEECH_ON_THRESH = 0.62
    SPEECH_OFF_THRESH = 0.35
    MIN_SPEECH_RMS = 0.008        # -42 dBFS floor gate prevents quiet room hiss / speaker residual from false triggers
    BARGE_IN_CONFIRM_STEPS = 4    # 4 * 160 ms = 640 ms sustained speech -> confirmed barge-in
    SILENCE_CHECK_STEPS = 2       # 320 ms pause -> invoke AudioJev turn_completion
    MAX_HOLD_SILENCE_STEPS = 9    # 1,440 ms max silence even if turn_completion says hold
    TURN_COMPLETE_THRESH = 0.52
    MAX_UTTERANCE_SECONDS = 6.0   # Tail window for turn_completion evaluation
    ROTATE_TOKEN_LIMIT = 1600     # Auto-rotate AudioJev stream during silence before 2048 cap

    def __init__(self, bundle: ProsodiaModelBundle):
        self.bundle = bundle
        self._stream = bundle.pipeline.stream(bundle.vad_pack)
        self._lock = asyncio.Lock()

        self.state: str = "idle"
        self.preroll_pcm: deque[bytes] = deque(maxlen=self.PREROLL_CHUNKS)
        self.probe_pcm: list[bytes] = []
        self.utterance_f32: deque[np.ndarray] = deque(maxlen=int(self.MAX_UTTERANCE_SECONDS * 50))
        self.pending_f32 = np.zeros(0, dtype=np.float32)

        self.speech_steps = 0
        self.silence_steps = 0
        self.probe_steps = 0
        self.last_p_speech = 0.0
        self.last_p_turn_complete: float | None = None
        self.backchannels_suppressed = 0
        self.true_barge_ins = 0
        self.turns_completed = 0

    def reset_stream_if_needed(self) -> None:
        if self.state == "idle" and self._stream.tokens >= self.ROTATE_TOKEN_LIMIT:
            self._stream = self.bundle.pipeline.stream(self.bundle.vad_pack)

    def reset(self) -> None:
        self._stream = self.bundle.pipeline.stream(self.bundle.vad_pack)
        self.state = "idle"
        self.preroll_pcm.clear()
        self.probe_pcm.clear()
        self.utterance_f32.clear()
        self.pending_f32 = np.zeros(0, dtype=np.float32)
        self.speech_steps = 0
        self.silence_steps = 0
        self.probe_steps = 0
        self.last_p_speech = 0.0
        self.last_p_turn_complete = None

    def _run_vad_step(self, chunk_2560: np.ndarray) -> tuple[float, float]:
        t0 = time.perf_counter()
        probs = self._stream.push(chunk_2560)
        dt = (time.perf_counter() - t0) * 1000.0
        p = float(probs[0]) if probs else self.last_p_speech
        return p, dt

    def _run_turn_completion(self, audio_f32: np.ndarray) -> tuple[float, float]:
        t0 = time.perf_counter()
        if audio_f32.size < CHUNK_SAMPLES:
            return 0.8, 0.0
        p = float(self.bundle.pipeline.predict(audio_f32, self.bundle.turn_pack))
        return p, (time.perf_counter() - t0) * 1000.0

    def process_chunk_sync(
        self,
        pcm16_20ms: bytes,
        samples_16k_f32: np.ndarray,
        avatar_speaking: bool,
    ) -> tuple[bool, list[ProsodiaEvent]]:
        """Process a 20 ms 16 kHz audio chunk.

        Returns:
            (should_forward_now, events)
            - should_forward_now: True if this 20 ms chunk should be streamed right now
              to Gemini 3.8 Live (when in `speaking` state).
            - events: List of state transition / telemetry events emitted on 160 ms boundaries.
        """
        events: list[ProsodiaEvent] = []
        forward_now = False

        if self.state == "idle":
            self.preroll_pcm.append(pcm16_20ms)
        elif self.state == "backchannel_probe":
            self.probe_pcm.append(pcm16_20ms)
            self.utterance_f32.append(samples_16k_f32)
        elif self.state == "speaking":
            forward_now = True
            self.utterance_f32.append(samples_16k_f32)

        self.pending_f32 = np.concatenate([self.pending_f32, samples_16k_f32])

        while self.pending_f32.size >= CHUNK_SAMPLES:
            step_audio = self.pending_f32[:CHUNK_SAMPLES]
            self.pending_f32 = self.pending_f32[CHUNK_SAMPLES:]

            # Guard against 2048-token streaming ceiling
            if self._stream.tokens + 2 > 2040:
                self._stream = self.bundle.pipeline.stream(self.bundle.vad_pack)

            p_speech, dt_ms = self._run_vad_step(step_audio)
            self.last_p_speech = p_speech
            step_rms = float(np.sqrt(np.mean(step_audio * step_audio) + 1e-12))
            is_speech = p_speech >= self.SPEECH_ON_THRESH and step_rms >= self.MIN_SPEECH_RMS
            is_quiet = p_speech < self.SPEECH_OFF_THRESH or step_rms < (self.MIN_SPEECH_RMS * 0.6)

            if self.state == "idle":
                if is_speech:
                    if avatar_speaking:
                        # Enter backchannel gate instead of firing immediate barge-in!
                        self.state = "backchannel_probe"
                        self.probe_steps = 1
                        self.speech_steps = 1
                        self.silence_steps = 0
                        self.probe_pcm = list(self.preroll_pcm)
                        self.preroll_pcm.clear()
                        self.utterance_f32.clear()
                        self.utterance_f32.append(step_audio)
                        events.append(
                            ProsodiaEvent(
                                action="none",
                                p_speech=p_speech,
                                step_latency_ms=round(dt_ms, 1),
                                speech_duration_ms=self.STEP_MS,
                                state="backchannel_probe",
                                reason="Evaluating potential backchannel during avatar speech",
                            )
                        )
                    else:
                        # Avatar is silent -> immediate user turn start!
                        self.state = "speaking"
                        self.speech_steps = 1
                        self.silence_steps = 0
                        self.utterance_f32.clear()
                        self.utterance_f32.append(step_audio)
                        flush = list(self.preroll_pcm)
                        self.preroll_pcm.clear()
                        forward_now = False  # Already included in flush
                        events.append(
                            ProsodiaEvent(
                                action="activity_start",
                                p_speech=p_speech,
                                step_latency_ms=round(dt_ms, 1),
                                speech_duration_ms=self.STEP_MS,
                                state="speaking",
                                reason="AudioJev speech onset detected",
                                audio_to_flush=flush,
                            )
                        )
                else:
                    self.reset_stream_if_needed()
                    events.append(
                        ProsodiaEvent(
                            action="none",
                            p_speech=p_speech,
                            step_latency_ms=round(dt_ms, 1),
                            state="idle",
                        )
                    )

            elif self.state == "backchannel_probe":
                self.probe_steps += 1
                if is_speech:
                    self.speech_steps += 1
                    self.silence_steps = 0
                else:
                    self.silence_steps += 1

                # Case A: Sustained speech (>= 640 ms) -> TRUE BARGE-IN!
                if self.speech_steps >= self.BARGE_IN_CONFIRM_STEPS:
                    self.state = "speaking"
                    self.true_barge_ins += 1
                    flush = list(self.probe_pcm)
                    self.probe_pcm.clear()
                    forward_now = False
                    events.append(
                        ProsodiaEvent(
                            action="barge_in_start",
                            p_speech=p_speech,
                            step_latency_ms=round(dt_ms, 1),
                            speech_duration_ms=self.speech_steps * self.STEP_MS,
                            state="speaking",
                            reason=f"Sustained substantive speech ({self.speech_steps * self.STEP_MS} ms) confirmed barge-in",
                            audio_to_flush=flush,
                        )
                    )
                # Case B: Speech ended quickly while avatar is still speaking -> BACKCHANNEL SUPPRESSED!
                elif is_quiet and self.silence_steps >= 1:
                    dur_ms = self.speech_steps * self.STEP_MS
                    probe_audio = (
                        np.concatenate(list(self.utterance_f32))
                        if self.utterance_f32
                        else step_audio
                    )
                    # Check AudioJev turn_completion / brevity confirmation
                    p_tc, tc_ms = self._run_turn_completion(probe_audio)
                    self.last_p_turn_complete = p_tc
                    self.backchannels_suppressed += 1
                    self.state = "idle"
                    self.probe_pcm.clear()
                    self.utterance_f32.clear()
                    self.speech_steps = 0
                    self.silence_steps = 0
                    self.probe_steps = 0
                    events.append(
                        ProsodiaEvent(
                            action="backchannel_suppressed",
                            p_speech=p_speech,
                            p_turn_complete=round(p_tc, 3),
                            step_latency_ms=round(dt_ms + tc_ms, 1),
                            speech_duration_ms=dur_ms,
                            state="idle",
                            reason=f"Brief {dur_ms} ms listener backchannel suppressed (no false barge-in)",
                        )
                    )
                else:
                    events.append(
                        ProsodiaEvent(
                            action="none",
                            p_speech=p_speech,
                            step_latency_ms=round(dt_ms, 1),
                            speech_duration_ms=self.speech_steps * self.STEP_MS,
                            state="backchannel_probe",
                        )
                    )

            elif self.state == "speaking":
                if is_speech:
                    self.speech_steps += 1
                    self.silence_steps = 0
                    events.append(
                        ProsodiaEvent(
                            action="none",
                            p_speech=p_speech,
                            step_latency_ms=round(dt_ms, 1),
                            speech_duration_ms=self.speech_steps * self.STEP_MS,
                            state="speaking",
                        )
                    )
                elif is_quiet:
                    self.silence_steps += 1
                    if self.silence_steps >= self.SILENCE_CHECK_STEPS:
                        utt = (
                            np.concatenate(list(self.utterance_f32))
                            if self.utterance_f32
                            else step_audio
                        )
                        p_tc, tc_ms = self._run_turn_completion(utt)
                        self.last_p_turn_complete = p_tc
                        force_close = self.silence_steps >= self.MAX_HOLD_SILENCE_STEPS

                        if p_tc >= self.TURN_COMPLETE_THRESH or force_close:
                            dur_ms = self.speech_steps * self.STEP_MS
                            self.turns_completed += 1
                            self.state = "idle"
                            self.speech_steps = 0
                            self.silence_steps = 0
                            self.utterance_f32.clear()
                            self.preroll_pcm.clear()
                            self.reset_stream_if_needed()
                            reason = (
                                f"AudioJev turn_completion={p_tc:.2f} -> end of turn"
                                if not force_close
                                else f"Max pause ceiling ({self.MAX_HOLD_SILENCE_STEPS * self.STEP_MS} ms) reached"
                            )
                            events.append(
                                ProsodiaEvent(
                                    action="activity_end",
                                    p_speech=p_speech,
                                    p_turn_complete=round(p_tc, 3),
                                    step_latency_ms=round(dt_ms + tc_ms, 1),
                                    speech_duration_ms=dur_ms,
                                    state="idle",
                                    reason=reason,
                                )
                            )
                        else:
                            events.append(
                                ProsodiaEvent(
                                    action="hold_turn",
                                    p_speech=p_speech,
                                    p_turn_complete=round(p_tc, 3),
                                    step_latency_ms=round(dt_ms + tc_ms, 1),
                                    speech_duration_ms=self.speech_steps * self.STEP_MS,
                                    state="speaking",
                                    reason=f"AudioJev turn_completion={p_tc:.2f} -> holding turn (mid-thought pause)",
                                )
                            )
                    else:
                        events.append(
                            ProsodiaEvent(
                                action="none",
                                p_speech=p_speech,
                                step_latency_ms=round(dt_ms, 1),
                                speech_duration_ms=self.speech_steps * self.STEP_MS,
                                state="speaking",
                            )
                        )
                else:
                    # Ambiguous band (0.35..0.55): keep speaking state without incrementing silence
                    events.append(
                        ProsodiaEvent(
                            action="none",
                            p_speech=p_speech,
                            step_latency_ms=round(dt_ms, 1),
                            speech_duration_ms=self.speech_steps * self.STEP_MS,
                            state="speaking",
                        )
                    )

        return forward_now, events
