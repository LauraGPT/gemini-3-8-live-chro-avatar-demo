"""Bidirectional Live Bridge: Browser WS <-> DeepFilterNet3 + Prosodia/VAD <-> Gemini 3.8 Live."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import struct
import time
from collections import deque
from typing import Any

import numpy as np
from fastapi import WebSocket
from websockets.exceptions import ConnectionClosed

from backend.audio.deepfilternet3 import DeepFilterNet3Models, DeepFilterNet3Stream
from backend.audio.resampler import (
    downsample_48k_to_16k,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
)
from backend.config import (
    DEAD_AIR_MAX_CONSECUTIVE_NUDGES,
    DEAD_AIR_NUDGE_SECONDS,
    DEFAULT_AVATAR_NAME,
    DEFAULT_VOICE_NAME,
    GEMINI_INPUT_RATE,
    VAD_END_SENSITIVITY,
    VAD_PREFIX_PADDING_MS,
    VAD_SILENCE_DURATION_MS,
    VAD_START_SENSITIVITY,
)
from backend.gemini.auth import AdcTokenProvider
from backend.gemini.session_pool import (
    PrewarmedSessionPool,
    SessionConfigKey,
    WarmSession,
    open_gemini_live_socket,
)
from backend.prosodia.engine import ProsodiaModelBundle, ProsodiaTurnManager

logger = logging.getLogger(__name__)

# Binary downstream frame header: !BBHIQH -> 16 bytes
# type(u8), flags(u8), seq(u16), turn_id(u32), tfdt_us(u64)
MEDIA_HEADER_STRUCT = struct.Struct("!BBHIQ")
MEDIA_TYPE_FMP4 = 0x01
MEDIA_TYPE_PCM24 = 0x02

FLAG_INIT_SEGMENT = 0x01
FLAG_VIDEO_TRACK = 0x02
FLAG_AUDIO_TRACK = 0x04
FLAG_KEYFRAME_IDR = 0x08

FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")


def parse_fmp4_metadata(chunk: bytes) -> tuple[int, int]:
    """Parse fMP4 chunk flags and tfdt timestamp in microseconds.

    Video track (id=1) uses timescale 90,000 Hz; Audio track (id=2) uses 24,000 Hz.
    """
    flags = 0
    tfdt_us = 0
    off = 0
    n = len(chunk)

    while off + 8 <= n:
        sz = int.from_bytes(chunk[off : off + 4], "big")
        box = chunk[off + 4 : off + 8]
        if sz < 8 or off + sz > n:
            break
        if box in (b"ftyp", b"moov"):
            flags |= FLAG_INIT_SEGMENT
        elif box == b"moof":
            moof = chunk[off : off + sz]
            track_id = 0
            idx_tfhd = moof.find(b"tfhd")
            if idx_tfhd != -1 and idx_tfhd + 12 <= len(moof):
                track_id = int.from_bytes(moof[idx_tfhd + 8 : idx_tfhd + 12], "big")
                if track_id == 1:
                    flags |= FLAG_VIDEO_TRACK
                elif track_id == 2:
                    flags |= FLAG_AUDIO_TRACK

            idx_tfdt = moof.find(b"tfdt")
            if idx_tfdt != -1 and idx_tfdt + 12 <= len(moof):
                ver = moof[idx_tfdt + 4]
                if ver == 1 and idx_tfdt + 16 <= len(moof):
                    raw_ts = int.from_bytes(moof[idx_tfdt + 8 : idx_tfdt + 16], "big")
                else:
                    raw_ts = int.from_bytes(moof[idx_tfdt + 8 : idx_tfdt + 12], "big")
                if track_id == 1:
                    tfdt_us = int(raw_ts * 1_000_000 / 90_000)
                elif track_id == 2:
                    tfdt_us = int(raw_ts * 1_000_000 / 24_000)

            # Detect H.264 IDR keyframe from trun first-sample flags or sample_flags
            # In ISO BMFF sample_flags, bit 16 (0x00010000) = sample_is_non_sync_sample (0 => sync/IDR!)
            if track_id == 1:
                idx_trun = moof.find(b"trun")
                if idx_trun != -1 and idx_trun + 16 <= len(moof):
                    trun_flags = int.from_bytes(moof[idx_trun + 5 : idx_trun + 8], "big")
                    # First sample flags present (0x000004)
                    cursor = idx_trun + 12
                    if trun_flags & 0x000001:
                        cursor += 4  # data_offset
                    if trun_flags & 0x000004 and cursor + 4 <= len(moof):
                        first_sample_flags = int.from_bytes(moof[cursor : cursor + 4], "big")
                        if (first_sample_flags & 0x00010000) == 0:
                            flags |= FLAG_KEYFRAME_IDR
                    elif (trun_flags & 0x000400) and cursor + 4 <= len(moof):
                        # per-sample flags present; check first sample
                        if trun_flags & 0x000100:
                            cursor += 4
                        if trun_flags & 0x000200:
                            cursor += 4
                        if cursor + 4 <= len(moof):
                            sf = int.from_bytes(moof[cursor : cursor + 4], "big")
                            if (sf & 0x00010000) == 0:
                                flags |= FLAG_KEYFRAME_IDR
                    elif sz > 20_000:
                        # Fallback heuristic: large video moof+mdat is IDR
                        flags |= FLAG_KEYFRAME_IDR
        elif box == b"mdat" and (flags & FLAG_VIDEO_TRACK) and not (flags & FLAG_KEYFRAME_IDR):
            # Also check H.264 AVCC NAL unit type == 5 (IDR slice) inside mdat payload
            mdat_head = chunk[off + 8 : min(off + 128, n)]
            pos = 0
            while pos + 5 <= len(mdat_head):
                nal_len = int.from_bytes(mdat_head[pos : pos + 4], "big")
                nal_type = mdat_head[pos + 4] & 0x1F
                if nal_type == 5:
                    flags |= FLAG_KEYFRAME_IDR
                    break
                if nal_len <= 0 or pos + 4 + nal_len > len(mdat_head):
                    break
                pos += 4 + nal_len
        off += sz

    return flags, tfdt_us


def sanitize_transcript_tail(text: str) -> str:
    """Strip any unspoken fenced code blocks or raw Markdown headers per Live API docs."""
    cleaned = FENCED_CODE_RE.sub("", text)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    return cleaned


class LiveSessionBridge:
    """Manages one interactive CHRO browser session bridged to Gemini 3.8 Live."""

    def __init__(
        self,
        client_ws: WebSocket,
        auth: AdcTokenProvider,
        pool: PrewarmedSessionPool,
        df_models: DeepFilterNet3Models,
        prosodia_bundle: ProsodiaModelBundle,
    ) -> None:
        self.client_ws = client_ws
        self.auth = auth
        self.pool = pool
        self.df_stream = DeepFilterNet3Stream(df_models)
        self.prosodia = ProsodiaTurnManager(prosodia_bundle)

        self.config_key = SessionConfigKey(
            avatar_name=DEFAULT_AVATAR_NAME,
            voice_name=DEFAULT_VOICE_NAME,
            decision_mode="prosodia",
            response_modality="VIDEO",
        )
        self.denoiser_enabled = True
        self.dead_air_enabled = True
        self.mic_muted = False
        self.custom_avatar_b64: str | None = None
        self.custom_avatar_mime: str | None = None

        self.gemini: WarmSession | None = None
        self._gemini_send_lock = asyncio.Lock()
        self._client_send_lock = asyncio.Lock()
        self._reconnect_lock = asyncio.Lock()

        # Transparent session resumption state (1-based indexing per official session_manager.md)
        self._resumption_handle: str | None = None
        self._msg_index = 0
        self._unacked_frames: deque[tuple[int, str]] = deque(maxlen=600)
        self._ready_event = asyncio.Event()

        # Turn, playback & lip-sync telemetry state
        self._turn_id = 0
        self._media_seq = 0
        self._turn_start_ts: float | None = None
        self._first_media_sent_for_turn = False
        self._model_generating = False
        self._awaiting_model_reply = False
        self._client_playing = False
        self._cached_init_segment: bytes | None = None
        self._last_video_tfdt_us: int = 0
        self._last_audio_tfdt_us: int = 0

        # Dead-air silence tracking
        self._last_user_activity_ts = time.monotonic()
        self._last_avatar_idle_ts = time.monotonic()
        self._last_turn_complete_ts = time.monotonic()
        self._consecutive_nudges = 0
        self._nudge_in_flight = False
        self._activity_open = False

        # Telemetry throttle
        self._last_audio_telemetry_ts = 0.0
        self._closed = False
        self._recv_task: asyncio.Task | None = None
        self._dead_air_task: asyncio.Task | None = None

    @property
    def avatar_speaking(self) -> bool:
        # Safety guard: never allow stale _client_playing to wedge > 15s after turnComplete
        if self._client_playing and not self._model_generating:
            if (time.monotonic() - self._last_turn_complete_ts) > 15.0:
                self._client_playing = False
        return self._model_generating or self._client_playing

    async def _send_client_json(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._client_send_lock:
            try:
                await self.client_ws.send_text(json.dumps(payload))
            except Exception:
                self._closed = True

    async def _send_client_media(
        self, media_type: int, flags: int, turn_id: int, tfdt_us: int, data: bytes
    ) -> None:
        if self._closed:
            return
        self._media_seq = (self._media_seq + 1) & 0xFFFF
        header = MEDIA_HEADER_STRUCT.pack(media_type, flags, self._media_seq, turn_id, tfdt_us)
        async with self._client_send_lock:
            try:
                await self.client_ws.send_bytes(header + data)
            except Exception:
                self._closed = True

    async def _send_gemini_frame(self, payload: dict[str, Any], buffer_for_resume: bool = True) -> None:
        await self._ready_event.wait()
        if self._closed or self.gemini is None:
            return
        raw = json.dumps(payload)
        async with self._gemini_send_lock:
            if self.gemini is None:
                return
            try:
                if buffer_for_resume:
                    self._msg_index += 1
                    self._unacked_frames.append((self._msg_index, raw))
                await self.gemini.ws.send(raw)
            except ConnectionClosed as exc:
                logger.warning("Gemini send hit close code %s; reconnecting", exc.code)
                asyncio.create_task(self._reconnect_gemini(reason=f"send_close_{exc.code}"))
            except Exception as exc:
                logger.warning("Gemini send error: %s", exc)

    async def connect_session(
        self,
        key: SessionConfigKey,
        greet: bool = True,
        resumption_handle: str | None = None,
        update_default_pool_key: bool = True,
    ) -> None:
        """Acquire a pre-warmed (or fresh) Gemini 3.8 Live socket and start receive loop."""
        self._ready_event.clear()
        self.config_key = key
        self._cached_init_segment = None
        self.prosodia.reset()
        self.df_stream.reset()

        # Cancel existing receive loop if switching config
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self.gemini is not None:
            try:
                await self.gemini.ws.close()
            except Exception:
                pass
            self.gemini = None

        t0 = time.perf_counter()
        warm_sess, was_prewarmed = await self.pool.acquire(
            key,
            resumption_handle=resumption_handle,
            custom_avatar_b64=self.custom_avatar_b64,
            custom_avatar_mime=self.custom_avatar_mime,
            update_default_key=update_default_pool_key,
        )
        claim_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        self.gemini = warm_sess
        self._msg_index = 0
        self._turn_id += 1
        self._model_generating = False
        self._awaiting_model_reply = False
        self._client_playing = False
        self._nudge_in_flight = False
        self._last_user_activity_ts = time.monotonic()
        self._last_avatar_idle_ts = time.monotonic()
        self._consecutive_nudges = 0
        self._ready_event.set()

        await self._send_client_json(
            {
                "type": "session_ready",
                "session_id": warm_sess.session_id,
                "prewarmed": was_prewarmed,
                "claim_latency_ms": claim_ms,
                "ws_connect_ms": warm_sess.connect_ms,
                "setup_ms": warm_sess.setup_ms,
                "config": {
                    "avatar_name": key.avatar_name,
                    "voice_name": key.voice_name,
                    "decision_mode": key.decision_mode,
                    "response_modality": key.response_modality,
                    "denoiser_enabled": self.denoiser_enabled,
                    "dead_air_enabled": self.dead_air_enabled,
                    "vad_config": {
                        "prefix_padding_ms": VAD_PREFIX_PADDING_MS,
                        "silence_duration_ms": VAD_SILENCE_DURATION_MS,
                        "start_sensitivity": "default",
                        "end_sensitivity": "high",
                    },
                },
                "pool_status": self.pool.status(),
            }
        )

        self._recv_task = asyncio.create_task(self._gemini_receive_loop(), name="gemini-recv")
        if self._dead_air_task is None or self._dead_air_task.done():
            self._dead_air_task = asyncio.create_task(self._dead_air_watchdog(), name="dead-air")

        # If the pre-warmed socket already received & cached ftyp+moov while draining idle frames,
        # send the init segment immediately so browser MSE initializes instantaneously at live edge!
        if warm_sess.init_segment is not None:
            self._cached_init_segment = warm_sess.init_segment
            await self._send_client_media(
                MEDIA_TYPE_FMP4,
                FLAG_INIT_SEGMENT,
                self._turn_id,
                0,
                warm_sess.init_segment,
            )

        if greet and not resumption_handle:
            # Trigger scripted Turn-1 greeting via clientContent(turnComplete=True) per Live API docs
            self._turn_start_ts = time.perf_counter()
            self._first_media_sent_for_turn = False
            self._model_generating = True
            self._awaiting_model_reply = True
            await self._send_gemini_frame(
                {
                    "clientContent": {
                        "turns": [
                            {
                                "role": "user",
                                "parts": [
                                    {
                                        "text": (
                                            "Greet the employee warmly as Meera Nair, CHRO Policy Concierge, "
                                            "in one crisp Indian English sentence and invite their policy question."
                                        )
                                    }
                                ],
                            }
                        ],
                        "turnComplete": True,
                    }
                }
            )

    async def _reconnect_gemini(self, reason: str) -> None:
        if self._closed or self._reconnect_lock.locked():
            return
        async with self._reconnect_lock:
            self._ready_event.clear()
            await self._send_client_json(
                {
                    "type": "session_resuming",
                    "reason": reason,
                    "has_handle": bool(self._resumption_handle),
                }
            )
            old = self.gemini
            self.gemini = None
            if old:
                try:
                    await old.ws.close()
                except Exception:
                    pass

            for attempt in range(3):
                if self._closed:
                    return
                try:
                    sess = await open_gemini_live_socket(
                        self.auth,
                        self.config_key,
                        resumption_handle=self._resumption_handle if attempt == 0 else None,
                        custom_avatar_b64=self.custom_avatar_b64,
                        custom_avatar_mime=self.custom_avatar_mime,
                    )
                    self.gemini = sess
                    # Replay unacknowledged client frames starting at index 1 per session_manager.md
                    replay_list = [frame for _, frame in self._unacked_frames]
                    self._unacked_frames.clear()
                    self._msg_index = 0
                    for raw_frame in replay_list:
                        self._msg_index += 1
                        self._unacked_frames.append((self._msg_index, raw_frame))
                        await sess.ws.send(raw_frame)

                    self._ready_event.set()
                    await self._send_client_json(
                        {
                            "type": "session_resumed",
                            "session_id": sess.session_id,
                            "replayed_frames": len(replay_list),
                            "reason": reason,
                        }
                    )
                    self._recv_task = asyncio.create_task(self._gemini_receive_loop())
                    return
                except Exception as exc:
                    logger.warning("Reconnect attempt %d failed: %s", attempt + 1, exc)
                    await asyncio.sleep(0.5 * (2**attempt))

            await self._send_client_json(
                {"type": "error", "message": f"Unable to resume Gemini 3.8 Live session ({reason})"}
            )

    async def _gemini_receive_loop(self) -> None:
        assert self.gemini is not None
        ws = self.gemini.ws
        try:
            async for raw in ws:
                if self._closed:
                    break
                msg = json.loads(raw)
                await self._handle_gemini_message(msg)
        except asyncio.CancelledError:
            return
        except ConnectionClosed as exc:
            logger.info("Gemini WS closed (code=%s, reason=%s)", exc.code, exc.reason)
            if not self._closed and exc.code in (1000, 1006, 1011):
                asyncio.create_task(self._reconnect_gemini(reason=f"ws_close_{exc.code}"))
            elif not self._closed:
                await self._send_client_json(
                    {
                        "type": "error",
                        "message": f"Gemini Live session closed (code {exc.code}): {exc.reason}",
                    }
                )
        except Exception as exc:
            logger.exception("Error in Gemini receive loop")
            if not self._closed:
                await self._send_client_json({"type": "error", "message": str(exc)})

    async def _handle_gemini_message(self, msg: dict[str, Any]) -> None:
        # 1. Transparent Session Resumption checkpoint & buffer pruning
        if "sessionResumptionUpdate" in msg:
            upd = msg["sessionResumptionUpdate"]
            if upd.get("resumable") and upd.get("newHandle"):
                self._resumption_handle = upd["newHandle"]
            last_idx = int(upd.get("lastConsumedClientMessageIndex") or 0)
            if last_idx > 0:
                while self._unacked_frames and self._unacked_frames[0][0] <= last_idx:
                    self._unacked_frames.popleft()

        # 2. GoAway proactive rotation (60s before 10-minute WebSocket limit)
        if "goAway" in msg:
            time_left = msg["goAway"].get("timeLeft", "unknown")
            logger.info("Received GoAway (timeLeft=%s); proactively resuming session", time_left)
            asyncio.create_task(self._reconnect_gemini(reason=f"goAway_{time_left}"))
            return

        # 3. Explicit server VAD signal (in Gemini Native VAD mode)
        if "voiceActivity" in msg:
            va = msg["voiceActivity"]
            vtype = va.get("voiceActivityType") or va.get("type")
            if vtype == "ACTIVITY_START":
                self._last_user_activity_ts = time.monotonic()
                self._consecutive_nudges = 0
            elif vtype == "ACTIVITY_END":
                self._turn_start_ts = time.perf_counter()
                self._first_media_sent_for_turn = False
                self._awaiting_model_reply = True
            await self._send_client_json({"type": "vad_signal", "event": va})

        # 4. Usage metadata telemetry
        if "usageMetadata" in msg:
            await self._send_client_json({"type": "usage", "data": msg["usageMetadata"]})

        # 5. Server content (media, transcripts, grounding, interruptions, turn lifecycle)
        sc = msg.get("serverContent")
        if not sc:
            return

        # Interruption signal — MUST inspect on EVERY frame (per troubleshooting_turns_vad.md!)
        if sc.get("interrupted"):
            self._model_generating = False
            self._client_playing = False
            self._turn_id += 1
            self._first_media_sent_for_turn = False
            self._last_user_activity_ts = time.monotonic()
            await self._send_client_json(
                {"type": "interrupted", "turn_id": self._turn_id}
            )
            return

        # Speech state updates
        if sc.get("speechState"):
            await self._send_client_json({"type": "speech_state", "state": sc["speechState"]})

        # Input transcriptions (interim + final)
        if sc.get("interimInputTranscription"):
            it = sc["interimInputTranscription"]
            if it.get("text"):
                self._last_user_activity_ts = time.monotonic()
                self._consecutive_nudges = 0
                await self._send_client_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "interim": True,
                        "text": it["text"],
                        "finished": bool(it.get("finished", False)),
                    }
                )
        if sc.get("inputTranscription"):
            it = sc["inputTranscription"]
            if it.get("text") or it.get("finished"):
                self._last_user_activity_ts = time.monotonic()
                self._consecutive_nudges = 0
                await self._send_client_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "interim": False,
                        "text": it.get("text", ""),
                        "finished": bool(it.get("finished", False)),
                    }
                )

        # Output transcription (model speech)
        if sc.get("outputTranscription"):
            ot = sc["outputTranscription"]
            raw_text = ot.get("text", "")
            finished = bool(ot.get("finished", False))
            cleaned = sanitize_transcript_tail(raw_text) if raw_text else ""
            if cleaned:
                self._model_generating = True
            if cleaned or finished:
                await self._send_client_json(
                    {
                        "type": "transcript",
                        "role": "model",
                        "interim": False,
                        "text": cleaned,
                        "finished": finished,
                        "turn_id": self._turn_id,
                    }
                )

        # Grounding with Google Search metadata (citations + queries)
        if sc.get("groundingMetadata"):
            gm = sc["groundingMetadata"]
            sources = []
            for ch in gm.get("groundingChunks", []) or []:
                web = ch.get("web") or {}
                if web.get("uri") or web.get("title"):
                    sources.append(
                        {"title": web.get("title", "Source"), "uri": web.get("uri", "")}
                    )
            queries = gm.get("webSearchQueries", []) or []
            if sources or queries:
                await self._send_client_json(
                    {
                        "type": "grounding",
                        "queries": queries,
                        "sources": sources,
                        "turn_id": self._turn_id,
                    }
                )

        # Media chunks (fMP4 Live Avatar video+audio OR 24 kHz PCM audio)
        # Note: Live Avatar emits continuous ambient breathing frames even when idle,
        # so only mark _model_generating=True when an actual reply turn is in flight.
        mt = sc.get("modelTurn")
        if mt and mt.get("parts"):
            if self._awaiting_model_reply:
                self._model_generating = True
            for part in mt["parts"]:
                inline = part.get("inlineData")
                if not inline or not inline.get("data"):
                    continue
                mime = inline.get("mimeType", "")
                raw_bytes = base64.b64decode(inline["data"])

                if self._awaiting_model_reply and not self._first_media_sent_for_turn:
                    self._first_media_sent_for_turn = True
                    ttfb_ms = (
                        round((time.perf_counter() - self._turn_start_ts) * 1000.0, 1)
                        if self._turn_start_ts is not None
                        else None
                    )
                    await self._send_client_json(
                        {
                            "type": "model_turn_start",
                            "turn_id": self._turn_id,
                            "ttfb_ms": ttfb_ms,
                            "mime_type": mime,
                        }
                    )

                if "video/mp4" in mime:
                    flags, tfdt_us = parse_fmp4_metadata(raw_bytes)
                    if flags & FLAG_INIT_SEGMENT:
                        self._cached_init_segment = raw_bytes
                    if flags & FLAG_VIDEO_TRACK:
                        self._last_video_tfdt_us = tfdt_us
                    elif flags & FLAG_AUDIO_TRACK:
                        self._last_audio_tfdt_us = tfdt_us
                    await self._send_client_media(
                        MEDIA_TYPE_FMP4, flags, self._turn_id, tfdt_us, raw_bytes
                    )
                elif "audio/pcm" in mime:
                    await self._send_client_media(
                        MEDIA_TYPE_PCM24, FLAG_AUDIO_TRACK, self._turn_id, 0, raw_bytes
                    )

        if sc.get("generationComplete"):
            await self._send_client_json(
                {"type": "generation_complete", "turn_id": self._turn_id}
            )

        if sc.get("turnComplete"):
            self._model_generating = False
            self._awaiting_model_reply = False
            self._nudge_in_flight = False
            self._last_avatar_idle_ts = time.monotonic()
            self._last_turn_complete_ts = time.monotonic()
            self._turn_id += 1
            self._first_media_sent_for_turn = False
            mux_offset_ms = round(
                (self._last_video_tfdt_us - self._last_audio_tfdt_us) / 1000.0, 1
            )
            await self._send_client_json(
                {
                    "type": "turn_complete",
                    "next_turn_id": self._turn_id,
                    "mux_av_offset_ms": mux_offset_ms,
                    "reason": sc.get("turnCompleteReason"),
                }
            )

    async def handle_client_audio_48k(self, pcm48_bytes: bytes) -> None:
        """Process a 20 ms 48 kHz 16-bit LE mono PCM frame from browser AudioWorklet."""
        if self._closed or self.gemini is None or self.mic_muted:
            return

        samples_48k = pcm16_bytes_to_float32(pcm48_bytes)
        if samples_48k.size == 0:
            return

        # 1. DeepFilterNet v3 Neural Denoising (native 48 kHz, < 1 ms per 20 ms chunk)
        if self.denoiser_enabled:
            enh_48k, dstats = await asyncio.to_thread(
                self.df_stream.process_48k_float, samples_48k
            )
            if enh_48k.size == 0:
                return
        else:
            enh_48k = samples_48k
            rms = float(np.sqrt(np.mean(samples_48k * samples_48k) + 1e-12))
            db = round(20.0 * np.log10(rms + 1e-9), 1)
            dstats = None

        # 2. Exact 3:1 anti-aliased decimation: 48 kHz -> 16 kHz (20 ms = 320 samples)
        samples_16k = downsample_48k_to_16k(enh_48k)
        pcm16_bytes = float32_to_pcm16_bytes(samples_16k)

        # 3A. Gemini Native VAD mode -> stream every 20 ms 16 kHz PCM chunk directly
        if self.config_key.decision_mode == "vad":
            await self._send_gemini_audio_chunk(pcm16_bytes)
            now = time.monotonic()
            if now - self._last_audio_telemetry_ts >= 0.16:
                self._last_audio_telemetry_ts = now
                rms_16k = float(np.sqrt(np.mean(samples_16k * samples_16k) + 1e-12))
                if rms_16k > 0.015:
                    self._last_user_activity_ts = now
                await self._send_client_json(
                    {
                        "type": "audio_telemetry",
                        "mode": "vad",
                        "denoiser_enabled": self.denoiser_enabled,
                        "df_latency_ms": dstats.latency_ms if dstats else 0.0,
                        "lsnr_db": dstats.lsnr_db if dstats else 0.0,
                        "attenuation_db": dstats.attenuation_db if dstats else 0.0,
                        "input_rms_db": dstats.input_rms_db if dstats else db,
                        "output_rms_db": dstats.output_rms_db if dstats else db,
                        "p_speech": min(1.0, rms_16k * 12.0),
                        "prosodia_state": "vad_streaming",
                    }
                )
            return

        # 3B. Prosodia (AudioJev) Decision Model mode -> turn-taking + backchannel gating
        forward_now, events = await asyncio.to_thread(
            self.prosodia.process_chunk_sync,
            pcm16_bytes,
            samples_16k,
            self.avatar_speaking,
        )

        if forward_now:
            self._last_user_activity_ts = time.monotonic()
            self._consecutive_nudges = 0
            await self._send_gemini_audio_chunk(pcm16_bytes)

        for ev in events:
            if ev.action in ("activity_start", "barge_in_start"):
                self._last_user_activity_ts = time.monotonic()
                self._consecutive_nudges = 0
                self._activity_open = True
                if ev.action == "barge_in_start":
                    # Confirmed substantive barge-in -> flush avatar immediately on client!
                    self._model_generating = False
                    self._awaiting_model_reply = False
                    self._client_playing = False
                    self._turn_id += 1
                    await self._send_client_json(
                        {
                            "type": "prosodia_barge_in",
                            "turn_id": self._turn_id,
                            "reason": ev.reason,
                            "duration_ms": ev.speech_duration_ms,
                            "p_speech": round(ev.p_speech, 3),
                        }
                    )
                await self._send_gemini_frame({"realtimeInput": {"activityStart": {}}})
                for pre_chunk in ev.audio_to_flush:
                    await self._send_gemini_audio_chunk(pre_chunk)

            elif ev.action == "activity_end":
                self._last_user_activity_ts = time.monotonic()
                self._turn_start_ts = time.perf_counter()
                self._first_media_sent_for_turn = False
                self._awaiting_model_reply = True
                self._activity_open = False
                await self._send_gemini_frame({"realtimeInput": {"activityEnd": {}}})
                await self._send_client_json(
                    {
                        "type": "prosodia_decision",
                        "action": "activity_end",
                        "p_speech": round(ev.p_speech, 3),
                        "p_turn_complete": ev.p_turn_complete,
                        "latency_ms": ev.step_latency_ms,
                        "duration_ms": ev.speech_duration_ms,
                        "reason": ev.reason,
                    }
                )

            elif ev.action == "backchannel_suppressed":
                # Do NOT interrupt Gemini or avatar playback! Notify UI telemetry!
                self._last_user_activity_ts = time.monotonic()
                await self._send_client_json(
                    {
                        "type": "backchannel_suppressed",
                        "p_speech": round(ev.p_speech, 3),
                        "p_turn_complete": ev.p_turn_complete,
                        "duration_ms": ev.speech_duration_ms,
                        "latency_ms": ev.step_latency_ms,
                        "total_suppressed": self.prosodia.backchannels_suppressed,
                        "reason": ev.reason,
                    }
                )

            elif ev.action == "hold_turn":
                await self._send_client_json(
                    {
                        "type": "prosodia_decision",
                        "action": "hold_turn",
                        "p_speech": round(ev.p_speech, 3),
                        "p_turn_complete": ev.p_turn_complete,
                        "latency_ms": ev.step_latency_ms,
                        "reason": ev.reason,
                    }
                )

            # Emit 160 ms audio + Prosodia telemetry frame to UI HUD
            await self._send_client_json(
                {
                    "type": "audio_telemetry",
                    "mode": "prosodia",
                    "denoiser_enabled": self.denoiser_enabled,
                    "df_latency_ms": dstats.latency_ms if dstats else 0.0,
                    "lsnr_db": dstats.lsnr_db if dstats else 0.0,
                    "attenuation_db": dstats.attenuation_db if dstats else 0.0,
                    "input_rms_db": dstats.input_rms_db if dstats else db,
                    "output_rms_db": dstats.output_rms_db if dstats else db,
                    "p_speech": round(ev.p_speech, 3),
                    "p_turn_complete": ev.p_turn_complete,
                    "jev_latency_ms": ev.step_latency_ms,
                    "prosodia_state": ev.state,
                    "backchannels_suppressed": self.prosodia.backchannels_suppressed,
                    "true_barge_ins": self.prosodia.true_barge_ins,
                }
            )

    async def _send_gemini_audio_chunk(self, pcm16_bytes: bytes) -> None:
        b64 = base64.b64encode(pcm16_bytes).decode("ascii")
        await self._send_gemini_frame(
            {
                "realtimeInput": {
                    "audio": {
                        "mimeType": f"audio/pcm;rate={GEMINI_INPUT_RATE}",
                        "data": b64,
                    }
                }
            },
            buffer_for_resume=False,  # Don't bloat replay buffer with thousands of 20ms PCM frames
        )

    async def handle_client_control(self, msg: dict[str, Any]) -> None:
        """Handle JSON control commands from the frontend UI."""
        ctype = msg.get("type")

        if ctype == "start_session":
            key = SessionConfigKey(
                avatar_name=msg.get("avatar_name", DEFAULT_AVATAR_NAME),
                voice_name=msg.get("voice_name", DEFAULT_VOICE_NAME),
                decision_mode=msg.get("decision_mode", "prosodia"),
                response_modality=msg.get("response_modality", "VIDEO"),
            )
            self.denoiser_enabled = bool(msg.get("denoiser_enabled", True))
            self.dead_air_enabled = bool(msg.get("dead_air_enabled", True))
            self.custom_avatar_b64 = msg.get("custom_avatar_b64")
            self.custom_avatar_mime = msg.get("custom_avatar_mime")
            await self.connect_session(key, greet=bool(msg.get("greet", True)))

        elif ctype == "switch_decision_mode":
            new_mode = msg.get("decision_mode", "prosodia")
            if new_mode in ("prosodia", "vad") and new_mode != self.config_key.decision_mode:
                new_key = SessionConfigKey(
                    avatar_name=self.config_key.avatar_name,
                    voice_name=self.config_key.voice_name,
                    decision_mode=new_mode,
                    response_modality=self.config_key.response_modality,
                )
                # Reconnect cleanly with updated automaticActivityDetection setup (keep default warm pool intact)
                await self.connect_session(new_key, greet=False, update_default_pool_key=False)

        elif ctype == "update_settings":
            if "denoiser_enabled" in msg:
                self.denoiser_enabled = bool(msg["denoiser_enabled"])
            if "dead_air_enabled" in msg:
                self.dead_air_enabled = bool(msg["dead_air_enabled"])
                self._last_user_activity_ts = time.monotonic()
                self._last_avatar_idle_ts = time.monotonic()
            if "mic_muted" in msg:
                was_muted = self.mic_muted
                self.mic_muted = bool(msg["mic_muted"])
                if self.mic_muted and not was_muted:
                    if self.config_key.decision_mode == "vad":
                        await self._send_gemini_frame(
                            {"realtimeInput": {"audioStreamEnd": True}},
                            buffer_for_resume=False,
                        )
                    elif self.prosodia.state == "speaking":
                        self.prosodia.reset()
                        await self._send_gemini_frame({"realtimeInput": {"activityEnd": {}}})
            await self._send_client_json(
                {
                    "type": "settings_updated",
                    "denoiser_enabled": self.denoiser_enabled,
                    "dead_air_enabled": self.dead_air_enabled,
                    "mic_muted": self.mic_muted,
                }
            )

        elif ctype == "playback_state":
            playing = bool(msg.get("playing", False))
            if self._client_playing and not playing:
                self._last_avatar_idle_ts = time.monotonic()
            self._client_playing = playing

        elif ctype == "send_text":
            text = (msg.get("text") or "").strip()
            if text and self.gemini is not None:
                if self._activity_open:
                    self._activity_open = False
                    self.prosodia.reset()
                    await self._send_gemini_frame({"realtimeInput": {"activityEnd": {}}})
                self._last_user_activity_ts = time.monotonic()
                self._consecutive_nudges = 0
                self._turn_start_ts = time.perf_counter()
                self._first_media_sent_for_turn = False
                self._model_generating = True
                self._awaiting_model_reply = True
                await self._send_client_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "interim": False,
                        "text": text,
                        "finished": True,
                    }
                )
                await self._send_gemini_frame(
                    {
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": text}]}],
                            "turnComplete": True,
                        }
                    }
                )

        elif ctype == "trigger_dead_air_nudge":
            await self._send_dead_air_nudge(manual=True)

        elif ctype == "end_session":
            await self.close()

    async def _send_dead_air_nudge(self, manual: bool = False) -> None:
        if self._closed or self.gemini is None or self._nudge_in_flight:
            return
        if not manual and self.avatar_speaking:
            return

        # Close any dangling manual activity window before sending a text nudge turn
        if self._activity_open:
            self._activity_open = False
            self.prosodia.reset()
            await self._send_gemini_frame({"realtimeInput": {"activityEnd": {}}})

        self._nudge_in_flight = True
        self._consecutive_nudges += 1
        self._turn_start_ts = time.perf_counter()
        self._first_media_sent_for_turn = False
        self._model_generating = True
        self._awaiting_model_reply = True
        self._last_avatar_idle_ts = time.monotonic()

        nudge_prompts = [
            (
                "The employee has been silent for ten seconds. Speak aloud warmly in one brief Indian English "
                "sentence to check in and invite them to ask about leave, hybrid work, EPF, or any HR policy."
            ),
            (
                "The employee is still quiet after another ten seconds. Speak aloud a short friendly reminder "
                "that you are here whenever they are ready to discuss appraisals, POSH, gratuity, or benefits."
            ),
            (
                "The employee remains quiet. Briefly say aloud that you will stay standing by quietly until they have a question."
            ),
        ]
        prompt = nudge_prompts[min(self._consecutive_nudges - 1, len(nudge_prompts) - 1)]

        await self._send_client_json(
            {
                "type": "dead_air_nudge",
                "nudge_count": self._consecutive_nudges,
                "manual": manual,
                "threshold_s": DEAD_AIR_NUDGE_SECONDS,
            }
        )
        # Use clientContent(turnComplete=True) so Gemini 3.8 Live reliably speaks aloud in both Prosodia and VAD modes
        await self._send_gemini_frame(
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": prompt}]}],
                    "turnComplete": True,
                }
            }
        )

    async def _dead_air_watchdog(self) -> None:
        """Monitor continuous user silence after avatar becomes idle; nudge after > 10.0s."""
        while not self._closed:
            await asyncio.sleep(0.25)
            if (
                self.gemini is None
                or not self.dead_air_enabled
                or self.avatar_speaking
                or self._nudge_in_flight
                or self.prosodia.state in ("speaking", "backchannel_probe")
            ):
                continue

            now = time.monotonic()
            idle_anchor = max(self._last_user_activity_ts, self._last_avatar_idle_ts)
            elapsed = max(0.0, now - idle_anchor)

            await self._send_client_json(
                {
                    "type": "dead_air_tick",
                    "elapsed_s": round(elapsed, 2),
                    "threshold_s": DEAD_AIR_NUDGE_SECONDS,
                    "nudges_sent": self._consecutive_nudges,
                    "max_nudges": DEAD_AIR_MAX_CONSECUTIVE_NUDGES,
                }
            )

            if (
                elapsed >= DEAD_AIR_NUDGE_SECONDS
                and self._consecutive_nudges < DEAD_AIR_MAX_CONSECUTIVE_NUDGES
            ):
                await self._send_dead_air_nudge(manual=False)

    async def close(self) -> None:
        self._closed = True
        self._ready_event.set()
        for task in (self._recv_task, self._dead_air_task):
            if task and not task.done():
                task.cancel()
        if self.gemini is not None:
            try:
                await self.gemini.ws.close()
            except Exception:
                pass
            self.gemini = None
