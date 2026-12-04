"""Pre-warmed WebSocket session pool & setup builder for Gemini 3.8 Live (asia-south1)."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

from backend.config import (
    AVATAR_AUDIO_BITRATE_BPS,
    AVATAR_VIDEO_BITRATE_BPS,
    CHRO_CUSTOM_VOCABULARY,
    CHRO_SYSTEM_INSTRUCTION,
    CONTEXT_TARGET_TOKENS,
    CONTEXT_TRIGGER_TOKENS,
    DEFAULT_AVATAR_NAME,
    DEFAULT_VOICE_NAME,
    LANGUAGE_CODE,
    MODEL_RESOURCE,
    VAD_END_SENSITIVITY,
    VAD_PREFIX_PADDING_MS,
    VAD_SILENCE_DURATION_MS,
    VAD_START_SENSITIVITY,
    WARM_POOL_TARGET_SIZE,
    WARM_SOCKET_MAX_AGE_SECONDS,
    WS_URI,
)
from backend.gemini.auth import AdcTokenProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionConfigKey:
    avatar_name: str = DEFAULT_AVATAR_NAME
    voice_name: str = DEFAULT_VOICE_NAME
    decision_mode: str = "prosodia"  # "prosodia" | "vad"
    response_modality: str = "VIDEO"  # "VIDEO" (Live Avatar) | "AUDIO"


@dataclass
class WarmSession:
    ws: ClientConnection
    config_key: SessionConfigKey
    session_id: str
    created_at: float
    connect_ms: float
    setup_ms: float
    init_segment: bytes | None = None
    drainer_task: asyncio.Task | None = None
    idle_frames_drained: int = 0

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.created_at

    @property
    def is_fresh(self) -> bool:
        try:
            state_name = getattr(self.ws.state, "name", "")
            is_open = state_name == "OPEN"
        except Exception:
            is_open = False
        return is_open and self.age_seconds < WARM_SOCKET_MAX_AGE_SECONDS

    async def stop_drainer(self) -> None:
        if self.drainer_task and not self.drainer_task.done():
            self.drainer_task.cancel()
            try:
                await self.drainer_task
            except asyncio.CancelledError:
                pass
            self.drainer_task = None


def build_setup_payload(
    key: SessionConfigKey,
    resumption_handle: str | None = None,
    custom_avatar_b64: str | None = None,
    custom_avatar_mime: str | None = None,
) -> dict[str, Any]:
    """Construct an official Gemini 3.8 Live BidiGenerateContentSetup JSON frame.

    Strictly follows Google Cloud Gemini Enterprise Agent Platform best practices:
      - No legacy `enableAffectiveDialog` or `proactivity` fields (default-on in 3.8 Live)
      - Only `googleSearch` tool attached (no other tools)
      - `temperature: 0.8` (>= 0.7 to prevent tonal humming)
      - Explicit `speechConfig.languageCode = "en-IN"` + Mel-matched female `voiceName`
      - `contextWindowCompression` + `sessionResumption.transparent = True`
      - `realtimeInputConfig.turnCoverage = "TURN_INCLUDES_ONLY_ACTIVITY"`
      - Prosodia mode: `automaticActivityDetection.disabled = True` (manual ActivityStart/End)
      - VAD mode: prefix_padding 400ms, silence_duration 800ms, start default, end high
    """
    generation_config: dict[str, Any] = {
        "responseModalities": [key.response_modality],
        "temperature": 0.8,
        "speechConfig": {
            "languageCode": LANGUAGE_CODE,
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": key.voice_name,
                }
            },
        },
    }

    if key.decision_mode == "vad":
        vad_cfg: dict[str, Any] = {
            "disabled": False,
            "prefixPaddingMs": VAD_PREFIX_PADDING_MS,
            "silenceDurationMs": VAD_SILENCE_DURATION_MS,
            "startOfSpeechSensitivity": VAD_START_SENSITIVITY,
            "endOfSpeechSensitivity": VAD_END_SENSITIVITY,
        }
        explicit_vad = True
    else:
        # Prosodia (AudioJev) controls utterance boundaries & backchannel gating
        vad_cfg = {"disabled": True}
        explicit_vad = False

    session_resumption: dict[str, Any] = {"transparent": True}
    if resumption_handle:
        session_resumption["handle"] = resumption_handle

    setup: dict[str, Any] = {
        "model": MODEL_RESOURCE,
        "generationConfig": generation_config,
        "systemInstruction": {
            "parts": [{"text": CHRO_SYSTEM_INSTRUCTION}],
        },
        # ONLY Grounding with Google Search tool (per Component #7)
        "tools": [{"googleSearch": {}}],
        "realtimeInputConfig": {
            "automaticActivityDetection": vad_cfg,
            "turnCoverage": "TURN_INCLUDES_ONLY_ACTIVITY",
        },
        "explicitVadSignal": explicit_vad,
        "inputAudioTranscription": {
            "languageCodes": [LANGUAGE_CODE],
            "customVocabulary": CHRO_CUSTOM_VOCABULARY,
        },
        "outputAudioTranscription": {
            "languageCodes": [LANGUAGE_CODE],
        },
        "sessionResumption": session_resumption,
        "contextWindowCompression": {
            "triggerTokens": CONTEXT_TRIGGER_TOKENS,
            "slidingWindow": {"targetTokens": CONTEXT_TARGET_TOKENS},
        },
    }

    if key.response_modality == "VIDEO":
        if custom_avatar_b64:
            setup["avatarConfig"] = {
                "customizedAvatar": {
                    "imageData": custom_avatar_b64,
                    "imageMimeType": custom_avatar_mime or "png",
                },
                "videoBitrateBps": AVATAR_VIDEO_BITRATE_BPS,
                "audioBitrateBps": AVATAR_AUDIO_BITRATE_BPS,
            }
        else:
            setup["avatarConfig"] = {
                "avatarName": key.avatar_name,
                "videoBitrateBps": AVATAR_VIDEO_BITRATE_BPS,
                "audioBitrateBps": AVATAR_AUDIO_BITRATE_BPS,
            }

    return {"setup": setup}


async def open_gemini_live_socket(
    auth: AdcTokenProvider,
    key: SessionConfigKey,
    resumption_handle: str | None = None,
    custom_avatar_b64: str | None = None,
    custom_avatar_mime: str | None = None,
) -> WarmSession:
    """Open, authenticate, and complete setup handshake with Gemini 3.8 Live."""
    token = await auth.get_token()
    headers = {"Authorization": f"Bearer {token}"}

    t0 = time.perf_counter()
    ws = await websockets.connect(
        WS_URI,
        additional_headers=headers,
        max_size=32 * 1024 * 1024,
        ping_interval=None,
        open_timeout=20,
        close_timeout=2,
    )
    t_conn = time.perf_counter()

    payload = build_setup_payload(
        key,
        resumption_handle=resumption_handle,
        custom_avatar_b64=custom_avatar_b64,
        custom_avatar_mime=custom_avatar_mime,
    )
    await ws.send(json.dumps(payload))

    # Gate strictly on BidiGenerateContentSetupComplete
    session_id = ""
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
        msg = json.loads(raw)
        if "setupComplete" in msg:
            session_id = msg["setupComplete"].get("sessionId", "")
            break

    t_setup = time.perf_counter()
    return WarmSession(
        ws=ws,
        config_key=key,
        session_id=session_id,
        created_at=time.monotonic(),
        connect_ms=round((t_conn - t0) * 1000.0, 1),
        setup_ms=round((t_setup - t_conn) * 1000.0, 1),
    )


class PrewarmedSessionPool:
    """Maintains pre-warmed, setupComplete-verified Gemini 3.8 Live WebSocket sessions."""

    def __init__(
        self,
        auth: AdcTokenProvider,
        default_key: SessionConfigKey | None = None,
        target_size: int = WARM_POOL_TARGET_SIZE,
    ) -> None:
        self.auth = auth
        self.active_key = default_key or SessionConfigKey()
        self.target_size = target_size
        self._pool: list[WarmSession] = []
        self._lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.total_warm_hits = 0
        self.total_cold_opens = 0

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._maintain_loop(), name="gemini-warm-pool")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        async with self._lock:
            for item in self._pool:
                try:
                    await item.ws.close()
                except Exception:
                    pass
            self._pool.clear()

    async def _drain_standby(self, sess: WarmSession) -> None:
        """Keep pre-warmed VIDEO sockets at the exact live edge by caching ftyp+moov and discarding stale idle frames."""
        try:
            while sess.is_fresh:
                raw = await sess.ws.recv()
                msg = json.loads(raw)
                sc = msg.get("serverContent") or {}
                mt = sc.get("modelTurn") or {}
                for part in mt.get("parts", []) or []:
                    inline = part.get("inlineData") or {}
                    if "video/mp4" in (inline.get("mimeType") or "") and inline.get("data"):
                        chunk = base64.b64decode(inline["data"])
                        if len(chunk) >= 8 and chunk[4:8] in (b"ftyp", b"moov"):
                            sess.init_segment = chunk
                        else:
                            sess.idle_frames_drained += 1
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _prune_stale(self) -> None:
        fresh: list[WarmSession] = []
        stale: list[WarmSession] = []
        for s in self._pool:
            if s.is_fresh and s.config_key == self.active_key:
                fresh.append(s)
            else:
                stale.append(s)
        self._pool = fresh
        for s in stale:
            asyncio.create_task(self._close_quietly(s))

    @staticmethod
    async def _close_quietly(sess: WarmSession) -> None:
        try:
            await sess.stop_drainer()
            await asyncio.wait_for(sess.ws.close(), timeout=1.5)
        except Exception:
            pass

    async def _fill_once(self) -> None:
        async with self._lock:
            await self._prune_stale()
            needed = max(0, self.target_size - len(self._pool))
            key = self.active_key

        for _ in range(needed):
            if self._stop.is_set():
                return
            try:
                sess = await open_gemini_live_socket(self.auth, key)
                async with self._lock:
                    if key == self.active_key and len(self._pool) < self.target_size:
                        if key.response_modality == "VIDEO":
                            sess.drainer_task = asyncio.create_task(self._drain_standby(sess))
                        self._pool.append(sess)
                        logger.info(
                            "Pre-warmed Gemini 3.8 Live WS ready (session=%s, conn=%.0fms, setup=%.0fms, pool=%d)",
                            sess.session_id,
                            sess.connect_ms,
                            sess.setup_ms,
                            len(self._pool),
                        )
                    else:
                        asyncio.create_task(self._close_quietly(sess))
            except Exception as exc:
                logger.warning("Pre-warm attempt failed: %s", exc)
                await asyncio.sleep(3.0)

    async def _maintain_loop(self) -> None:
        while not self._stop.is_set():
            await self._fill_once()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                pass

    async def acquire(
        self,
        key: SessionConfigKey,
        resumption_handle: str | None = None,
        custom_avatar_b64: str | None = None,
        custom_avatar_mime: str | None = None,
        update_default_key: bool = True,
    ) -> tuple[WarmSession, bool]:
        """Claim a pre-warmed session (0 ms handshake) or open fresh if config differs."""
        if not resumption_handle and not custom_avatar_b64:
            async with self._lock:
                await self._prune_stale()
                for idx, item in enumerate(self._pool):
                    if item.config_key == key and item.is_fresh:
                        claimed = self._pool.pop(idx)
                        await claimed.stop_drainer()
                        self.total_warm_hits += 1
                        # Immediately replenish in background
                        asyncio.create_task(self._fill_once())
                        return claimed, True

        self.total_cold_opens += 1
        sess = await open_gemini_live_socket(
            self.auth,
            key,
            resumption_handle=resumption_handle,
            custom_avatar_b64=custom_avatar_b64,
            custom_avatar_mime=custom_avatar_mime,
        )
        # Only rotate warm pool key when explicitly starting a new default configuration
        if update_default_key and not custom_avatar_b64:
            self.active_key = key
            asyncio.create_task(self._fill_once())
        return sess, False

    def status(self) -> dict[str, Any]:
        ready = [s for s in self._pool if s.is_fresh]
        return {
            "ready_count": len(ready),
            "target_size": self.target_size,
            "active_config": {
                "avatar_name": self.active_key.avatar_name,
                "voice_name": self.active_key.voice_name,
                "decision_mode": self.active_key.decision_mode,
                "response_modality": self.active_key.response_modality,
            },
            "warm_hits": self.total_warm_hits,
            "cold_opens": self.total_cold_opens,
            "standby_sessions": [
                {
                    "session_id": s.session_id,
                    "age_s": round(s.age_seconds, 1),
                    "connect_ms": s.connect_ms,
                    "setup_ms": s.setup_ms,
                }
                for s in ready
            ],
        }
