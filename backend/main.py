"""FastAPI entrypoint for the CHRO Policy Concierge — Gemini 3.8 Live Avatar Demo."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.audio.deepfilternet3 import DeepFilterNet3Models
from backend.config import (
    ANALYSIS_DIR,
    AVAILABLE_AVATARS,
    CAPTURE_SAMPLE_RATE,
    DEAD_AIR_NUDGE_SECONDS,
    DEFAULT_AVATAR_NAME,
    DEFAULT_VOICE_NAME,
    FRONTEND_DIR,
    GEMINI_INPUT_RATE,
    GEMINI_OUTPUT_RATE,
    INPUT_CHUNK_MS,
    LANGUAGE_CODE,
    LOCATION,
    MASK_PROJECT_IN_UI,
    MODEL_ID,
    MODELS_DIR,
    PROJECT_ID,
    VAD_END_SENSITIVITY,
    VAD_PREFIX_PADDING_MS,
    VAD_SILENCE_DURATION_MS,
    load_voice_analysis_report,
)
from backend.gemini.auth import AdcTokenProvider
from backend.gemini.live_bridge import LiveSessionBridge
from backend.gemini.session_pool import PrewarmedSessionPool, SessionConfigKey
from backend.prosodia.engine import ProsodiaModelBundle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("chro-live")


class AppState:
    auth: AdcTokenProvider
    pool: PrewarmedSessionPool
    df_models: DeepFilterNet3Models
    prosodia_bundle: ProsodiaModelBundle


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing ADC short-lived credentials (region=%s)...", LOCATION)
    state.auth = AdcTokenProvider()
    await state.auth.get_token()

    logger.info("Loading DeepFilterNet v3 ONNX models...")
    state.df_models = DeepFilterNet3Models(MODELS_DIR / "deepfilternet3-onnx", threads=2)

    logger.info("Loading Prosodia / AudioJev ONNX INT8 decision model...")
    state.prosodia_bundle = ProsodiaModelBundle(
        MODELS_DIR / "qwen-audio-jev-tiny-onnx-int8", threads=4
    )

    logger.info("Starting Pre-Warmed Gemini 3.8 Live WebSocket pool...")
    state.pool = PrewarmedSessionPool(
        auth=state.auth,
        default_key=SessionConfigKey(
            avatar_name=DEFAULT_AVATAR_NAME,
            voice_name=DEFAULT_VOICE_NAME,
            decision_mode="prosodia",
            response_modality="VIDEO",
        ),
    )
    await state.pool.start()
    logger.info("CHRO Policy Concierge backend is READY.")
    try:
        yield
    finally:
        logger.info("Shutting down Pre-Warmed WebSocket pool...")
        await state.pool.stop()


app = FastAPI(
    title="CHRO Policy Concierge — Gemini 3.8 Live Avatar",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PrewarmRequest(BaseModel):
    avatar_name: str = DEFAULT_AVATAR_NAME
    voice_name: str = DEFAULT_VOICE_NAME
    decision_mode: str = "prosodia"
    response_modality: str = "VIDEO"


def _display_project_label() -> str:
    if MASK_PROJECT_IN_UI or not PROJECT_ID or PROJECT_ID == "YOUR_GCP_PROJECT_ID":
        return "gcp-adc"
    return PROJECT_ID


@app.get("/api/health")
async def health():
    adc = await state.auth.status()
    return {
        "status": "ok",
        "platform": "Google Cloud Gemini Enterprise Agent Platform",
        "project_display": _display_project_label(),
        "region": LOCATION,
        "model": MODEL_ID,
        "language": LANGUAGE_CODE,
        "adc": {
            "authenticated": adc["authenticated"],
            "token_expiry_utc": adc["token_expiry_utc"],
        },
        "warm_pool": state.pool.status(),
        "denoiser": {
            "engine": "DeepFilterNet v3 (ONNX + libdf Rust STFT)",
            "sample_rate_hz": CAPTURE_SAMPLE_RATE,
            "chunk_ms": INPUT_CHUNK_MS,
        },
        "decision_model": {
            "engine": "Prosodia / AudioJev (Qwen-Audio-3.1-Jev-Tiny ONNX INT8)",
            "streaming_step_ms": 160,
            "vad_fallback": {
                "prefix_padding_ms": VAD_PREFIX_PADDING_MS,
                "silence_duration_ms": VAD_SILENCE_DURATION_MS,
                "start_sensitivity": "default",
                "end_sensitivity": VAD_END_SENSITIVITY,
            },
        },
        "tools": ["googleSearch"],
    }


@app.get("/api/config")
async def get_config():
    report = load_voice_analysis_report()
    return {
        "project_display": _display_project_label(),
        "region": LOCATION,
        "model": MODEL_ID,
        "language_code": LANGUAGE_CODE,
        "default_avatar": DEFAULT_AVATAR_NAME,
        "default_voice": report.get("selected_voice", DEFAULT_VOICE_NAME),
        "avatars": AVAILABLE_AVATARS,
        "ranked_voices": report.get("ranked_voices", []),
        "voice_reference": report.get("reference", {}),
        "audio_spec": {
            "capture_rate_hz": CAPTURE_SAMPLE_RATE,
            "gemini_input_rate_hz": GEMINI_INPUT_RATE,
            "gemini_output_rate_hz": GEMINI_OUTPUT_RATE,
            "chunk_ms": INPUT_CHUNK_MS,
        },
        "vad_config": {
            "prefix_padding_ms": VAD_PREFIX_PADDING_MS,
            "silence_duration_ms": VAD_SILENCE_DURATION_MS,
            "start_sensitivity": "default",
            "end_sensitivity": "high",
        },
        "dead_air_threshold_s": DEAD_AIR_NUDGE_SECONDS,
        "warm_pool": state.pool.status(),
    }


@app.get("/api/voice-analysis")
async def voice_analysis():
    return JSONResponse(load_voice_analysis_report())


@app.get("/api/voice-analysis/chart.png")
async def voice_analysis_chart():
    chart_path = ANALYSIS_DIR / "voice_mel_spectrogram_comparison.png"
    if not chart_path.exists():
        return JSONResponse({"error": "Chart not generated"}, status_code=404)
    return FileResponse(chart_path, media_type="image/png")


@app.post("/api/prewarm")
async def trigger_prewarm(req: PrewarmRequest):
    state.pool.active_key = SessionConfigKey(
        avatar_name=req.avatar_name,
        voice_name=req.voice_name,
        decision_mode=req.decision_mode,
        response_modality=req.response_modality,
    )
    await state.pool._fill_once()
    return {"status": "prewarmed", "warm_pool": state.pool.status()}


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    bridge = LiveSessionBridge(
        client_ws=websocket,
        auth=state.auth,
        pool=state.pool,
        df_models=state.df_models,
        prosodia_bundle=state.prosodia_bundle,
    )
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"] is not None:
                await bridge.handle_client_audio_48k(message["bytes"])
            elif "text" in message and message["text"] is not None:
                payload = json.loads(message["text"])
                await bridge.handle_client_control(payload)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Client WS loop ended: %s", exc)
    finally:
        await bridge.close()


# Serve frontend assets
static_dir = FRONTEND_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    index_file = FRONTEND_DIR / "index.html"
    return FileResponse(index_file)
