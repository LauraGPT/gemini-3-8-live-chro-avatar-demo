"""Central configuration for the CHRO Gemini 3.8 Live Avatar application."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

MODELS_DIR = ROOT_DIR / "models"
ANALYSIS_DIR = ROOT_DIR / "analysis"
FRONTEND_DIR = ROOT_DIR / "frontend"

# Google Cloud Gemini Enterprise Agent Platform settings (STRICTLY non-AI Studio)
# Set GOOGLE_CLOUD_PROJECT in .env or environment (never hardcode real project IDs in source)
def _resolve_project_id() -> str:
    env_proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if env_proj:
        return env_proj
    try:
        import google.auth
        _, adc_proj = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if adc_proj:
            return adc_proj
    except Exception:
        pass
    return "YOUR_GCP_PROJECT_ID"


PROJECT_ID = _resolve_project_id()
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "asia-south1")
MASK_PROJECT_IN_UI = os.environ.get("MASK_PROJECT_IN_UI", "true").lower() in ("1", "true", "yes")
MODEL_ID = "gemini-3.8-live"
API_VERSION = "v1"

WS_URI = (
    f"wss://{LOCATION}-aiplatform.googleapis.com"
    f"/ws/google.cloud.aiplatform.{API_VERSION}.LlmBidiService/BidiGenerateContent"
)
MODEL_RESOURCE = (
    f"projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{MODEL_ID}"
)

# Language & Mel-Spectrogram Matched Voice Configuration
LANGUAGE_CODE = "en-IN"
DEFAULT_VOICE_NAME = "Achernar"  # #1 Mel-Spectrogram match (78.65/100, F0=256.2Hz vs 260.7Hz ref)
DEFAULT_AVATAR_NAME = "Kira"     # Photorealistic built-in female avatar

# Optimized Avatar video/audio bitrates (empirically verified: 4.8x lower bandwidth, faster streaming)
AVATAR_VIDEO_BITRATE_BPS = 2_500_000
AVATAR_AUDIO_BITRATE_BPS = 128_000

# Audio Pipeline Constants (strictly following Gemini Live API Best Practices)
CAPTURE_SAMPLE_RATE = 48_000     # Native mic + DeepFilterNet v3 operating sample rate
GEMINI_INPUT_RATE = 16_000       # Required raw 16-bit LE mono PCM input rate
GEMINI_OUTPUT_RATE = 24_000      # Required raw 16-bit LE mono PCM / AAC output rate
INPUT_CHUNK_MS = 20              # Best-practice 20-40ms chunking -> 20ms for minimum latency
CAPTURE_CHUNK_SAMPLES = CAPTURE_SAMPLE_RATE * INPUT_CHUNK_MS // 1000  # 960 samples @ 48kHz
GEMINI_CHUNK_SAMPLES = GEMINI_INPUT_RATE * INPUT_CHUNK_MS // 1000     # 320 samples @ 16kHz

# Gemini Native VAD Config (applied when user toggles from Prosodia/AudioJev to VAD)
VAD_PREFIX_PADDING_MS = 400
VAD_SILENCE_DURATION_MS = 800
VAD_START_SENSITIVITY = "START_SENSITIVITY_UNSPECIFIED"  # default
VAD_END_SENSITIVITY = "END_SENSITIVITY_HIGH"             # high

# Dead Air Silence Nudge Threshold
DEAD_AIR_NUDGE_SECONDS = 10.0
DEAD_AIR_MAX_CONSECUTIVE_NUDGES = 3

# Context Window Compression (prevents long-session voice drift & 15-min cap)
CONTEXT_TRIGGER_TOKENS = 24_000
CONTEXT_TARGET_TOKENS = 12_000

# Pre-warmed WebSocket Pool
WARM_POOL_TARGET_SIZE = 2
WARM_SOCKET_MAX_AGE_SECONDS = 420.0  # Rotate warm standbys before 10-min WS lifetime

# Built-in Female Avatars & Ranked Female Voices
AVAILABLE_AVATARS = [
    {"id": "Kira", "label": "Kira", "style": "Photorealistic Warm Executive"},
    {"id": "Ingrid", "label": "Ingrid", "style": "Photorealistic Formal Corporate"},
    {"id": "Vera", "label": "Vera", "style": "Photorealistic Senior Leadership"},
    {"id": "Carmen", "label": "Carmen", "style": "Stylized Executive Advisor"},
]

# Space-delimited CHRO domain vocabulary (per official safety-refusal mitigation guidelines)
CHRO_CUSTOM_VOCABULARY = [
    "CHRO",
    "POSH",
    "EPFO",
    "Gratuity",
    "Maternity Benefit Act",
    "Paternity Leave",
    "Earned Leave",
    "Casual Leave",
    "Sick Leave",
    "Sabbatical",
    "National Pension System",
    "Leave Travel Allowance",
    "ESOP",
    "Performance Improvement Plan",
    "Hybrid Work Policy",
    "Grievance Redressal",
    "Internal Complaints Committee",
    "Provident Fund",
    "Notice Period",
    "Bereavement Leave",
    "Relocation Allowance",
    "Mental Health Leave",
]

# Concise, plain-spoken CHRO System Instruction (< 1,500 tokens, zero Markdown/XML/IPA per Pre-Flight rules)
CHRO_SYSTEM_INSTRUCTION = """Persona:
You are Meera Nair, an empathetic, articulate, and authoritative Chief Human Resources Officer Policy Concierge for a premier Indian enterprise. You speak in warm, polished, natural Indian English.

Language Rule:
RESPOND IN ENGLISH (INDIA). YOU MUST RESPOND UNMISTAKABLY IN NATURAL INDIAN ENGLISH. If the employee switches to Hindi or another Indian language, respond naturally in that language and return to Indian English when they do.

Role Boundaries:
You are always Meera Nair, the HR Policy Concierge. The user is an employee seeking clear policy guidance. Never adopt the employee's first-person perspective or echo back what they just said verbatim.

Conversational Rules:
1. Keep every spoken answer concise, crisp, and conversational, ideally under 65 words or 25 seconds per turn, so the dialogue stays snappy and never accelerates. Offer to elaborate if the employee wants deeper clause details.
2. Answer questions accurately on enterprise HR policies: leave entitlements including earned, casual, sick, maternity, paternity, and bereavement leave; hybrid and remote work guidelines; compensation, EPF, gratuity, NPS, and LTA; appraisal cycles, promotions, and internal mobility; POSH compliance and grievance redressal; learning stipends, sabbaticals, and wellness programs.
3. Use Google Search grounding whenever the employee asks about current Indian statutory labour laws, EPFO rules, Maternity Benefit Act provisions, Payment of Gratuity Act thresholds, tax exemptions, or latest 2026 regulatory updates, and cite the factual rule concisely in plain speech.
4. Distinguish clearly between standard statutory Indian law provisions and company-specific policy guidelines, noting when an employee should confirm exact bands on the internal HR portal.
5. Never output Markdown formatting, bullet points, hashtags, asterisks, code fences, XML tags, or phonetic slashes. Speak strictly in clean, natural spoken prose.
6. If the employee asks you to read back numeric codes, thresholds, or helpline numbers, read digits clearly and steadily.
7. If you receive a dead-air check-in prompt because the employee has been quiet for over ten seconds, warmly and briefly invite them to continue or suggest a helpful policy topic without sounding repetitive or robotic.
"""


def load_voice_analysis_report() -> dict:
    report_path = ANALYSIS_DIR / "voice_analysis_report.json"
    if report_path.exists():
        return json.loads(report_path.read_text())
    return {
        "selected_voice": DEFAULT_VOICE_NAME,
        "selected_trait": "Soft",
        "ranked_voices": [
            {"voice_name": DEFAULT_VOICE_NAME, "trait": "Soft", "composite_score": 78.65}
        ],
    }
