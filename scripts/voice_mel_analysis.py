"""Reproducible 128-band Log-Mel Spectrogram & Prosodic Voice Matching Script for Gemini 3.8 Live (en-IN).

Compares an Indian English female reference audio clip (IIT Madras IndicTTS) against all 14 official
female prebuilt voices of `gemini-3.8-live` on Google Cloud Gemini Enterprise Agent Platform.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from pathlib import Path

import google.auth
import google.auth.transport.requests
import librosa
import librosa.display
import matplotlib
import numpy as np
import soundfile as sf
import websockets
from dotenv import load_dotenv
from scipy.spatial.distance import cosine

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PROJECT_ID = os.environ["GOOGLE_CLOUD_PROJECT"]
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "asia-south1")
MODEL_ID = "gemini-3.8-live"
URI = f"wss://{LOCATION}-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
MODEL_RESOURCE = f"projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{MODEL_ID}"

FEMALE_VOICES = [
    ("Achernar", "Soft"),
    ("Aoede", "Breezy"),
    ("Autonoe", "Bright"),
    ("Callirrhoe", "Easy-going"),
    ("Despina", "Smooth"),
    ("Erinome", "Clear"),
    ("Gacrux", "Mature"),
    ("Kore", "Firm"),
    ("Laomedeia", "Upbeat"),
    ("Leda", "Youthful"),
    ("Pulcherrima", "Forward"),
    ("Sulafat", "Warm"),
    ("Vindemiatrix", "Gentle"),
    ("Zephyr", "Bright"),
]

PROMPT_TEXT = (
    "Welcome to our HR Policy Desk. Under the updated maternity and flexible work policy, "
    "employees receive twenty-six weeks of paid leave along with structured hybrid transition support. "
    "Please let me know which policy detail you would like to explore today."
)


def analyze_wav(path: Path) -> dict:
    y, sr = librosa.load(str(path), sr=24000)
    y_trim, _ = librosa.effects.trim(y, top_db=28)
    if len(y_trim) < sr * 0.5:
        y_trim = y
    y_norm = y_trim / (float(np.sqrt(np.mean(y_trim**2) + 1e-12)) + 1e-9) * 0.1

    S = librosa.feature.melspectrogram(
        y=y_norm, sr=sr, n_fft=2048, hop_length=256, n_mels=128, fmin=60, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    mel_mean = np.mean(S_db, axis=1)
    mel_std = np.std(S_db, axis=1)

    mfcc = librosa.feature.mfcc(S=S_db, n_mfcc=20)
    mfcc_mean = np.mean(mfcc[1:], axis=1)

    f0, voiced, _ = librosa.pyin(y_norm, fmin=85, fmax=420, sr=sr)
    vf0 = f0[voiced & ~np.isnan(f0)]
    f0_med = float(np.median(vf0)) if len(vf0) else 0.0
    if len(vf0) > 5:
        semi = 12.0 * np.log2(vf0 / f0_med)
        f0_iqr_st = float(np.percentile(semi, 75) - np.percentile(semi, 25))
    else:
        f0_iqr_st = 0.0

    cent = float(np.median(librosa.feature.spectral_centroid(y=y_norm, sr=sr)))
    frame_rms = librosa.feature.rms(y=y_norm, hop_length=256)[0]
    active_rms = frame_rms[frame_rms > np.percentile(frame_rms, 15)]
    dyn_db = float(
        20 * np.log10((np.percentile(active_rms, 90) + 1e-9) / (np.percentile(active_rms, 10) + 1e-9))
    )

    return {
        "duration_s": round(len(y_trim) / sr, 2),
        "f0_median_hz": round(f0_med, 1),
        "f0_iqr_semitones": round(f0_iqr_st, 2),
        "spectral_centroid_hz": round(cent, 1),
        "dynamic_range_db": round(dyn_db, 2),
        "_S_db": S_db,
        "_mel_mean": mel_mean,
        "_mel_std": mel_std,
        "_mfcc_mean": mfcc_mean,
    }


async def synthesize_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(google.auth.transport.requests.Request())
    headers = {"Authorization": f"Bearer {creds.token}"}
    sem = asyncio.Semaphore(5)

    async def synth_one(voice_name: str) -> None:
        async with sem:
            t0 = time.perf_counter()
            async with websockets.connect(URI, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "setup": {
                                "model": MODEL_RESOURCE,
                                "generationConfig": {
                                    "responseModalities": ["AUDIO"],
                                    "temperature": 0.8,
                                    "speechConfig": {
                                        "languageCode": "en-IN",
                                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}},
                                    },
                                },
                                "systemInstruction": {
                                    "parts": [
                                        {
                                            "text": (
                                                "You are Meera, a warm senior Indian CHRO advisor speaking natural Indian English. "
                                                "RESPOND IN ENGLISH (INDIA). YOU MUST RESPOND UNMISTAKABLY IN NATURAL INDIAN ENGLISH."
                                            )
                                        }
                                    ]
                                },
                            }
                        }
                    )
                )
                await ws.recv()
                await ws.send(
                    json.dumps(
                        {
                            "clientContent": {
                                "turns": [{"role": "user", "parts": [{"text": f"Please say warmly: {PROMPT_TEXT}"}]}],
                                "turnComplete": True,
                            }
                        }
                    )
                )
                pcm = bytearray()
                async for raw in ws:
                    d = json.loads(raw)
                    sc = d.get("serverContent") or {}
                    for p in (sc.get("modelTurn") or {}).get("parts", []):
                        if "inlineData" in p and "audio" in p["inlineData"].get("mimeType", ""):
                            pcm.extend(base64.b64decode(p["inlineData"]["data"]))
                    if sc.get("turnComplete"):
                        break
            if pcm:
                arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                sf.write(str(out_dir / f"{voice_name}.wav"), arr, 24000, subtype="PCM_16")
                print(f"Synthesized {voice_name:14s}: {len(arr)/24000:.2f}s ({time.perf_counter()-t0:.1f}s)")

    await asyncio.gather(*(synth_one(v) for v, _ in FEMALE_VOICES))


def main() -> None:
    ref_wav = ROOT / "analysis" / "reference_en_IN_female.wav"
    voices_dir = ROOT / "analysis" / "voices"
    if not ref_wav.exists():
        raise FileNotFoundError(f"Place a 24 kHz mono Indian English female reference WAV at {ref_wav}")

    asyncio.run(synthesize_all(voices_dir))
    ref = analyze_wav(ref_wav)

    results = []
    for voice_name, trait in FEMALE_VOICES:
        wav_path = voices_dir / f"{voice_name}.wav"
        if not wav_path.exists():
            continue
        feat = analyze_wav(wav_path)
        mel_rmse = float(np.sqrt(np.mean((ref["_mel_mean"] - feat["_mel_mean"]) ** 2)))
        mel_score = max(0.0, 100.0 * (1.0 - mel_rmse / 18.0))
        mfcc_cos = 1.0 - float(cosine(ref["_mfcc_mean"], feat["_mfcc_mean"]))
        mfcc_score = max(0.0, min(100.0, (mfcc_cos + 0.2) / 1.2 * 100.0))
        f0_diff_st = abs(12.0 * np.log2((feat["f0_median_hz"] + 1e-6) / (ref["f0_median_hz"] + 1e-6)))
        f0_score = max(0.0, 100.0 * np.exp(-0.22 * f0_diff_st))
        expr_diff = abs(feat["f0_iqr_semitones"] - ref["f0_iqr_semitones"]) / max(ref["f0_iqr_semitones"], 1.0)
        dyn_diff = abs(feat["dynamic_range_db"] - ref["dynamic_range_db"]) / max(ref["dynamic_range_db"], 1.0)
        expr_score = max(0.0, 100.0 * (1.0 - 0.5 * (expr_diff + dyn_diff)))
        cent_diff = abs(feat["spectral_centroid_hz"] - ref["spectral_centroid_hz"]) / ref["spectral_centroid_hz"]
        tone_score = max(0.0, 100.0 * (1.0 - cent_diff))

        composite = 0.35 * mel_score + 0.25 * mfcc_score + 0.20 * f0_score + 0.10 * expr_score + 0.10 * tone_score
        results.append(
            {
                "voice_name": voice_name,
                "trait": trait,
                "composite_score": round(composite, 2),
                "mel_rmse_db": round(mel_rmse, 2),
                "mel_score": round(mel_score, 1),
                "mfcc_cosine": round(mfcc_cos, 4),
                "f0_median_hz": feat["f0_median_hz"],
                "f0_diff_semitones": round(f0_diff_st, 2),
                "f0_iqr_semitones": feat["f0_iqr_semitones"],
                "spectral_centroid_hz": feat["spectral_centroid_hz"],
                "dynamic_range_db": feat["dynamic_range_db"],
                "duration_s": feat["duration_s"],
            }
        )

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    report = {
        "reference": {k: v for k, v in ref.items() if not k.startswith("_")},
        "selected_voice": results[0]["voice_name"],
        "selected_trait": results[0]["trait"],
        "ranked_voices": results,
    }
    (ROOT / "analysis" / "voice_analysis_report.json").write_text(json.dumps(report, indent=2))
    print(f"Top matched en-IN voice: {results[0]['voice_name']} ({results[0]['composite_score']}/100)")


if __name__ == "__main__":
    main()
