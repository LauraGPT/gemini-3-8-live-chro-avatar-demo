"""Live multi-turn spoken voice (Turn 1 -> Turn 2 voice -> Turn 3 voice -> 10s silence nudge spoken reply) verification."""
from __future__ import annotations

import asyncio
import json
import subprocess
import time

import librosa
import numpy as np
import websockets


def make_spoken_wav_48k(text: str, out_wav: str) -> np.ndarray:
    aiff = out_wav + ".aiff"
    subprocess.run(["say", "-o", aiff, text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", aiff, "-ar", "48000", "-ac", "1", "-sample_fmt", "s16", out_wav],
        check=True,
    )
    y, _ = librosa.load(out_wav, sr=48000)
    # Add 0.4s quiet lead + 1.2s trailing silence so Prosodia/AudioJev detects clean onset and turn end
    pad_pre = np.zeros(int(0.4 * 48000), dtype=np.float32)
    pad_post = np.zeros(int(1.4 * 48000), dtype=np.float32)
    return np.concatenate([pad_pre, y.astype(np.float32), pad_post])


async def stream_48k(ws, wav48: np.ndarray) -> None:
    for i in range(0, len(wav48) - 960, 960):
        chunk = np.clip(wav48[i : i + 960], -1.0, 1.0)
        await ws.send((chunk * 32767.0).astype("<i2").tobytes())
        await asyncio.sleep(0.019)


async def wait_for_avatar_reply(ws, label: str, timeout_s: float = 25.0) -> tuple[str, str, int]:
    user_tx = []
    model_tx = []
    media_chunks = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = await asyncio.wait_for(ws.recv(), timeout=max(1.0, deadline - time.monotonic()))
        if isinstance(raw, bytes):
            media_chunks += 1
            continue
        d = json.loads(raw)
        t = d.get("type")
        if t == "transcript":
            if d.get("role") == "user" and d.get("text"):
                user_tx.append(d["text"])
            elif d.get("role") == "model" and d.get("text"):
                model_tx.append(d["text"])
        elif t == "prosodia_decision":
            print(f"    [{label}] Prosodia -> {d['action']}: {d['reason']}")
        elif t == "turn_complete":
            ut = " ".join(user_tx).strip()
            mt = "".join(model_tx).strip()
            print(f"    [{label}] User heard:  '{ut}'")
            print(f"    [{label}] Meera spoke: '{mt}' ({media_chunks} fMP4 chunks)")
            # Simulate client finishing audible speech playback ~0.4s after turnComplete
            await ws.send(json.dumps({"type": "playback_state", "playing": False}))
            return ut, mt, media_chunks
    raise TimeoutError(f"Timed out waiting for avatar reply in {label}")


async def main() -> None:
    wav_q1 = make_spoken_wav_48k("How many weeks of paid maternity leave are employees entitled to?", "/tmp/user_q1.wav")
    wav_q2 = make_spoken_wav_48k("What is our hybrid work policy for working from home?", "/tmp/user_q2.wav")

    uri = "ws://127.0.0.1:8080/ws/live"
    async with websockets.connect(uri, max_size=32 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "start_session",
                    "avatar_name": "Kira",
                    "voice_name": "Achernar",
                    "decision_mode": "prosodia",
                    "response_modality": "VIDEO",
                    "denoiser_enabled": True,
                    "dead_air_enabled": True,
                    "greet": True,
                }
            )
        )

        # Turn 1: Greeting
        print("=== TURN 1: Pre-Warmed Greeting ===")
        _, mt1, c1 = await wait_for_avatar_reply(ws, "TURN1")
        assert len(mt1) > 10, f"Expected Turn 1 greeting transcript, got '{mt1}'"

        # Turn 2: FIRST SPOKEN VOICE TURN (via DeepFilterNet v3 + Prosodia AudioJev)
        print("\n=== TURN 2: First Spoken Voice Input (Maternity Leave) ===")
        sender1 = asyncio.create_task(stream_48k(ws, wav_q1))
        ut2, mt2, c2 = await wait_for_avatar_reply(ws, "TURN2")
        await sender1
        assert len(mt2) > 15, f"Expected Turn 2 spoken answer, got '{mt2}'"

        # Turn 3: SECOND SPOKEN VOICE TURN (verifies voice works BEYOND Turn 1/2!)
        print("\n=== TURN 3: Second Spoken Voice Input (Hybrid Work) ===")
        sender2 = asyncio.create_task(stream_48k(ws, wav_q2))
        ut3, mt3, c3 = await wait_for_avatar_reply(ws, "TURN3")
        await sender2
        assert len(mt3) > 15, f"Expected Turn 3 spoken answer beyond first turn, got '{mt3}'"

        # Turn 4: 10-Second Dead-Air Silence Nudge — verify timer kicks in immediately after Turn 3 ends AND avatar SPEAKS BACK ALOUD!
        print("\n=== TURN 4: 10-Second Dead-Air Silence Nudge (Verify Avatar Actually Speaks Back!) ===")
        t_start = time.monotonic()
        nudge_fired_at = None
        nudge_tx = []
        nudge_chunks = 0
        max_tick = 0.0
        while time.monotonic() - t_start < 25.0:
            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
            if isinstance(raw, bytes):
                if nudge_fired_at is not None:
                    nudge_chunks += 1
                continue
            d = json.loads(raw)
            t = d.get("type")
            if t == "dead_air_tick":
                max_tick = max(max_tick, d.get("elapsed_s", 0.0))
            elif t == "dead_air_nudge":
                nudge_fired_at = time.monotonic() - t_start
                print(f"    [NUDGE] Triggered at {nudge_fired_at:.2f}s (max_tick={max_tick:.2f}s)")
            elif t == "transcript" and d.get("role") == "model" and nudge_fired_at is not None:
                nudge_tx.append(d.get("text", ""))
            elif t == "turn_complete" and nudge_fired_at is not None:
                nt = "".join(nudge_tx).strip()
                print(f"    [NUDGE] Avatar SPOKE BACK: '{nt}' ({nudge_chunks} fMP4 chunks)")
                assert len(nt) > 10, f"Expected avatar to speak aloud on dead-air nudge, got '{nt}'"
                assert nudge_chunks > 20, f"Expected live avatar video/audio for nudge, got {nudge_chunks}"
                break

        assert nudge_fired_at is not None, "Dead-air nudge did not fire!"
        assert 9.0 <= nudge_fired_at <= 12.0, f"Expected nudge around 10s, got {nudge_fired_at:.2f}s"

        await ws.send(json.dumps({"type": "end_session"}))
        print("\n=== ALL MULTI-TURN VOICE + 10s SILENCE NUDGE SPOKEN-BACK ASSERTIONS PASSED! ===")


if __name__ == "__main__":
    asyncio.run(main())
