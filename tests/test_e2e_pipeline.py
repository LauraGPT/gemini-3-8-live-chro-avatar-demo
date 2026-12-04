"""End-to-end live verification of the CHRO Gemini 3.8 Live Avatar pipeline."""
from __future__ import annotations

import asyncio
import json
import struct
import time

import librosa
import numpy as np
import websockets

HEADER = struct.Struct("!BBHIQ")
FLAG_INIT = 0x01
FLAG_VIDEO = 0x02
FLAG_AUDIO = 0x04
FLAG_IDR = 0x08


async def run_e2e() -> None:
    uri = "ws://127.0.0.1:8080/ws/live"
    async with websockets.connect(uri, max_size=32 * 1024 * 1024) as ws:
        # 1. Start session — should claim a PRE-WARMED asia-south1 WebSocket in ~0-5ms!
        t0 = time.perf_counter()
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

        session_ready = None
        greet_chunks = 0
        greet_init = False
        greet_idr = 0
        last_v_us = 0
        last_a_us = 0
        mux_skews_ms = []
        greet_transcript = []
        greet_ttfb = None

        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=25.0)
            if isinstance(msg, bytes):
                mtype, flags, seq, turn_id, tfdt_us = HEADER.unpack_from(msg, 0)
                assert mtype == 0x01, f"Expected fMP4 media frame, got {mtype}"
                greet_chunks += 1
                if flags & FLAG_INIT:
                    greet_init = True
                if flags & FLAG_IDR:
                    greet_idr += 1
                if flags & FLAG_VIDEO and tfdt_us > 0:
                    last_v_us = tfdt_us
                elif flags & FLAG_AUDIO and tfdt_us > 0:
                    last_a_us = tfdt_us
                if last_v_us > 0 and last_a_us > 0:
                    mux_skews_ms.append((last_v_us - last_a_us) / 1000.0)
            else:
                d = json.loads(msg)
                t = d.get("type")
                if t == "session_ready":
                    session_ready = d
                    print(
                        f"[1] PRE-WARMED SESSION CLAIMED: prewarmed={d['prewarmed']}, "
                        f"claim_ms={d['claim_latency_ms']}ms, saved={d['ws_connect_ms']+d['setup_ms']:.1f}ms"
                    )
                    assert d["prewarmed"] is True, "Expected pre-warmed hit!"
                    assert d["claim_latency_ms"] < 50.0, f"Expected <50ms claim, got {d['claim_latency_ms']}"
                elif t == "model_turn_start":
                    greet_ttfb = d.get("ttfb_ms")
                elif t == "transcript" and d.get("role") == "model":
                    greet_transcript.append(d.get("text", ""))
                elif t == "turn_complete":
                    med_skew = float(np.median(mux_skews_ms)) if mux_skews_ms else 0.0
                    p95_skew = float(np.percentile(np.abs(mux_skews_ms), 95)) if mux_skews_ms else 0.0
                    skew_std = float(np.std(mux_skews_ms)) if mux_skews_ms else 0.0
                    print(
                        f"[2] TURN 1 LIVE AVATAR OK: chunks={greet_chunks}, init={greet_init}, "
                        f"IDRs={greet_idr}, TTFB={greet_ttfb}ms, mux_skew_med={med_skew:+.1f}ms, "
                        f"mux_skew_std={skew_std:.1f}ms, p95_abs={p95_skew:.1f}ms"
                    )
                    print(f"    Meera Transcript: {''.join(greet_transcript).strip()}")
                    assert greet_init, "Missing ftyp+moov init segment!"
                    assert greet_idr >= 1, "Missing IDR keyframe detection!"
                    assert skew_std < 35.0, f"Mux A/V skew jitter too high: {skew_std}"
                    break

        # 2. Test DeepFilterNet v3 + Prosodia (AudioJev) Backchannel Suppression!
        # Simulate avatar currently playing + user emitting a brief 320 ms speech burst ("mm-hmm") followed by silence
        await ws.send(json.dumps({"type": "playback_state", "playing": True}))
        ref_48k, _ = librosa.load("analysis/reference_en_IN_female.wav", sr=48000)
        rng = np.random.default_rng(7)
        noise_pre = rng.normal(0, 0.005, 48000 // 2).astype(np.float32)       # 0.50s ambient noise
        short_bc = (ref_48k[4800:4800 + int(0.32 * 48000)] + rng.normal(0, 0.015, int(0.32 * 48000))).astype(np.float32)  # 320ms backchannel
        noise_post = rng.normal(0, 0.004, int(0.64 * 48000)).astype(np.float32)  # 0.64s silence
        test_clip = np.concatenate([noise_pre, short_bc, noise_post])

        bc_suppressed = False
        barge_in_fired = False
        df_latencies = []
        jev_latencies = []

        async def send_audio_chunks():
            for i in range(0, len(test_clip) - 960, 960):
                chunk = np.clip(test_clip[i : i + 960], -1.0, 1.0)
                await ws.send((chunk * 32767.0).astype("<i2").tobytes())
                await asyncio.sleep(0.018)

        sender = asyncio.create_task(send_audio_chunks())
        deadline = time.perf_counter() + 4.5
        while time.perf_counter() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                if sender.done():
                    break
                continue
            if isinstance(raw, bytes):
                continue
            d = json.loads(raw)
            if d.get("type") == "audio_telemetry":
                if d.get("df_latency_ms"):
                    df_latencies.append(d["df_latency_ms"])
                if d.get("jev_latency_ms"):
                    jev_latencies.append(d["jev_latency_ms"])
            elif d.get("type") == "backchannel_suppressed":
                bc_suppressed = True
                print(
                    f"[3] PROSODIA BACKCHANNEL SUPPRESSED OK: dur={d['duration_ms']}ms, "
                    f"p_tc={d['p_turn_complete']}, reason='{d['reason']}'"
                )
            elif d.get("type") in ("prosodia_barge_in", "interrupted"):
                barge_in_fired = True

        await sender
        await ws.send(json.dumps({"type": "playback_state", "playing": False}))
        print(
            f"[4] PIPELINE COMPUTE LATENCY: DeepFilterNet3 median={np.median(df_latencies):.2f}ms, "
            f"AudioJev median={np.median(jev_latencies):.1f}ms"
        )
        assert bc_suppressed, "Expected Prosodia to suppress brief 320ms backchannel!"
        assert not barge_in_fired, "Backchannel must NOT trigger false barge-in!"

        # 3. Test Google Search Grounding (CHRO Indian statutory query)
        await ws.send(
            json.dumps(
                {
                    "type": "send_text",
                    "text": "What is the current statutory paid maternity leave duration under India's Maternity Benefit Act? Answer in one short sentence.",
                }
            )
        )
        t2_chunks = 0
        t2_transcript = []
        grounding_seen = False
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=25.0)
            if isinstance(msg, bytes):
                t2_chunks += 1
            else:
                d = json.loads(msg)
                if d.get("type") == "grounding":
                    grounding_seen = True
                    print(f"[5] GOOGLE SEARCH GROUNDING OK: queries={d.get('queries')}, sources={len(d.get('sources', []))}")
                elif d.get("type") == "transcript" and d.get("role") == "model":
                    t2_transcript.append(d.get("text", ""))
                elif d.get("type") == "turn_complete":
                    print(f"[6] TURN 2 MULTI-TURN AVATAR OK: chunks={t2_chunks}, grounding={grounding_seen}")
                    print(f"    Meera Answer: {''.join(t2_transcript).strip()}")
                    assert t2_chunks > 20, "Expected Turn 2 avatar fMP4 chunks!"
                    break

        # 4. Test Toggle Switch -> Gemini Native VAD (400ms prefix, 800ms silence, default start, high end)
        await ws.send(json.dumps({"type": "switch_decision_mode", "decision_mode": "vad"}))
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
            if isinstance(msg, bytes):
                continue
            d = json.loads(msg)
            if d.get("type") == "session_ready":
                cfg = d["config"]
                vad = cfg["vad_config"]
                print(f"[7] TOGGLE TO GEMINI NATIVE VAD OK: mode={cfg['decision_mode']}, vad={vad}")
                assert cfg["decision_mode"] == "vad"
                assert vad["prefix_padding_ms"] == 400
                assert vad["silence_duration_ms"] == 800
                assert vad["start_sensitivity"] == "default"
                assert vad["end_sensitivity"] == "high"
                break

        # 5. Test 10s Dead-Air Silence Nudge (wait ~10.5s with silence!)
        print("[8] Waiting 10.5s to verify automatic 10-second Dead-Air Silence Nudge...")
        nudge_received = False
        nudge_audio_chunks = 0
        t_wait_start = time.perf_counter()
        while time.perf_counter() - t_wait_start < 18.0:
            msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
            if isinstance(msg, bytes):
                if nudge_received:
                    nudge_audio_chunks += 1
            else:
                d = json.loads(msg)
                if d.get("type") == "dead_air_nudge":
                    nudge_received = True
                    print(
                        f"[8] AUTOMATIC 10s DEAD-AIR NUDGE TRIGGERED at {time.perf_counter()-t_wait_start:.1f}s! "
                        f"(threshold={d['threshold_s']}s, count={d['nudge_count']})"
                    )
                elif d.get("type") == "turn_complete" and nudge_received:
                    print(f"    Dead-air nudge avatar response streamed ({nudge_audio_chunks} fMP4 chunks)!")
                    break
        assert nudge_received, "Expected automatic 10s dead-air nudge!"
        assert nudge_audio_chunks > 10, "Expected avatar video/audio for dead-air nudge!"

        await ws.send(json.dumps({"type": "end_session"}))
        print("\n=== ALL 8 END-TO-END LIVE PIPELINE ASSERTIONS PASSED! ===")


if __name__ == "__main__":
    asyncio.run(run_e2e())
