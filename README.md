# AuraHR · CHRO Policy Concierge — Gemini 3.8 Live Avatar Demo

> **DEMO NOTICE — NOT FOR DIRECT PRODUCTION USE:** This repository is a technical demonstration showcasing **Google Cloud Gemini Enterprise Agent Platform (`gemini-3.8-live`)** real-time audio and 24 FPS Live Avatar capabilities. It is **purely for demonstration purposes** and **must not be adopted directly for production deployments** without comprehensive enterprise security hardening, IAM scoping, data-governance/CMEK review, Provisioned Throughput capacity planning, legal/HR policy verification, and load testing.

A real-time, low-latency, photorealistic **CHRO Policy Concierge** web application powered by **Gemini 3.8 Live (`gemini-3.8-live`)** on **Google Cloud (`asia-south1`)**, engineered strictly against official [Google Cloud Gemini Enterprise Agent Platform Live API documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api) (zero AI Studio dependencies).

![AuraHR CHRO Policy Concierge — Light Mode Google Enterprise Studio](docs/assets/studio-light.png)

---

## Table of Contents

1. [Overall Architecture](#overall-architecture)
2. [Components & Why Each Component Is Needed](#components--why-each-component-is-needed)
3. [Prompting & Gemini 3.8 Live Best Practices (With Official Citations)](#prompting--gemini-38-live-best-practices-with-official-citations)
4. [How the Architecture Is Robust](#how-the-architecture-is-robust)
5. [Mel-Spectrogram & Prosodic Voice Matching (`en-IN`)](#mel-spectrogram--prosodic-voice-matching-en-in)
6. [Telemetry, Lip-Sync & Speaker-Safe AEC Studio](#telemetry-lip-sync--speaker-safe-aec-studio)
7. [Setup Guide](#setup-guide)
8. [Running & Verification Guide](#running--verification-guide)
9. [Project Structure](#project-structure)
10. [Demo-Only Disclaimer](#demo-only-disclaimer)

---

## Overall Architecture

![AuraHR CHRO Policy Concierge — System Architecture](docs/assets/architecture-diagram.png)

### Turn-Taking, Backchannel Suppression & 10-Second Dead-Air Nudge Flowchart

![Prosodia (AudioJev) Turn-Taking, Backchannel Suppression & 10s Dead-Air Nudge Flowchart](docs/assets/turn-lifecycle-flowchart.png)

### End-to-End Signal Flow

1. **Capture & Echo Cancellation (48 kHz)**: The browser captures microphone audio at native 48 kHz with hardware WebRTC AEC enabled and browser noise suppression disabled (preventing double-filtering artifacts). A unified 48 kHz `AudioContext` taps the exact far-end avatar playback signal right before the laptop speakers and feeds both signals into a **Dual-Input 768-tap NLMS Adaptive Echo Canceller** with a Geigel Double-Talk Detector and Residual Echo Suppressor, emitting exact **20 ms** (`960 samples`) 16-bit LE PCM binary WebSocket frames.
2. **Neural Speech Enhancement & Resampling**: On the FastAPI backend, each 20 ms 48 kHz frame passes through a stateful **DeepFilterNet v3** ONNX + Rust `libdf` pipeline (`~2.2 ms` compute, `+9.23 dB` SNR gain, `0.9990` clean speech waveform correlation), then is anti-alias decimated 3:1 to **16 kHz** (`320 samples = 20 ms`, `audio/pcm;rate=16000`).
3. **Turn-Taking & Backchannel Gating**:
   - **Prosodia (AudioJev) Mode (default)**: `Qwen-Audio-3.1-Jev-Tiny` ONNX INT8 evaluates speech presence every `160 ms` (`~15.5 ms` CPU). While the avatar is speaking, brief non-substantive listener utterances (*"mm-hmm"*, *"uh-huh"*, *"okay"*, *"yeah"*) are held in a `640 ms` probe window and suppressed without interrupting the avatar. When the user speaks genuinely, a `400 ms` pre-roll buffer flushes right after `activityStart` so leading syllables are never clipped. On speech pause, the SmartTurn-v3.2-trained `turn_completion` head distinguishes mid-thought pauses (`p ≈ 0.002`, hold turn) from completed utterances (`p ≈ 0.84–1.00`, emit `activityEnd`).
   - **Gemini Native VAD Mode (UI toggle)**: Seamlessly switches `automaticActivityDetection` to server-side VAD with `prefixPaddingMs: 400`, `silenceDurationMs: 800`, `startOfSpeechSensitivity: START_SENSITIVITY_UNSPECIFIED` (default), `endOfSpeechSensitivity: END_SENSITIVITY_HIGH`, and `explicitVadSignal: true`.
4. **Pre-Warmed Gemini 3.8 Live Session (`asia-south1`)**: Claims a pre-connected, `setupComplete`-verified WebSocket from the warm pool in **`0.4–0.6 ms`** (saving `~500–660 ms` cold handshake), configured exclusively with **Grounding with Google Search**.
5. **Zero-Lag Binary Avatar Playback & Lip-Sync**: Incoming `video/mp4` fMP4 chunks from Gemini 3.8 Live (`704×1280`, 24 FPS H.264 `avc1.42C01F` + 24 kHz AAC-LC `mp4a.40.2`, tuned to `2.5 Mbps` for 4.8× faster streaming) are parsed server-side for `tfdt` timestamps and H.264 IDR keyframes, then sent over raw binary WebSocket frames (no base64 decode overhead in JavaScript) into the client's **Adaptive MSE Jitter Buffer** (`220 ms` pre-roll) with real-time `requestVideoFrameCallback` lip-sync telemetry and `< 20 ms` barge-in flush.

---

## Components & Why Each Component Is Needed

| Component | Implementation | Why It Is Essential |
|---|---|---|
| **Gemini 3.8 Live Avatar (`gemini-3.8-live`)** | [session_pool.py](backend/gemini/session_pool.py), [live_bridge.py](backend/gemini/live_bridge.py) | Native low-latency bidirectional voice + synchronized 24 FPS talking avatar synthesis directly from the model without external lip-sync pipelines, plus built-in affective dialog, proactive audio, and dynamic multilingual switching. |
| **Pre-Warmed WebSocket Pool + Standby Drainer** | [session_pool.py](backend/gemini/session_pool.py) | Eliminates `450–700 ms` TLS/OAuth2/setup cold-start latency at consultation start (`0.4–0.6 ms` warm claim). The background standby drainer caches `ftyp+moov` and discards ambient idle breathing frames while pooled so warm sessions open at the **exact live edge** with zero stale video backlog. |
| **DeepFilterNet v3 Streaming Denoiser** | [deepfilternet3.py](backend/audio/deepfilternet3.py) | Real-world enterprise offices and demo floors have HVAC, chatter, and keyboard noise. Running native 48 kHz DeepFilterNet v3 ONNX + Rust `libdf` (`reset=False`) removes background noise (`+9.23 dB` SNR gain) in `~2.2 ms` while keeping clean speech correlation at `0.9990`, directly improving ASR transcription and turn detection accuracy. |
| **Triple-Layer Speaker-Safe AEC** | [mic-worklet.js](frontend/static/js/mic-worklet.js), [avatar-engine.js](frontend/static/js/avatar-engine.js) | Essential when demonstrating on laptop speakers without headsets. Combines browser WebRTC HW AEC + a sample-locked 768-tap (`96 ms` tail) dual-input NLMS adaptive echo canceller + Geigel Double-Talk Detector + Residual Echo Suppressor (`+15.8 dB` ERLE), preventing speaker audio loops and self-interruption while leaving mic audio at 100% gain whenever the avatar is quiet. |
| **Prosodia (AudioJev) Decision Engine + VAD Toggle** | [engine.py](backend/prosodia/engine.py) | Acoustic server VAD interrupts immediately on any sound, cutting off the avatar when a listener says *"mm-hmm"* or *"okay"*. AudioJev (`Qwen-Audio-3.1-Jev-Tiny` ONNX INT8) performs 160 ms streaming speech detection, backchannel false-barge-in suppression, and SmartTurn-v3.2 semantic end-of-turn detection — with a live UI toggle to compare against Gemini Native VAD (`400ms` prefix / `800ms` silence / default start / high end). |
| **Client Adaptive MSE & PCM Jitter Buffers** | [avatar-engine.js](frontend/static/js/avatar-engine.js), [pcm-playback-worklet.js](frontend/static/js/pcm-playback-worklet.js) | Gemini Live streams bursts faster than real time with network inter-arrival jitter. Playing raw frames immediately causes `0.1–0.5s` choppy audio/video dropouts. A `220 ms` pre-roll jitter buffer smooths playback while preserving instant `< 20 ms` barge-in flushing and GOP-safe buffer pruning. |
| **10-Second Dead-Air Silence Watchdog** | [live_bridge.py](backend/gemini/live_bridge.py) | Keeps live executive demos engaging if a user pauses or forgets to speak. Driven strictly by real audible speech end (`outputRms` silent for 420 ms) so the 10-second countdown begins accurately after the avatar stops speaking, prompting Meera to warmly check in aloud. |
| **Google Search Grounding (Only Tool)** | [session_pool.py](backend/gemini/session_pool.py), [app.js](frontend/static/js/app.js) | Anchors statutory Indian HR answers (Maternity Benefit Act, EPFO, Payment of Gratuity Act, Labour Codes) to verifiable real-time web sources without combining incompatible tool types, rendering clickable citation chips in the UI. |
| **Short-Lived ADC Bearer Auth (`asia-south1`)** | [auth.py](backend/gemini/auth.py) | Complies with Google Cloud enterprise security (server-to-server OAuth 2.0 ADC scoped to `cloud-platform`, never exposing tokens to browsers, proactively refreshing 180 seconds before expiry, and targeting `asia-south1` for low-latency regional serving in India/APAC). |
| **Isolated `uv` Virtual Environment** | [pyproject.toml](pyproject.toml), [run.sh](run.sh) | Guarantees deterministic, isolated Python 3.11 dependency resolution inside `.venv/` without polluting the host Python environment. |

---

## Prompting & Gemini 3.8 Live Best Practices (With Official Citations)

Every prompting decision, wire payload field, and audio/lifecycle parameter in this demo strictly follows the official **Google Cloud Gemini Enterprise Agent Platform** documentation:

### 1. System Instruction Structure & Plain-Spoken Prose
- **Official Docs**:
  - [Best practices with Gemini Live API — Design clear system instructions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/best-practices)
  - [Configure language and voice — Set the language and voice](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-language-voice)
  - [Troubleshooting Gemini Live API — Known limitations](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/troubleshooting)
- **What We Implemented** ([config.py](backend/config.py)):
  - Structured strictly in Google's recommended section order: **Persona → Language Rule → Role Boundaries → Conversational Rules → Guardrails**.
  - **Concise `< 1,500`-token budget**: Prevents voice-reference token dilution and `-34 dBFS` amplitude collapse.
  - **Explicit Language Directive**: Sets `speechConfig.languageCode = "en-IN"` *and* includes the officially recommended phrasing `RESPOND IN ENGLISH (INDIA). YOU MUST RESPOND UNMISTAKABLY IN NATURAL INDIAN ENGLISH.` to prevent `en-US` accent reversion.
  - **Gender Alignment**: Pairs female persona (**Meera Nair**) with a verified female prebuilt voice (**`Achernar`**) so acoustic and text conditioning never conflict or flip gender.
  - **Zero Markup / Zero IPA / Plain Prose**: Explicitly forbids `#` Markdown headers, bullet lists, code fences, XML tags (`<verbatim>`), and IPA `/slashes/` so unspoken markup never leaks into `output_transcription`; client UI also sanitizes any trailing fenced code bursts.
  - **Speech Pacing Guardrail (< 65 words / ~25s per turn)**: Mitigates the documented >60-second single-turn speaking-rate acceleration limitation while keeping CHRO dialogue crisp and interactive.
  - **Digit Readback Guardrail**: Instructs steady digit-by-digit articulation for policy codes, thresholds, and helpline numbers.

### 2. Gemini 3.8 Live Wire Protocol & Model Configuration
- **Official Docs**:
  - [Gemini 3.8 Live developer guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-3-8-live)
  - [Gemini 3.8 Live model specifications](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-8-live)
  - [Configure live avatars](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-live-avatars)
  - [Migrate from Gemini 2.5 to Gemini 3.8 Live](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/migrate-from-gemini-2-5-to-gemini-3-8-live)
  - [Gemini Live API reference (`BidiGenerateContent`)](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/live-api)
- **What We Implemented**:
  - **Removed Legacy Flags**: Omits `enable_affective_dialog` and `proactivity` because both are built-in and enabled by default in `gemini-3.8-live`.
  - **Sampling Temperature (`0.8`)**: Kept $\ge 0.7$ to prevent discrete-audio tonal humming attractors (`150–700 Hz` buzz).
  - **Live Avatar Modality & Bitrate**: `responseModalities: ["VIDEO"]` with `avatarConfig.videoBitrateBps = 2_500_000` and `audioBitrateBps = 128_000` (4.8× bandwidth reduction over default 8.7 Mbps).
  - **Exclusive Search Grounding Tool**: Declares `tools: [{"googleSearch": {}}]` alone, adhering to the official [Configure Gemini capabilities](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-gemini-capabilities) rule that `googleSearch` cannot be mixed with `functionDeclarations` in the same setup frame.
  - **Space-Delimited Domain Vocabulary**: Passes natural space-delimited CHRO terms (`"Maternity Benefit Act"`, `"POSH"`, `"EPFO"`, `"Gratuity"`, `"National Pension System"`, etc.) in `inputAudioTranscription.customVocabulary` to bias ASR accuracy without triggering synthetic compound-token safety false positives.

### 3. Audio Streaming, Buffering, Turn Lifecycle & Session Management
- **Official Docs**:
  - [Send audio and video streams](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/send-audio-video-streams)
  - [Start and manage live sessions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/start-manage-session)
  - [Best practices — Client buffering, Resampling, Session resumption & Context window compression](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/best-practices)
- **What We Implemented**:
  - **Exact 20 ms Input Chunking**: Resamples mic audio cleanly to `16 kHz`, 16-bit signed LE mono PCM (`audio/pcm;rate=16000`) and streams in **20 ms** chunks (within the documented 20–40 ms minimum-latency window).
  - **Client Jitter Buffer (`220 ms`)**: Absorbs variable server/network burst arrival and eliminates `0.1–0.5s` choppy playback dropouts.
  - **Turn Lifecycle Hygiene**: Inspects `serverContent.interrupted` on **every** server frame (never only on `turnComplete`), waits for `turnComplete` (not `generationComplete`), respects `Transcription.finished` for clean chat bubble boundaries, sets `realtimeInputConfig.turnCoverage = "TURN_INCLUDES_ONLY_ACTIVITY"`, and initiates Turn-1 greeting via `clientContent(turnComplete=True)`.
  - **Context Compression & Transparent Resumption**: Enables `contextWindowCompression` (`triggerTokens: 24000`, `slidingWindow.targetTokens: 12000`) to prevent multi-turn voice drift and the 15-minute uncompressed ceiling, alongside `sessionResumption: { transparent: true }` with 1-based frame buffering, `lastConsumedClientMessageIndex` pruning, proactive `goAway` rotation (before the 10-minute WebSocket limit), and automatic recovery on close codes `1000`, `1006`, and `1011`.

---

## How the Architecture Is Robust

1. **Zero-Stale-Frame Pre-Warming**: Pre-warmed `VIDEO` avatar WebSockets run a background standby drainer that captures the `ftyp+moov` initialization segment and continuously discards idle breathing frames while pooled. On claim, the client receives the cached init segment and locks both video and audio tracks onto the **first IDR keyframe** (`tfdt`), giving `0.4–0.6 ms` startup with zero stale backlog and zero H.264 P-frame artifacts.
2. **Non-Blocking Pool Maintenance**: Stale or expired standby sockets (`> 7 min`) are pruned asynchronously outside the pool mutex (`asyncio.create_task`), and RFC 6455 idle pings are disabled (`ping_interval=None`) to avoid premature 40-second disconnects against Google Cloud `LlmBidiService`.
3. **Resilient Transparent Session Resumption**: Outgoing post-setup frames are indexed starting at `1`, pruned on `sessionResumptionUpdate.lastConsumedClientMessageIndex`, and replayed seamlessly after proactive `goAway` rotation or transient network drops (`1000`/`1006`/`1011`) using a freshly refreshed ADC OAuth 2.0 bearer token.
4. **GOP-Safe MSE Buffer Management**: Client-side `SourceBuffer` pruning maintains a generous **6-second trailing cushion** behind `video.currentTime` (evicting only ranges older than `currentTime - 6.0s` once buffered history exceeds `10.0s`), preventing both `QuotaExceededError` on long 30-minute calls and mid-GOP H.264 reference frame jumps.
5. **Audible-Speech-Driven Turn State**: Rather than relying on `<video>.playing` (which stays `true` forever during ambient avatar breathing), client playback state is tracked via real Web Audio `AnalyserNode` output RMS (`> 0.012` with 420 ms hangover) plus a server-side safety timeout, guaranteeing the microphone, backchannel gate, and 10-second silence watchdog never wedge across multi-turn conversations.
6. **AudioJev Context Auto-Rotation**: Because `Qwen-Audio-3.1-Jev-Tiny` streaming sessions hold up to `2048` tokens (~2.4 minutes), `ProsodiaTurnManager` automatically resets and rotates the ONNX KV/recurrent state during idle silence windows once token count reaches `1600`, enabling unbounded multi-hour sessions.
7. **Zero-Jump Layout Containment**: Fixed desktop `100vh` shell, CSS `contain: strict` on the avatar stage, fixed 2-line caption height (`54px`), `tabular-nums` on telemetry readouts, and isolated `overscroll-behavior: contain` side scrollbars guarantee **`0.00 px`** avatar frame displacement during live captioning and scrolling.

---

## Mel-Spectrogram & Prosodic Voice Matching (`en-IN`)

To select the most authentic, expressive `en-IN` female voice configuration for Meera Nair rather than picking arbitrarily, we conducted an empirical acoustic study ([scripts/voice_mel_analysis.py](scripts/voice_mel_analysis.py), [analysis/voice_analysis_report.json](analysis/voice_analysis_report.json)):

1. **Reference Audio**: Downloaded a studio-clean Indian English female reference recording from **IIT Madras `SPRINGLab/IndicTTS-English`** (8.83 s combined across verified female utterances; median $F_0 = 260.7\text{ Hz}$, spectral centroid $= 2303.2\text{ Hz}$, expressive pitch IQR $= 4.0\text{ st}$, dynamic range $= 24.64\text{ dB}$).
2. **Candidate Corpus**: Synthesized the identical CHRO maternity/hybrid-work policy passage across **all 14 official female prebuilt voices** of `gemini-3.8-live` in `asia-south1` (`en-IN`, 24 kHz mono PCM).
3. **Acoustic Feature Extraction & Composite Scoring**:
   - **128-Band Log-Mel Spectrogram Envelope RMSE** (`n_fft=2048`, `hop=256`, `60–8000 Hz`, weight **35%**)
   - **MFCC-20 Timbre Cosine Similarity** (dropping $C_0$ energy to compare pure vocal-tract formant shape, weight **25%**)
   - **Fundamental Frequency ($F_0$) Closeness** via `librosa.pyin` in semitones (weight **20%**)
   - **Prosodic Expressiveness** (pitch contour IQR + active RMS dynamic range, weight **10%**)
   - **Spectral Centroid Tone Warmth** (weight **10%**)

![Gemini 3.8 Live en-IN Mel-Spectrogram & Prosodic Voice Matching Analysis](docs/assets/voice-mel-spectrogram.png)

### Complete 14-Voice Ranked Results (`en-IN` Female)

| Rank | Voice Name | Official Trait | Composite Score | Mel RMSE (dB) | MFCC Cosine | Median $F_0$ (Hz) | $\Delta F_0$ vs Ref (st) | Spectral Centroid (Hz) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **#1 (Default)** | **`Achernar`** | **Soft** | **78.65** | **4.87** | **0.8536** | **256.2** | **0.30** | **2298.1** |
| #2 | `Kore` | Firm | 71.57 | 5.15 | 0.8504 | 224.3 | 2.60 | 1988.4 |
| #3 | `Zephyr` | Bright | 67.96 | 5.84 | 0.7750 | 213.0 | 3.50 | 2165.0 |
| #4 | `Erinome` | Clear | 67.23 | 5.23 | 0.8522 | 213.0 | 3.50 | 1849.6 |
| #5 | `Sulafat` | Warm | 66.29 | 6.93 | 0.7639 | 221.7 | 2.81 | 2347.8 |
| #6 | `Autonoe` | Bright | 65.84 | 5.91 | 0.8045 | 202.2 | 4.40 | 2065.8 |
| #7 | `Leda` | Youthful | 65.56 | 5.86 | 0.8141 | 209.3 | 3.80 | 1765.9 |
| #8 | `Callirrhoe` | Easy-going | 64.15 | 5.31 | 0.7833 | 194.7 | 5.05 | 1729.6 |
| #9 | `Despina` | Smooth | 63.39 | 7.49 | 0.8040 | 208.1 | 3.90 | 2098.5 |
| #10 | `Aoede` | Breezy | 62.31 | 6.63 | 0.8047 | 177.0 | 6.70 | 2072.2 |
| #11 | `Laomedeia` | Upbeat | 61.54 | 5.85 | 0.8246 | 183.3 | 6.10 | 1556.3 |
| #12 | `Pulcherrima` | Forward | 55.12 | 8.51 | 0.7750 | 139.3 | 10.85 | 2050.2 |
| #13 | `Gacrux` | Mature | 55.03 | 7.63 | 0.6260 | 159.5 | 8.51 | 2259.6 |
| #14 | `Vindemiatrix` | Gentle | 54.42 | 7.87 | 0.5440 | 193.0 | 5.21 | 2101.4 |

**Why `Achernar` won decisively (+7.08 points ahead of #2 `Kore`)**: `Achernar` achieved the lowest 128-band Mel spectral envelope error (`4.87 dB`), the highest MFCC vocal-tract cosine similarity (`0.8536`), a median pitch within **0.30 semitones** of the Indian English reference (`256.2 Hz` vs `260.7 Hz`), and a spectral centroid within **0.2%** (`2298.1 Hz` vs `2303.2 Hz`), producing a warm, clear, expressive Indian English executive tone.

---

## Telemetry, Lip-Sync & Speaker-Safe AEC Studio

The built-in **Telemetry & Lip-Sync** tab exposes real-time diagnostics for debugging audio lag, jitter buffer health, neural denoising, echo cancellation, and A/V lip-sync alignment:

![AuraHR Telemetry, AEC & Lip-Sync Diagnostics Studio](docs/assets/telemetry-light.png)

- **Streaming Canvas Sparklines**: Live rolling plots of AudioJev `p(speech)`, Client Jitter Buffer depth (`ms`), and DeepFilterNet v3 LSNR (`dB`).
- **Lip-Sync Metrics**: Live server fMP4 Mux A/V PTS Offset (`video_tfdt - audio_tfdt`), `requestVideoFrameCallback` presentation sync delta (`ms`), real rendered FPS (target `24.0 FPS`), `getVideoPlaybackQuality` dropped frame counts, and inter-arrival network jitter.
- **Interactive Calibration**: Tunable Client Jitter Buffer Pre-Roll (`100–340 ms`), Hardware A/V Lip-Sync `DelayNode` Offset (`-150..+150 ms` for Bluetooth headsets or external displays), one-click **Align Lip-Sync** live-edge snap, and a **Test 10s Nudge** trigger.
- **Speaker AEC Readout**: Displays real-time ERLE (`+dB`), active gain %, and double-talk barge-in pass-through status.

---

## Setup Guide

### Prerequisites

- **Python 3.11** (required for `deepfilterlib==0.5.6` prebuilt native wheels alongside `google-genai>=3.7.0` and `onnxruntime>=1.32.0`)
- **[uv](https://docs.astral.sh/uv/)** package manager
- **`ffmpeg`** on `PATH` (for optional audio analysis/tests)
- **Google Cloud SDK (`gcloud`)** with access to a Google Cloud project where `aiplatform.googleapis.com` is enabled and `gemini-3.8-live` is available in `asia-south1`
- **Google Chrome** or **Microsoft Edge** (recommended for MSE `avc1.42C01F, mp4a.40.2`, `AudioWorklet`, and `requestVideoFrameCallback`)

### 1. Authenticate with Google Cloud ADC (Short-Lived Credentials)

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_GCP_PROJECT_ID
gcloud services enable aiplatform.googleapis.com --project YOUR_GCP_PROJECT_ID
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your Google Cloud project ID (never commit `.env`):

```bash
cp .env.example .env
```

```ini
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GOOGLE_CLOUD_LOCATION=asia-south1
MASK_PROJECT_IN_UI=true
PORT=8080
```

### 3. Create the Isolated `uv` Virtual Environment & Install Dependencies

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .
```

### 4. Download Local ONNX Models (DeepFilterNet v3 + AudioJev INT8)

```bash
.venv/bin/python scripts/download_models.py
```

This downloads:
- `models/deepfilternet3-onnx/` (~8 MB) — official DeepFilterNet v3 ONNX encoder & decoders
- `models/qwen-audio-jev-tiny-onnx-int8/` (~898 MB) — quantized streaming AudioJev decision model

---

## Running & Verification Guide

### Start the Application

```bash
./run.sh
```

Wait ~2–3 seconds for startup logs confirming:
- Short-lived ADC bearer token loaded
- DeepFilterNet v3 & AudioJev ONNX INT8 loaded
- 2 pre-warmed `gemini-3.8-live` WebSockets ready in `asia-south1`

Open **`http://127.0.0.1:8080`** in Chrome/Edge, grant microphone permission, and click **Start Consultation**.

### Interactive Demo Walkthrough

1. **Pre-Warmed Start**: Observe the top pill (`2 Warm WS Ready · 0ms Handshake`) and verify sub-millisecond session claim in the Telemetry tab.
2. **Multi-Turn Spoken Conversation**: Ask follow-up policy questions naturally (e.g., maternity leave, hybrid work, EPFO/Gratuity 2026 rules) — Meera answers in `en-IN` (`Achernar`) with synchronized 24 FPS facial animation and clickable Google Search citations.
3. **Backchannel Suppression**: While Meera is speaking in **Prosodia (AudioJev)** mode, say brief acknowledgments (*"mm-hmm"*, *"okay"*, *"got it"*); observe the non-intrusive backchannel toast while Meera finishes her sentence uninterrupted. Speak a full interrupting question to trigger instant `< 20 ms` barge-in flush.
4. **Prosodia ↔ Gemini Native VAD Toggle**: Flip the decision-model switch in the Command Dock to compare Prosodia (AudioJev) against Gemini Native VAD (`400 ms` prefix padding, `800 ms` silence duration, default start sensitivity, high end sensitivity).
5. **Speaker AEC & DeepFilterNet v3 Toggles**: Test directly on laptop speakers with **Speaker AEC** and **DeepFilterNet v3** active, observing live ERLE (`dB`) and LSNR (`dB`) in the Telemetry & Lip-Sync tab.
6. **10-Second Dead-Air Nudge**: Stay quiet for 10 seconds after Meera finishes speaking and watch the silence bar reach `10.0s`, prompting Meera to warmly check if you are still there.

### Automated Verification Suites

While `./run.sh` is running on `127.0.0.1:8080`:

```bash
# 1. Core pipeline (pre-warmed hit, fMP4 IDR/tfdt skew, backchannel gate, Google Search grounding, VAD toggle, 10s nudge)
.venv/bin/python tests/test_e2e_pipeline.py

# 2. Multi-turn spoken voice (Turn 1 greeting -> Turn 2 voice -> Turn 3 voice -> 10s dead-air spoken check-in)
.venv/bin/python tests/test_multiturn_voice_and_nudge.py
```

---

## Project Structure

```text
├── backend/
│   ├── config.py                    # Env-driven GCP config, CHRO persona, VAD & compression settings
│   ├── main.py                      # FastAPI server, REST health/config/prewarm APIs & /ws/live
│   ├── audio/
│   │   ├── deepfilternet3.py        # Stateful 48 kHz DeepFilterNet v3 ONNX + Rust libdf denoiser
│   │   └── resampler.py             # Anti-aliased 3:1 polyphase 48 kHz -> 16 kHz decimator
│   ├── gemini/
│   │   ├── auth.py                  # Auto-refreshing short-lived ADC OAuth 2.0 bearer provider
│   │   ├── session_pool.py          # Pre-warmed WS pool + standby idle-frame drainer + setup builder
│   │   └── live_bridge.py           # Full-duplex WS bridge, transparent resumption, 10s watchdog, fMP4 parser
│   └── prosodia/
│       ├── engine.py                # AudioJev streaming VAD, turn_completion & backchannel gate
│       └── jev_onnx/                # Lightweight ONNX Runtime inference wrapper for Qwen-Audio-Jev-Tiny
├── frontend/
│   ├── index.html                   # Light Mode Google Material 3 CHRO Executive Studio
│   └── static/
│       ├── css/styles.css           # Zero-jump contained layout & Google brand palette stylesheet
│       ├── assets/avatars/          # Built-in avatar idle preview portraits
│       └── js/
│           ├── app.js               # Session controller, toggles, captions, citations & sparklines
│           ├── avatar-engine.js     # Adaptive MSE fMP4 jitter buffer, IDR alignment & lip-sync monitor
│           ├── mic-worklet.js       # Dual-input 48 kHz 768-tap NLMS AEC + Geigel DTD + 20ms framer
│           └── pcm-playback-worklet.js # Ring-buffered 24 kHz -> 48 kHz PCM jitter buffer (Audio-Only mode)
├── scripts/
│   ├── download_models.py           # Downloads DeepFilterNet v3 & AudioJev ONNX weights
│   └── voice_mel_analysis.py        # Reproducible 14-voice Mel-Spectrogram benchmark
├── analysis/
│   └── voice_analysis_report.json   # Complete 14-voice Mel-Spectrogram acoustic metrics
├── docs/assets/                     # Redacted UI screenshots & Mel-Spectrogram comparison chart
├── tests/
│   ├── test_e2e_pipeline.py         # Live E2E pipeline & telemetry test suite
│   └── test_multiturn_voice_and_nudge.py # Live multi-turn voice + 10s silence nudge verification
├── .env.example                     # Redacted environment template
├── pyproject.toml                   # Isolated uv Python 3.11 dependency specification
└── run.sh                           # One-command launcher
```

---

## Demo-Only Disclaimer

> **IMPORTANT:** This application is built **purely for demonstration and educational prototyping purposes** and **must not be adopted directly for production use cases**.
>
> Before deploying any voice/avatar HR assistant into production, organizations must implement:
> - Enterprise authentication, RBAC, TLS termination, and per-user session isolation (do not expose unauthenticated local WebSockets)
> - Verified internal HR policy knowledge bases with strict legal/compliance review (never rely solely on general prompts or open web search for binding employment policy decisions)
> - Zero-data-retention / Customer-Managed Encryption Keys (CMEK) and PII/audio retention policies aligned with corporate governance (note that enabling session resumption caches session state at rest for up to 24 hours per Google Cloud documentation)
> - License compliance audits for all third-party models (note that `Qwen-Audio-3.1-Jev-Tiny` ONNX weights carry a **CC BY-NC-SA 4.0** non-commercial license and must not be used in commercial production without appropriate licensing or a commercial turn-taking alternative)
> - Provisioned Throughput (minimum 10 GSUs for `gemini-3.8-live` Live Avatar workloads), rate-limit backoff, observability, and load testing.
