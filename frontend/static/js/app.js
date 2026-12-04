import { AvatarPlaybackEngine } from "/static/js/avatar-engine.js";

const $ = (id) => document.getElementById(id);

const els = {
  badgeCloudText: $("badge-cloud-text"),
  badgePool: $("badge-pool"),
  poolText: $("pool-text"),
  dotAdc: $("dot-adc"),
  btnOpenMel: $("btn-open-mel"),
  btnInspectMel: $("btn-inspect-mel"),
  btnCloseMel: $("btn-close-mel"),
  melModal: $("mel-modal"),
  melVoiceTableBody: document.querySelector("#mel-voice-table tbody"),

  cardVoiceName: $("card-voice-name"),
  cardVoiceScore: $("card-voice-score"),
  cardVoiceF0: $("card-voice-f0"),
  cardVoiceCent: $("card-voice-cent"),
  cardVoiceMfcc: $("card-voice-mfcc"),
  cardVoiceDf0: $("card-voice-df0"),

  selectAvatar: $("select-avatar"),
  selectVoice: $("select-voice"),
  selectModality: $("select-modality"),

  avatarPortraitFrame: $("avatar-portrait-frame"),
  avatarPoster: $("avatar-poster"),
  avatarVideo: $("avatar-video"),
  stageDot: $("stage-dot"),
  stageStatus: $("stage-status-text"),
  syncChipText: $("sync-chip-text"),
  backchannelToast: $("backchannel-toast"),
  liveCaption: $("live-caption"),
  deadAirLabel: $("dead-air-label"),
  deadAirFill: $("dead-air-fill"),

  btnSession: $("btn-session"),
  btnSessionLabel: $("btn-session-label"),
  btnMic: $("btn-mic"),
  iconMicOn: $("icon-mic-on"),
  iconMicOff: $("icon-mic-off"),

  toggleDecisionMode: $("toggle-decision-mode"),
  decisionModeLabel: $("decision-mode-label"),
  decisionModeSub: $("decision-mode-sub"),
  toggleDenoiser: $("toggle-denoiser"),
  denoiseSub: $("denoise-sub"),
  toggleAec: $("toggle-aec"),
  aecSub: $("aec-sub"),
  toggleDeadAir: $("toggle-dead-air"),

  textForm: $("text-form"),
  textPrompt: $("text-prompt"),

  tabTranscript: $("tab-transcript"),
  tabTelemetry: $("tab-telemetry"),
  paneTranscript: $("pane-transcript"),
  paneTelemetry: $("pane-telemetry"),
  transcriptList: $("transcript-list"),
  groundingCard: $("grounding-card"),
  citationLinks: $("citation-links"),

  telemetryCanvas: $("telemetry-canvas"),
  mHandshake: $("m-handshake"),
  mHandshakeSub: $("m-handshake-sub"),
  mTtfb: $("m-ttfb"),
  mJbuf: $("m-jbuf"),
  mUnderruns: $("m-underruns"),
  mFps: $("m-fps"),
  mDrops: $("m-drops"),
  mMuxOffset: $("m-mux-offset"),
  mFrameJitter: $("m-frame-jitter"),
  mDf3: $("m-df3"),
  mLsnr: $("m-lsnr"),
  mJev: $("m-jev"),
  mJevP: $("m-jev-p"),
  mBc: $("m-bc"),
  mBarge: $("m-barge"),
  mAec: $("m-aec"),
  mAecSub: $("m-aec-sub"),
  mTokens: $("m-tokens"),
  eventLog: $("event-log"),

  sliderPreroll: $("slider-preroll"),
  valPreroll: $("val-preroll"),
  sliderSyncOffset: $("slider-sync-offset"),
  valSyncOffset: $("val-sync-offset"),
  btnResyncQuick: $("btn-resync-quick"),
  btnResyncPanel: $("btn-resync-panel"),
  btnTestNudge: $("btn-test-nudge"),
};

const appState = {
  connected: false,
  connecting: false,
  micMuted: false,
  decisionMode: "prosodia", // "prosodia" | "vad"
  denoiserEnabled: true,
  aecEnabled: true,
  deadAirEnabled: true,
  rankedVoices: [],
  ws: null,
  micStream: null,
  micSourceNode: null,
  micWorklet: null,
  micModuleLoaded: false,
  activeUserBubble: null,
  activeModelBubble: null,
  lastCaptionText: "",
  toastTimer: null,
  historySpeech: new Array(90).fill(0),
  historyJbuf: new Array(90).fill(0),
  historyLsnr: new Array(90).fill(0),
  latestAudioTelemetry: { p_speech: 0, lsnr_db: 0 },
};

const avatarEngine = new AvatarPlaybackEngine(els.avatarVideo, {
  onPlaybackState: (playing) => {
    if (playing) {
      els.avatarVideo.classList.add("live");
      els.avatarPortraitFrame.classList.add("speaking");
      setStageStatus("Avatar Speaking · 24 FPS Live", "green");
    } else {
      els.avatarPortraitFrame.classList.remove("speaking");
      if (appState.connected) {
        setStageStatus(
          appState.micMuted ? "Microphone Muted" : "Listening · Ready for Your Question",
          appState.micMuted ? "amber" : "green"
        );
      }
    }
    sendControl({ type: "playback_state", playing });
  },
  onTelemetry: (t) => {
    els.mJbuf.textContent = `${t.bufferDepthMs} ms`;
    els.mUnderruns.textContent = `Underruns: ${t.underruns} · Jitter: ${t.interArrivalJitterMs}ms`;
    els.mFps.textContent = `${t.actualFps.toFixed(1)} fps`;
    els.mDrops.textContent = `Dropped: ${t.droppedFrames} / ${t.totalFrames}`;
    els.mMuxOffset.textContent = `${t.muxAvOffsetMs > 0 ? "+" : ""}${t.muxAvOffsetMs.toFixed(1)} ms`;
    els.mFrameJitter.textContent = `Sync Δ: ${t.frameSyncJitterMs.toFixed(1)} ms`;

    const syncHealthy = Math.abs(t.frameSyncJitterMs) < 45 && t.underruns === 0;
    els.syncChipText.textContent =
      `A/V Sync: ${syncHealthy ? "Locked" : "Aligning"} · ${t.actualFps.toFixed(1)} FPS · ${t.bufferDepthMs}ms Buf`;

    // Update sparkline history (no scaling animations -> zero visual jitter)
    pushHistory(appState.historyJbuf, Math.min(1, t.bufferDepthMs / 400));
    pushHistory(appState.historySpeech, appState.latestAudioTelemetry.p_speech || 0);
    pushHistory(
      appState.historyLsnr,
      Math.max(0, Math.min(1, ((appState.latestAudioTelemetry.lsnr_db || 0) + 15) / 45))
    );
    drawSparkline();
  },
  onEvent: (tag, msg) => addEventLog(tag.toUpperCase(), msg),
});

function pushHistory(arr, val) {
  arr.shift();
  arr.push(val);
}

function setStageStatus(text, tone = "green") {
  els.stageStatus.textContent = text;
  els.stageDot.className = "status-dot" + (tone === "amber" ? " amber" : tone === "red" ? " red" : "");
}

function addEventLog(tag, msg) {
  const now = new Date().toLocaleTimeString([], { hour12: false });
  const div = document.createElement("div");
  div.className = "event-line";
  div.innerHTML = `<span class="ts">[${now}]</span> <span class="tag">${escapeHtml(tag)}</span> ${escapeHtml(msg)}`;
  els.eventLog.appendChild(div);
  while (els.eventLog.children.length > 80) {
    els.eventLog.removeChild(els.eventLog.firstChild);
  }
  els.eventLog.scrollTop = els.eventLog.scrollHeight;
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showBackchannelToast(text) {
  els.backchannelToast.textContent = text;
  els.backchannelToast.classList.add("show");
  clearTimeout(appState.toastTimer);
  appState.toastTimer = setTimeout(() => {
    els.backchannelToast.classList.remove("show");
  }, 2800);
}

function sendControl(obj) {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(JSON.stringify(obj));
  }
}

/* ==========================================================================
   Bootstrap Config & Pre-Warmed Pool Status
   ========================================================================== */

async function loadInitialConfig() {
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    if (els.badgeCloudText && cfg.model && cfg.region) {
      els.badgeCloudText.textContent = `${cfg.model} · ${cfg.region} · ${cfg.project_display || "gcp-adc"}`;
    }
    appState.rankedVoices = cfg.ranked_voices || [];

    // Populate voice dropdown sorted by Mel-Spectrogram match rank
    if (appState.rankedVoices.length > 0) {
      els.selectVoice.innerHTML = "";
      appState.rankedVoices.forEach((v, idx) => {
        const opt = document.createElement("option");
        opt.value = v.voice_name;
        opt.textContent = `#${idx + 1} ${v.voice_name} (${v.trait}) — ${v.composite_score.toFixed(1)} Match`;
        if (v.voice_name === cfg.default_voice) opt.selected = true;
        els.selectVoice.appendChild(opt);
      });
      updateVoiceCard(cfg.default_voice);
      populateMelTable(appState.rankedVoices);
    }
    updatePoolBadge(cfg.warm_pool);
  } catch (err) {
    addEventLog("WARN", `Failed to load config: ${err.message}`);
  }
}

async function pollHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    updatePoolBadge(h.warm_pool);
    els.dotAdc.className = h.adc?.authenticated ? "status-dot" : "status-dot rose";
  } catch {}
}

function updatePoolBadge(pool) {
  if (!pool) return;
  const ready = pool.ready_count || 0;
  if (ready > 0) {
    els.poolText.textContent = `${ready} Warm WS Ready · 0ms Handshake`;
  } else {
    els.poolText.textContent = "Pre-Warming asia-south1 WS...";
  }
}

function updateVoiceCard(voiceName) {
  const v = appState.rankedVoices.find((x) => x.voice_name === voiceName) || appState.rankedVoices[0];
  if (!v) return;
  els.cardVoiceName.textContent = `${v.voice_name} (${v.trait})`;
  els.cardVoiceScore.textContent = `${v.composite_score.toFixed(1)} / 100`;
  els.cardVoiceF0.textContent = `${v.f0_median_hz.toFixed(1)} Hz`;
  els.cardVoiceCent.textContent = `${Math.round(v.spectral_centroid_hz)} Hz`;
  els.cardVoiceMfcc.textContent = v.mfcc_cosine.toFixed(3);
  els.cardVoiceDf0.textContent = `${v.f0_diff_semitones.toFixed(2)} st`;
}

function populateMelTable(voices) {
  els.melVoiceTableBody.innerHTML = "";
  voices.forEach((v, idx) => {
    const tr = document.createElement("tr");
    if (idx === 0) tr.className = "winner";
    tr.innerHTML = `
      <td>#${idx + 1}</td>
      <td>${escapeHtml(v.voice_name)}</td>
      <td>${escapeHtml(v.trait)}</td>
      <td>${v.composite_score.toFixed(2)}</td>
      <td>${v.mel_rmse_db.toFixed(2)}</td>
      <td>${v.mfcc_cosine.toFixed(4)}</td>
      <td>${v.f0_median_hz.toFixed(1)} Hz</td>
      <td>${v.f0_diff_semitones.toFixed(2)}</td>
      <td>${Math.round(v.spectral_centroid_hz)} Hz</td>
    `;
    els.melVoiceTableBody.appendChild(tr);
  });
}

/* ==========================================================================
   Microphone Capture + Dual-Input NLMS AEC (48 kHz -> 20 ms Int16 PCM Binary)
   ========================================================================== */

async function startMicCapture() {
  if (appState.micStream) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 48000,
        echoCancellation: true,
        autoGainControl: true,
        // Disable browser NS so backend DeepFilterNet v3 performs neural speech enhancement cleanly
        noiseSuppression: false,
      },
    });

    // Share the exact same 48 kHz AudioContext as AvatarPlaybackEngine so far-end reference is sample-locked!
    const { audioCtx, farEndNode } = avatarEngine.getAecReferenceTap();
    if (!appState.micModuleLoaded) {
      await audioCtx.audioWorklet.addModule("/static/js/mic-worklet.js");
      appState.micModuleLoaded = true;
    }

    const micSource = audioCtx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(audioCtx, "mic-capture-20ms", {
      numberOfInputs: 2,
      numberOfOutputs: 1,
      channelCount: 1,
      processorOptions: {
        chunkSamples: 960, // Exact 20 ms @ 48 kHz
        aecEnabled: appState.aecEnabled,
        speakerMode: true,
      },
    });
    // Silent sink guarantees Chromium always schedules process() without echoing mic to speakers!
    const silentSink = audioCtx.createGain();
    silentSink.gain.value = 0.0;
    worklet.connect(silentSink);
    silentSink.connect(audioCtx.destination);
    appState.micSilentSink = silentSink;

    // Input 0: Laptop Microphone | Input 1: Exact Far-End Avatar Speaker Reference
    micSource.connect(worklet, 0, 0);
    if (farEndNode) {
      farEndNode.connect(worklet, 0, 1);
    }

    worklet.port.onmessage = (e) => {
      if (e.data?.aecStats) {
        const s = e.data.aecStats;
        if (!s.aecEnabled) {
          els.mAec.textContent = "Bypassed (HW AEC Only)";
          els.aecSub.textContent = "NLMS Off";
        } else if (s.farEndActive) {
          const stateTxt = s.doubleTalk
            ? "Double-Talk (Barge-In Pass)"
            : s.echoSuppressed
            ? "Speaker Echo Suppressed"
            : "Adapting Filter";
          els.mAec.textContent = `${stateTxt} · +${s.erleDb.toFixed(1)} dB ERLE`;
          els.mAecSub.textContent = `Gain: ${Math.round(s.gain * 100)}% · 768-tap 96ms NLMS locked to speaker ref`;
          els.aecSub.textContent = `+${s.erleDb.toFixed(0)}dB ERLE`;
        } else {
          els.mAec.textContent = "Armed · Speaker Quiet (100% Mic Gain)";
          els.aecSub.textContent = "HW + NLMS · 100% Mic";
        }
      }
      if (!appState.connected || appState.micMuted) return;
      if (appState.ws && appState.ws.readyState === WebSocket.OPEN && e.data?.pcm) {
        appState.ws.send(e.data.pcm);
      }
    };

    appState.micStream = stream;
    appState.micSourceNode = micSource;
    appState.micWorklet = worklet;
    addEventLog("AEC", `Dual-input 48 kHz AEC active (HW AEC + 768-tap NLMS + Speaker RES)`);
  } catch (err) {
    addEventLog("MIC_WARN", `Microphone unavailable (${err.message}) — text & quick prompts active`);
  }
}

function stopMicCapture() {
  if (appState.micSourceNode) {
    try {
      appState.micSourceNode.disconnect();
    } catch {}
    appState.micSourceNode = null;
  }
  if (appState.micWorklet) {
    try {
      const { farEndNode } = avatarEngine.getAecReferenceTap();
      if (farEndNode) farEndNode.disconnect(appState.micWorklet);
      appState.micWorklet.disconnect();
    } catch {}
    appState.micWorklet = null;
  }
  if (appState.micSilentSink) {
    try {
      appState.micSilentSink.disconnect();
    } catch {}
    appState.micSilentSink = null;
  }
  if (appState.micStream) {
    appState.micStream.getTracks().forEach((t) => t.stop());
    appState.micStream = null;
  }
}

/* ==========================================================================
   Session Start / Stop & WebSocket Handling
   ========================================================================== */

async function startSession() {
  if (appState.connected || appState.connecting) return;
  appState.connecting = true;
  setStageStatus("Claiming Pre-Warmed Gemini 3.8 Live Session...", "amber");

  const modality = els.selectModality.value;
  await avatarEngine.startSession(modality);
  await startMicCapture();

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  appState.ws = ws;

  ws.onopen = () => {
    sendControl({
      type: "start_session",
      avatar_name: els.selectAvatar.value,
      voice_name: els.selectVoice.value,
      decision_mode: appState.decisionMode,
      response_modality: modality,
      denoiser_enabled: appState.denoiserEnabled,
      dead_air_enabled: appState.deadAirEnabled,
      greet: true,
    });
  };

  ws.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      avatarEngine.handleBinaryFrame(event.data);
      return;
    }
    try {
      const msg = JSON.parse(event.data);
      handleServerJson(msg);
    } catch (err) {
      console.warn("Invalid server JSON:", err);
    }
  };

  ws.onclose = () => {
    cleanupSessionUi();
  };

  ws.onerror = () => {
    addEventLog("ERROR", "WebSocket connection error");
    cleanupSessionUi();
  };
}

function endSession() {
  sendControl({ type: "end_session" });
  if (appState.ws) {
    try {
      appState.ws.close();
    } catch {}
    appState.ws = null;
  }
  cleanupSessionUi();
}

function cleanupSessionUi() {
  appState.connected = false;
  appState.connecting = false;
  stopMicCapture();
  avatarEngine.stop();
  els.avatarVideo.classList.remove("live");
  els.btnSession.classList.remove("active");
  els.btnSessionLabel.textContent = "Start Consultation";
  els.btnMic.disabled = true;
  setStageStatus("Standby · Pre-Warmed Session Ready", "amber");
  els.deadAirLabel.textContent = "Silence: 0.0s / 10.0s";
  els.deadAirFill.style.width = "0%";
  pollHealth();
}

function handleServerJson(msg) {
  switch (msg.type) {
    case "session_ready": {
      appState.connected = true;
      appState.connecting = false;
      els.btnSession.classList.add("active");
      els.btnSessionLabel.textContent = "End Consultation";
      els.btnMic.disabled = false;
      updatePoolBadge(msg.pool_status);

      els.mHandshake.textContent = `${msg.claim_latency_ms} ms`;
      els.mHandshakeSub.textContent = msg.prewarmed
        ? `PRE-WARMED HIT (saved ${Math.round(msg.ws_connect_ms + msg.setup_ms)}ms)`
        : `Cold open (${msg.ws_connect_ms}ms + ${msg.setup_ms}ms)`;

      setStageStatus("Live · Meera Nair Connected", "emerald");
      appendSystemBubble(
        msg.prewarmed
          ? `Connected in ${msg.claim_latency_ms} ms via Pre-Warmed Pool · Mode: ${msg.config.decision_mode.toUpperCase()}`
          : `Connected in ${msg.claim_latency_ms} ms · Mode: ${msg.config.decision_mode.toUpperCase()}`
      );
      addEventLog("SESSION", `Ready (${msg.session_id.slice(0, 8)}...) prewarmed=${msg.prewarmed} claim=${msg.claim_latency_ms}ms`);
      break;
    }

    case "model_turn_start": {
      if (typeof msg.ttfb_ms === "number") {
        els.mTtfb.textContent = `${Math.round(msg.ttfb_ms)} ms`;
      }
      // Close any open user bubble cleanly before model responds
      appState.activeUserBubble = null;
      break;
    }

    case "transcript": {
      handleTranscript(msg);
      break;
    }

    case "grounding": {
      renderGrounding(msg);
      addEventLog("SEARCH", `Grounded via Google Search (${msg.sources?.length || 0} sources)`);
      break;
    }

    case "interrupted": {
      avatarEngine.flushForInterrupt(msg.turn_id);
      closeActiveModelBubble(true);
      addEventLog("BARGE_IN", `Server interrupted -> flushed buffer (Turn #${msg.turn_id})`);
      setStageStatus("Interrupted · Listening to You", "emerald");
      break;
    }

    case "prosodia_barge_in": {
      avatarEngine.flushForInterrupt(msg.turn_id);
      closeActiveModelBubble(true);
      addEventLog("AUDIOJEV_BARGE_IN", msg.reason);
      setStageStatus("Barge-In Confirmed · Listening", "emerald");
      break;
    }

    case "backchannel_suppressed": {
      els.mBc.textContent = String(msg.total_suppressed);
      showBackchannelToast(`Backchannel Suppressed (${msg.duration_ms}ms) · Avatar Uninterrupted`);
      // Log cleanly in Telemetry Audit Log only (keeps Transcript panel calm and jump-free!)
      addEventLog("BACKCHANNEL", msg.reason);
      break;
    }

    case "prosodia_decision": {
      addEventLog("AUDIOJEV", `${msg.action}: ${msg.reason} (${msg.latency_ms}ms)`);
      break;
    }

    case "vad_signal": {
      const vt = msg.event?.voiceActivityType || msg.event?.type || "EVENT";
      addEventLog("GEMINI_VAD", `${vt} (${msg.event?.audioOffset || ""})`);
      break;
    }

    case "audio_telemetry": {
      appState.latestAudioTelemetry = msg;
      els.mDf3.textContent = msg.denoiser_enabled ? `${msg.df_latency_ms} ms` : "Bypassed";
      els.mLsnr.textContent = msg.denoiser_enabled
        ? `LSNR: ${msg.lsnr_db} dB · Atten: -${msg.attenuation_db} dB`
        : "DeepFilterNet v3 Off";
      els.denoiseSub.textContent = msg.denoiser_enabled
        ? `48 kHz · ${msg.df_latency_ms}ms · ${msg.lsnr_db}dB`
        : "48 kHz · Bypassed";

      if (msg.mode === "prosodia") {
        els.mJev.textContent = `${msg.jev_latency_ms ?? 0} ms`;
        els.mJevP.textContent = `p(speech): ${(msg.p_speech || 0).toFixed(2)} · ${msg.prosodia_state}`;
        els.mBc.textContent = String(msg.backchannels_suppressed || 0);
        els.mBarge.textContent = `True barge-ins: ${msg.true_barge_ins || 0}`;
      } else {
        els.mJev.textContent = "VAD Mode";
        els.mJevP.textContent = `400ms pre · 800ms sil · HIGH end`;
      }
      break;
    }

    case "dead_air_tick": {
      const pct = Math.min(100, (msg.elapsed_s / msg.threshold_s) * 100);
      els.deadAirLabel.textContent = `Silence: ${msg.elapsed_s.toFixed(1)}s / ${msg.threshold_s.toFixed(0)}s`;
      els.deadAirFill.style.width = `${pct.toFixed(1)}%`;
      break;
    }

    case "dead_air_nudge": {
      appendSystemBubble(`Dead-air silence exceeded ${msg.threshold_s}s — Meera is gently checking in (#${msg.nudge_count})`);
      addEventLog("DEAD_AIR", `Triggered avatar nudge #${msg.nudge_count} (manual=${msg.manual})`);
      break;
    }

    case "turn_complete": {
      closeActiveModelBubble(false);
      if (typeof msg.mux_av_offset_ms === "number") {
        els.mMuxOffset.textContent = `${msg.mux_av_offset_ms > 0 ? "+" : ""}${msg.mux_av_offset_ms.toFixed(1)} ms`;
      }
      break;
    }

    case "session_resuming": {
      setStageStatus("Transparent Session Resumption...", "amber");
      addEventLog("RESUME", `Reconnecting (${msg.reason}) handle=${msg.has_handle}`);
      break;
    }

    case "session_resumed": {
      setStageStatus("Live · Session Resumed Seamlessly", "emerald");
      addEventLog("RESUME", `Resumed (${msg.session_id.slice(0, 8)}...) replayed=${msg.replayed_frames} frames`);
      break;
    }

    case "usage": {
      const tot = msg.data?.totalTokenCount || 0;
      els.mTokens.textContent = `Tokens: ${tot.toLocaleString()}`;
      break;
    }

    case "error": {
      addEventLog("ERROR", msg.message || "Unknown server error");
      appendSystemBubble(`Error: ${msg.message}`);
      break;
    }
  }
}

/* ==========================================================================
   Transcript & Grounding Rendering (Respects finished & interrupted signals)
   ========================================================================== */

function createBubble(role, initialText = "") {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  const label = role === "user" ? "Employee" : "Meera Nair · CHRO";
  const timeStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  div.innerHTML = `<div class="bubble-meta"><span>${label}</span><span>${timeStr}</span></div><div class="bubble-text"></div>`;
  div.querySelector(".bubble-text").textContent = initialText;
  els.transcriptList.appendChild(div);
  els.transcriptList.scrollTop = els.transcriptList.scrollHeight;
  return div;
}

function appendSystemBubble(text) {
  const div = document.createElement("div");
  div.className = "bubble system-event";
  div.textContent = text;
  els.transcriptList.appendChild(div);
  els.transcriptList.scrollTop = els.transcriptList.scrollHeight;
}

function handleTranscript(msg) {
  if (msg.role === "user") {
    if (!appState.activeUserBubble) {
      appState.activeUserBubble = createBubble("user", "");
    }
    const textEl = appState.activeUserBubble.querySelector(".bubble-text");
    if (msg.interim) {
      textEl.textContent = msg.text;
    } else if (msg.text) {
      textEl.textContent = (textEl.textContent ? textEl.textContent + " " : "") + msg.text;
    }
    if (msg.finished) {
      appState.activeUserBubble = null;
    }
  } else {
    if (!appState.activeModelBubble) {
      appState.activeModelBubble = createBubble("model", "");
      appState.lastCaptionText = "";
    }
    const textEl = appState.activeModelBubble.querySelector(".bubble-text");
    if (msg.text) {
      textEl.textContent += msg.text;
      appState.lastCaptionText += msg.text;
      // Show latest crisp caption excerpt
      const trimmed = appState.lastCaptionText.trim();
      els.liveCaption.textContent = trimmed.length > 180 ? "…" + trimmed.slice(-178) : trimmed;
    }
    if (msg.finished) {
      appState.activeModelBubble = null;
    }
  }
  // Only auto-scroll transcript if user is already near bottom (no forced jumping)
  const list = els.transcriptList;
  if (list.scrollHeight - list.scrollTop - list.clientHeight < 90) {
    list.scrollTop = list.scrollHeight;
  }
}

function closeActiveModelBubble(wasInterrupted) {
  if (appState.activeModelBubble && wasInterrupted) {
    const textEl = appState.activeModelBubble.querySelector(".bubble-text");
    if (textEl && textEl.textContent.trim()) {
      textEl.textContent += " [interrupted]";
    }
  }
  appState.activeModelBubble = null;
}

function renderGrounding(msg) {
  const sources = msg.sources || [];
  if (sources.length === 0) return;
  els.groundingCard.style.display = "block";
  els.citationLinks.innerHTML = "";
  sources.slice(0, 6).forEach((s) => {
    const a = document.createElement("a");
    a.className = "citation-chip";
    a.href = s.uri || "#";
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.textContent = s.title || "Policy Source";
    els.citationLinks.appendChild(a);
  });
}

/* ==========================================================================
   Streaming Canvas Sparkline (AudioJev, Jitter Buffer, DeepFilterNet3 LSNR)
   ========================================================================== */

function drawSparkline() {
  const canvas = els.telemetryCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Light-mode Google Material grid lines & authentic Google palette series
  ctx.strokeStyle = "#e0e3e7";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (h * i) / 4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const drawSeries = (arr, color, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = (i / (arr.length - 1)) * w;
      const y = h - 6 - Math.max(0, Math.min(1, v)) * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawSeries(appState.historyLsnr, "#1e8e3e", [4, 3]);
  drawSeries(appState.historyJbuf, "#f9ab00");
  drawSeries(appState.historySpeech, "#1a73e8");
}

/* ==========================================================================
   UI Event Wiring
   ========================================================================== */

els.btnSession.addEventListener("click", () => {
  if (appState.connected) endSession();
  else startSession();
});

els.btnMic.addEventListener("click", () => {
  appState.micMuted = !appState.micMuted;
  els.btnMic.classList.toggle("muted", appState.micMuted);
  els.iconMicOn.style.display = appState.micMuted ? "none" : "block";
  els.iconMicOff.style.display = appState.micMuted ? "block" : "none";
  sendControl({ type: "update_settings", mic_muted: appState.micMuted });
  addEventLog("MIC", appState.micMuted ? "Muted" : "Unmuted");
});

// Toggle: Prosodia (AudioJev) <-> Gemini Native VAD
els.toggleDecisionMode.addEventListener("click", async () => {
  const isVad = els.toggleDecisionMode.getAttribute("aria-checked") !== "true";
  els.toggleDecisionMode.setAttribute("aria-checked", String(isVad));
  appState.decisionMode = isVad ? "vad" : "prosodia";

  if (isVad) {
    els.decisionModeLabel.textContent = "Gemini Native VAD";
    els.decisionModeSub.textContent = "400ms pre · 800ms sil · High end";
    addEventLog("DECISION_MODE", "Switched to Gemini Native VAD (prefix=400ms, silence=800ms, start=default, end=high)");
  } else {
    els.decisionModeLabel.textContent = "Prosodia (AudioJev)";
    els.decisionModeSub.textContent = "Backchannel Guard · 160ms";
    addEventLog("DECISION_MODE", "Switched to Prosodia (AudioJev) turn-taking & backchannel suppression");
  }

  if (appState.connected) {
    sendControl({ type: "switch_decision_mode", decision_mode: appState.decisionMode });
  } else {
    requestPrewarm();
  }
});

// Toggle: DeepFilterNet v3 Denoiser
els.toggleDenoiser.addEventListener("click", () => {
  const enabled = els.toggleDenoiser.getAttribute("aria-checked") !== "true";
  els.toggleDenoiser.setAttribute("aria-checked", String(enabled));
  appState.denoiserEnabled = enabled;
  els.denoiseSub.textContent = enabled ? "48 kHz · Active" : "48 kHz · Bypassed";
  sendControl({ type: "update_settings", denoiser_enabled: enabled });
  addEventLog("DENOISER", `DeepFilterNet v3 ${enabled ? "ENABLED" : "BYPASSED"}`);
});

// Toggle: Speaker-Safe AEC (Hardware AEC + Dual-Input NLMS + Residual Echo Suppressor)
els.toggleAec.addEventListener("click", () => {
  const enabled = els.toggleAec.getAttribute("aria-checked") !== "true";
  els.toggleAec.setAttribute("aria-checked", String(enabled));
  appState.aecEnabled = enabled;
  els.aecSub.textContent = enabled ? "HW + NLMS · Active" : "HW Only · NLMS Off";
  if (appState.micWorklet) {
    appState.micWorklet.port.postMessage({ aecEnabled: enabled, speakerMode: enabled });
  }
  addEventLog("AEC", `Dual-Input NLMS Speaker AEC ${enabled ? "ENABLED" : "DISABLED"}`);
});

// Toggle: 10s Dead-Air Silence Nudge
els.toggleDeadAir.addEventListener("click", () => {
  const enabled = els.toggleDeadAir.getAttribute("aria-checked") !== "true";
  els.toggleDeadAir.setAttribute("aria-checked", String(enabled));
  appState.deadAirEnabled = enabled;
  sendControl({ type: "update_settings", dead_air_enabled: enabled });
  addEventLog("DEAD_AIR", `10s silence nudge ${enabled ? "ENABLED" : "DISABLED"}`);
});

// Avatar & Voice Selectors -> update preview & pre-warm selected combo
els.selectAvatar.addEventListener("change", () => {
  const name = els.selectAvatar.value;
  els.avatarPoster.src = `/static/assets/avatars/${name}.jpg`;
  if (!appState.connected) requestPrewarm();
});

els.selectVoice.addEventListener("change", () => {
  updateVoiceCard(els.selectVoice.value);
  if (!appState.connected) requestPrewarm();
});

els.selectModality.addEventListener("change", () => {
  if (!appState.connected) requestPrewarm();
});

async function requestPrewarm() {
  try {
    const res = await fetch("/api/prewarm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        avatar_name: els.selectAvatar.value,
        voice_name: els.selectVoice.value,
        decision_mode: appState.decisionMode,
        response_modality: els.selectModality.value,
      }),
    });
    const d = await res.json();
    updatePoolBadge(d.warm_pool);
  } catch {}
}

// Quick Policy Topics
document.querySelectorAll(".topic-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const prompt = btn.getAttribute("data-prompt");
    if (!appState.connected) {
      await startSession();
      // Wait briefly for session_ready then send prompt
      setTimeout(() => sendControl({ type: "send_text", text: prompt }), 1200);
    } else {
      sendControl({ type: "send_text", text: prompt });
    }
  });
});

// Text fallback submit
els.textForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const txt = els.textPrompt.value.trim();
  if (!txt) return;
  els.textPrompt.value = "";
  if (!appState.connected) {
    await startSession();
    setTimeout(() => sendControl({ type: "send_text", text: txt }), 1200);
  } else {
    sendControl({ type: "send_text", text: txt });
  }
});

// Right Panel Tabs
function switchTab(tab) {
  const isTranscript = tab === "transcript";
  els.tabTranscript.setAttribute("aria-selected", String(isTranscript));
  els.tabTelemetry.setAttribute("aria-selected", String(!isTranscript));
  els.paneTranscript.classList.toggle("active", isTranscript);
  els.paneTelemetry.classList.toggle("active", !isTranscript);
  if (!isTranscript) drawSparkline();
}

els.tabTranscript.addEventListener("click", () => switchTab("transcript"));
els.tabTelemetry.addEventListener("click", () => switchTab("telemetry"));

// Lip-Sync & Jitter Buffer Calibration Sliders
els.sliderPreroll.addEventListener("input", () => {
  const v = Number(els.sliderPreroll.value);
  els.valPreroll.textContent = `${v} ms`;
  avatarEngine.setPreRollMs(v);
});

els.sliderSyncOffset.addEventListener("input", () => {
  const v = Number(els.sliderSyncOffset.value);
  els.valSyncOffset.textContent = `${v > 0 ? "+" : ""}${v} ms`;
  avatarEngine.setAudioDelayOffsetMs(v);
});

els.btnResyncQuick.addEventListener("click", () => avatarEngine.resyncToLiveEdge());
els.btnResyncPanel.addEventListener("click", () => avatarEngine.resyncToLiveEdge());
els.btnTestNudge.addEventListener("click", () => sendControl({ type: "trigger_dead_air_nudge" }));

// Mel-Spectrogram Modal
const openMel = () => els.melModal.classList.add("open");
const closeMel = () => els.melModal.classList.remove("open");
els.btnOpenMel.addEventListener("click", openMel);
els.btnInspectMel.addEventListener("click", openMel);
els.btnCloseMel.addEventListener("click", closeMel);
els.melModal.addEventListener("click", (e) => {
  if (e.target === els.melModal) closeMel();
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeMel();
});

// Initialize
loadInitialConfig();
pollHealth();
setInterval(pollHealth, 8000);
drawSparkline();
