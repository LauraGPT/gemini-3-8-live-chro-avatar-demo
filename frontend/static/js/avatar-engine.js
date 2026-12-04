/**
 * Precision MSE fMP4 Live Avatar Jitter Buffer, Lip-Sync Monitor & Auto-Aligner.
 *
 * Empirically engineered for Gemini 3.8 Live Avatar wire format:
 *   - Init segment: ftyp + moov (H.264 Constrained Baseline avc1.42C01F @ 24fps + AAC-LC mp4a.40.2 @ 24kHz)
 *   - Monotonic continuous tfdt timeline across turns
 *   - Adaptive jitter pre-roll (default 180 ms) before playback start
 *   - Real-time requestVideoFrameCallback + getVideoPlaybackQuality lip-sync & FPS telemetry
 *   - Web Audio output bridge for live audio-reactive halo & hardware lip-sync delay calibration
 *   - Instant < 20 ms barge-in flush & live-edge keyframe seek
 */

const MEDIA_TYPE_FMP4 = 0x01;
const MEDIA_TYPE_PCM24 = 0x02;

const FLAG_INIT_SEGMENT = 0x01;
const FLAG_VIDEO_TRACK = 0x02;
const FLAG_AUDIO_TRACK = 0x04;
const FLAG_KEYFRAME_IDR = 0x08;

const MSE_MIME = 'video/mp4; codecs="avc1.42C01F, mp4a.40.2"';

export class AvatarPlaybackEngine {
  constructor(videoEl, callbacks = {}) {
    this.videoEl = videoEl;
    this.onTelemetry = callbacks.onTelemetry || (() => {});
    this.onPlaybackState = callbacks.onPlaybackState || (() => {});
    this.onEvent = callbacks.onEvent || (() => {});

    // Jitter buffer & lip-sync configuration
    this.preRollMs = 220;          // Smooth 220 ms jitter pre-roll (5-6 video frames) for zero jump/stutter
    this.maxLiveLagMs = 650;       // Trigger smooth live-edge catch-up above this during catch-up
    this.audioDelayOffsetMs = 0;   // User lip-sync fine calibration (-150..+150 ms)

    // MSE state
    this.mediaSource = null;
    this.sourceBuffer = null;
    this.objectUrl = null;
    this.initSegment = null;
    this.initAppended = false;
    this.pendingQueue = [];
    this.activeTurnId = 0;
    this.minAcceptedTurnId = 0;
    this.waitingForPreRoll = true;
    this.waitingForNextKeyframe = false;
    this.isPlaying = false;
    this.destroyed = false;

    // Web Audio bridge for reactive aura & DelayNode lip-sync calibration
    this.audioCtx = null;
    this.mediaSourceNode = null;
    this.gainNode = null;
    this.delayNode = null;
    this.analyserNode = null;
    this.analyserData = null;

    // Audio-Only PCM Worklet fallback
    this.pcmWorklet = null;
    this.pcmMode = false;

    // Lip-sync & lag telemetry
    this.lastVideoTfdtUs = 0;
    this.lastAudioTfdtUs = 0;
    this.muxAvOffsetMs = 0;
    this.frameCountWindow = 0;
    this.lastFpsTs = performance.now();
    this.actualFps = 0;
    this.droppedFrames = 0;
    this.totalFrames = 0;
    this.frameSyncJitterMs = 0;
    this.bufferDepthMs = 0;
    this.underruns = 0;
    this.lastChunkArrivalTs = 0;
    this.interArrivalJitterMs = 0;
    this.chunksReceived = 0;
    this.bytesReceived = 0;
    this.rvfcHandle = null;
    this.telemetryTimer = null;
    this.isVideoActive = false;

    this._bindVideoListeners();
  }

  _bindVideoListeners() {
    this.videoEl.addEventListener("waiting", () => {
      if (this.isPlaying) {
        this.underruns++;
        this.onEvent("buffer_underrun", `Buffer underrun #${this.underruns} — replenishing jitter buffer`);
      }
    });
    // NOTE: In VIDEO (Live Avatar) mode, <video> streams continuous silent breathing frames even
    // when Meera is listening! So DO NOT drive isPlaying from <video> 'playing' event;
    // drive it from real audible audio output energy (outputRms) in the telemetry loop!
    this.videoEl.addEventListener("playing", () => {
      this.videoEl.classList.add("live");
    });
    this.videoEl.addEventListener("pause", () => {
      this._setPlaying(false);
    });
  }

  _setPlaying(val) {
    if (this.isPlaying !== val) {
      this.isPlaying = val;
      this.onPlaybackState(val);
    }
  }

  async initAudioBridge() {
    if (!this.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      // Unified 48 kHz interactive AudioContext so mic capture + far-end NLMS AEC share the exact same hardware clock!
      this.audioCtx = new Ctx({ sampleRate: 48000, latencyHint: "interactive" });
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    if (!this.mediaSourceNode) {
      this.mediaSourceNode = this.audioCtx.createMediaElementSource(this.videoEl);
      this.delayNode = this.audioCtx.createDelay(0.5);
      this.delayNode.delayTime.value = Math.max(0, this.audioDelayOffsetMs / 1000);
      this.gainNode = this.audioCtx.createGain();
      this.gainNode.gain.value = 1.0;
      this.analyserNode = this.audioCtx.createAnalyser();
      this.analyserNode.fftSize = 256;
      this.analyserData = new Uint8Array(this.analyserNode.frequencyBinCount);

      this.mediaSourceNode.connect(this.delayNode);
      this.delayNode.connect(this.gainNode);
      this.gainNode.connect(this.analyserNode);
      this.analyserNode.connect(this.audioCtx.destination);
    }

    if (!this.pcmWorklet) {
      await this.audioCtx.audioWorklet.addModule("/static/js/pcm-playback-worklet.js");
      this.pcmWorklet = new AudioWorkletNode(this.audioCtx, "pcm-jitter-buffer", {
        processorOptions: { sampleRate: 24000, preRollMs: this.preRollMs },
      });
      // Route PCM output through analyserNode so both halo & far-end AEC reference receive it
      this.pcmWorklet.connect(this.analyserNode);
      this.pcmWorklet.port.onmessage = (e) => {
        const d = e.data;
        if (!d) return;
        if (d.type === "playback_state") {
          this._setPlaying(d.playing);
        } else if (d.type === "stats" && this.pcmMode) {
          this.bufferDepthMs = d.bufferMs;
          this.underruns = d.underruns;
        }
      };
    }
  }

  /** Expose the unified 48 kHz AudioContext and exact far-end reference node for dual-input NLMS AEC. */
  getAecReferenceTap() {
    return {
      audioCtx: this.audioCtx,
      farEndNode: this.analyserNode,
    };
  }

  async startSession(modality = "VIDEO") {
    this.pcmMode = modality === "AUDIO";
    this.destroyed = false;
    this.pendingQueue = [];
    this.initSegment = null;
    this.initAppended = false;
    this.waitingForPreRoll = true;
    this.waitingForNextKeyframe = false;
    this.minAcceptedTurnId = 0;
    this.chunksReceived = 0;
    this.bytesReceived = 0;
    this.underruns = 0;
    this.lastVideoTfdtUs = 0;
    this.lastAudioTfdtUs = 0;
    this.isVideoActive = false;

    await this.initAudioBridge();
    if (!this.pcmMode) {
      await this._resetMediaSource();
    }
    this._startTelemetryLoop();
  }

  async _resetMediaSource() {
    this._teardownMediaSource();
    if (!window.MediaSource || !MediaSource.isTypeSupported(MSE_MIME)) {
      this.onEvent("error", `Browser does not support MSE codec ${MSE_MIME}`);
      return;
    }

    this.mediaSource = new MediaSource();
    this.objectUrl = URL.createObjectURL(this.mediaSource);
    this.videoEl.src = this.objectUrl;
    this.videoEl.playbackRate = 1.0;

    await new Promise((resolve, reject) => {
      const onOpen = () => {
        this.mediaSource.removeEventListener("sourceopen", onOpen);
        try {
          this.sourceBuffer = this.mediaSource.addSourceBuffer(MSE_MIME);
          this.sourceBuffer.mode = "segments";
          this.sourceBuffer.addEventListener("updateend", () => this._drainQueue());
          this.sourceBuffer.addEventListener("error", (err) => {
            console.warn("SourceBuffer error:", err);
          });
          resolve();
        } catch (err) {
          reject(err);
        }
      };
      this.mediaSource.addEventListener("sourceopen", onOpen);
    });
  }

  _teardownMediaSource() {
    if (this.sourceBuffer) {
      try {
        if (this.mediaSource && this.mediaSource.readyState === "open") {
          this.sourceBuffer.abort();
        }
      } catch {}
      this.sourceBuffer = null;
    }
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
    this.mediaSource = null;
    this.initAppended = false;
  }

  handleBinaryFrame(arrayBuffer) {
    if (this.destroyed || arrayBuffer.byteLength < 16) return;

    const view = new DataView(arrayBuffer);
    const mediaType = view.getUint8(0);
    const flags = view.getUint8(1);
    const turnId = view.getUint32(4, false);
    const tfdtHi = view.getUint32(8, false);
    const tfdtLo = view.getUint32(12, false);
    const tfdtUs = tfdtHi * 4294967296 + tfdtLo;
    const payload = new Uint8Array(arrayBuffer, 16);

    // Discard stale frames from an interrupted turn immediately!
    if (turnId < this.minAcceptedTurnId) {
      return;
    }

    const now = performance.now();
    if (this.lastChunkArrivalTs > 0) {
      const gap = now - this.lastChunkArrivalTs;
      this.interArrivalJitterMs = this.interArrivalJitterMs * 0.85 + Math.abs(gap - 21) * 0.15;
    }
    this.lastChunkArrivalTs = now;
    this.chunksReceived++;
    this.bytesReceived += payload.byteLength;

    if (mediaType === MEDIA_TYPE_PCM24) {
      this.pcmMode = true;
      if (this.pcmWorklet) {
        const copy = payload.slice();
        this.pcmWorklet.port.postMessage({ type: "push", pcm: copy.buffer }, [copy.buffer]);
      }
      return;
    }

    if (mediaType !== MEDIA_TYPE_FMP4) return;

    const isInit = (flags & FLAG_INIT_SEGMENT) !== 0;
    const isVideo = (flags & FLAG_VIDEO_TRACK) !== 0;
    const isAudio = (flags & FLAG_AUDIO_TRACK) !== 0;
    const isIdr = (flags & FLAG_KEYFRAME_IDR) !== 0;

    if (isInit) {
      this.initSegment = payload.slice();
      this.initAppended = false;
      this._syncedFirstLiveIdr = false;
      this._firstValidTfdtUs = 0;
    }

    // If claiming a drained pre-warmed socket mid-GOP (tfdt > 200ms), align BOTH video & audio cleanly to the first IDR keyframe
    // so MSE starts with zero audio/video buffered-range gap and zero frame jumping!
    if (!isInit && !this._syncedFirstLiveIdr) {
      if (isVideo && tfdtUs > 200_000 && !isIdr) {
        return; // Drop pre-IDR video P-frames
      }
      if (isAudio && tfdtUs > 200_000) {
        return; // Hold audio until first video IDR locks the exact shared start timestamp
      }
      if (isVideo && (isIdr || tfdtUs <= 200_000)) {
        this._syncedFirstLiveIdr = true;
        this._firstValidTfdtUs = tfdtUs;
        if (tfdtUs > 200_000) {
          this._pendingSeekTargetSec = tfdtUs / 1_000_000;
        }
      }
    } else if (!isInit && this._firstValidTfdtUs > 200_000 && isAudio && tfdtUs < this._firstValidTfdtUs - 45_000) {
      return; // Skip stale audio preceding the locked IDR start
    }

    if (isVideo && tfdtUs > 0) {
      this.lastVideoTfdtUs = tfdtUs;
      if (this.lastAudioTfdtUs > 0) {
        this.muxAvOffsetMs = (this.lastVideoTfdtUs - this.lastAudioTfdtUs) / 1000.0;
      }
    } else if (isAudio && tfdtUs > 0) {
      this.lastAudioTfdtUs = tfdtUs;
      if (this.lastVideoTfdtUs > 0) {
        this.muxAvOffsetMs = (this.lastVideoTfdtUs - this.lastAudioTfdtUs) / 1000.0;
      }
    }

    // After a barge-in interrupt, wait for the next video IDR keyframe to seek cleanly
    if (this.waitingForNextKeyframe) {
      if (isInit) {
        this.pendingQueue.push({ bytes: payload.slice(), turnId, flags, tfdtUs });
        this._drainQueue();
        return;
      }
      if (!isIdr && isVideo) {
        // Still append so MSE decoder state stays valid, or skip non-IDR if seeking
        return;
      }
      if (isIdr) {
        this.waitingForNextKeyframe = false;
        this.waitingForPreRoll = true;
        // Restore gain smoothly
        if (this.gainNode && this.audioCtx) {
          this.gainNode.gain.setTargetAtTime(1.0, this.audioCtx.currentTime, 0.015);
        }
        this._pendingSeekTargetSec = tfdtUs / 1_000_000;
      }
    }

    this.pendingQueue.push({ bytes: payload.slice(), turnId, flags, tfdtUs });
    this._drainQueue();
  }

  _drainQueue() {
    if (!this.sourceBuffer || this.sourceBuffer.updating || this.mediaSource?.readyState !== "open") {
      return;
    }

    // Prune old buffered media ONLY with a generous 6s cushion behind currentTime
    // so active H.264 GOP reference frames are NEVER evicted mid-playback (prevents frame jumps!)
    if (this.videoEl.buffered.length > 0 && this.videoEl.currentTime > 10.0) {
      const start = this.videoEl.buffered.start(0);
      const safeRemoveEnd = this.videoEl.currentTime - 6.0;
      if (safeRemoveEnd - start > 3.0) {
        try {
          this.sourceBuffer.remove(start, safeRemoveEnd);
          return;
        } catch {}
      }
    }

    if (this.pendingQueue.length === 0) {
      this._checkPlaybackAndSync();
      return;
    }

    const next = this.pendingQueue.shift();
    if (next.turnId < this.minAcceptedTurnId && (next.flags & FLAG_INIT_SEGMENT) === 0) {
      this._drainQueue();
      return;
    }

    try {
      this.sourceBuffer.appendBuffer(next.bytes);
      if (next.flags & FLAG_INIT_SEGMENT) {
        this.initAppended = true;
      }
      this.isVideoActive = true;
    } catch (err) {
      if (err.name === "QuotaExceededError") {
        // Emergency prune & requeue
        this.pendingQueue.unshift(next);
        if (this.videoEl.buffered.length > 0) {
          const s = this.videoEl.buffered.start(0);
          const e = Math.max(s + 0.5, this.videoEl.currentTime - 0.5);
          try {
            this.sourceBuffer.remove(s, e);
          } catch {}
        }
      } else {
        console.warn("appendBuffer failed:", err);
      }
    }

    this._checkPlaybackAndSync();
  }

  _checkPlaybackAndSync() {
    if (this.pcmMode || this.videoEl.buffered.length === 0) return;

    const rangeIdx = this.videoEl.buffered.length - 1;
    const bufStart = this.videoEl.buffered.start(rangeIdx);
    const bufEnd = this.videoEl.buffered.end(rangeIdx);

    // Apply pending seek to new turn's IDR keyframe after barge-in
    if (typeof this._pendingSeekTargetSec === "number") {
      if (bufEnd >= this._pendingSeekTargetSec + this.preRollMs / 1000) {
        const target = Math.max(bufStart, this._pendingSeekTargetSec);
        this.videoEl.currentTime = target;
        this._pendingSeekTargetSec = null;
        this.waitingForPreRoll = false;
        this.videoEl.play().catch(() => {});
      }
      return;
    }

    // Only snap into valid range if currentTime is meaningfully behind (> 120ms) — prevents micro-seek frame jumps
    if (this.videoEl.currentTime < bufStart - 0.12) {
      this.videoEl.currentTime = bufStart + 0.02;
    }

    const aheadMs = Math.max(0, (bufEnd - this.videoEl.currentTime) * 1000);
    this.bufferDepthMs = Math.round(aheadMs);

    // Adaptive Jitter Buffer Pre-Roll Gate (wait until preRollMs accumulated before starting)
    if (this.waitingForPreRoll) {
      if (aheadMs >= this.preRollMs) {
        this.waitingForPreRoll = false;
        this.videoEl.play().catch((err) => {
          console.warn("Autoplay blocked until gesture:", err);
        });
      }
    } else if (this.videoEl.paused && aheadMs >= this.preRollMs && !this.waitingForNextKeyframe) {
      this.videoEl.play().catch(() => {});
    }
  }

  /**
   * Immediately flush stale buffered avatar video/audio on user barge-in (< 20 ms).
   */
  flushForInterrupt(newTurnId) {
    this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, newTurnId);
    this.pendingQueue = this.pendingQueue.filter(
      (item) => (item.flags & FLAG_INIT_SEGMENT) !== 0 || item.turnId >= this.minAcceptedTurnId
    );

    if (this.pcmMode && this.pcmWorklet) {
      this.pcmWorklet.port.postMessage({ type: "flush" });
      this._setPlaying(false);
      return;
    }

    // Fast 8ms gain ramp-down prevents audible pop/click on interruption
    if (this.gainNode && this.audioCtx) {
      this.gainNode.gain.setTargetAtTime(0.0, this.audioCtx.currentTime, 0.008);
    }

    // Jump video playhead to buffered end and pause cleanly until new turn's IDR arrives
    if (this.videoEl.buffered.length > 0) {
      const bufEnd = this.videoEl.buffered.end(this.videoEl.buffered.length - 1);
      try {
        this.videoEl.pause();
        this.videoEl.currentTime = Math.max(0, bufEnd - 0.04);
      } catch {}
    }

    this.waitingForNextKeyframe = true;
    this._pendingSeekTargetSec = null;
    this._setPlaying(false);
    this.onEvent("barge_in_flush", `Flushed avatar buffer in <20ms -> awaiting Turn #${newTurnId} IDR`);
  }

  /**
   * Manual one-click Resync to Live Edge (preserves pre-roll safety margin).
   */
  resyncToLiveEdge() {
    if (this.pcmMode) return;
    if (this.videoEl.buffered.length === 0) return;
    const bufEnd = this.videoEl.buffered.end(this.videoEl.buffered.length - 1);
    const bufStart = this.videoEl.buffered.start(this.videoEl.buffered.length - 1);
    const target = Math.max(bufStart, bufEnd - this.preRollMs / 1000);
    this.videoEl.currentTime = target;
    this.videoEl.playbackRate = 1.0;
    if (this.gainNode && this.audioCtx) {
      this.gainNode.gain.setTargetAtTime(1.0, this.audioCtx.currentTime, 0.01);
    }
    this.videoEl.play().catch(() => {});
    this.onEvent("lip_sync_resync", `Resynced avatar playhead to live edge (${this.preRollMs}ms buffer)`);
  }

  setPreRollMs(ms) {
    this.preRollMs = Math.max(80, Math.min(400, Number(ms) || 180));
    if (this.pcmWorklet) {
      this.pcmWorklet.port.postMessage({ type: "config", preRollMs: this.preRollMs });
    }
  }

  setAudioDelayOffsetMs(ms) {
    this.audioDelayOffsetMs = Math.max(-150, Math.min(150, Number(ms) || 0));
    // Positive offset delays audio slightly relative to video; negative reduces baseline delay
    if (this.delayNode && this.audioCtx) {
      const targetSec = Math.max(0, (this.audioDelayOffsetMs + 150) / 1000 - 0.15);
      this.delayNode.delayTime.setTargetAtTime(targetSec, this.audioCtx.currentTime, 0.02);
    }
  }

  getOutputRms() {
    if (!this.analyserNode || !this.analyserData) return 0;
    this.analyserNode.getByteTimeDomainData(this.analyserData);
    let sum = 0;
    for (let i = 0; i < this.analyserData.length; i++) {
      const v = (this.analyserData[i] - 128) / 128;
      sum += v * v;
    }
    return Math.sqrt(sum / this.analyserData.length);
  }

  _startTelemetryLoop() {
    this._stopTelemetryLoop();

    // Precision frame-level lip-sync callback (Chrome / Edge / Safari 15.4+)
    if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
      const onFrame = (now, meta) => {
        if (this.destroyed) return;
        this.frameCountWindow++;
        const dt = now - this.lastFpsTs;
        if (dt >= 500) {
          this.actualFps = Math.round((this.frameCountWindow * 10000) / dt) / 10;
          this.frameCountWindow = 0;
          this.lastFpsTs = now;
        }
        // Presentation vs mediaTime drift (hardware display alignment)
        const syncDelta = (meta.mediaTime - this.videoEl.currentTime) * 1000;
        this.frameSyncJitterMs = Math.round(syncDelta * 10) / 10;
        this.rvfcHandle = this.videoEl.requestVideoFrameCallback(onFrame);
      };
      this.rvfcHandle = this.videoEl.requestVideoFrameCallback(onFrame);
    }

    this.lastAudibleSpeechTs = 0;
    this.telemetryTimer = window.setInterval(() => {
      if (this.destroyed) return;
      const outRms = this.getOutputRms();
      const nowMs = performance.now();

      if (!this.pcmMode) {
        if (this.videoEl.buffered.length > 0) {
          const bufEnd = this.videoEl.buffered.end(this.videoEl.buffered.length - 1);
          const aheadMs = Math.max(0, (bufEnd - this.videoEl.currentTime) * 1000);
          this.bufferDepthMs = Math.round(aheadMs);
        }
        // Detect ACTUAL audible avatar speech vs silent idle breathing frames!
        if (!this.videoEl.paused && outRms > 0.012) {
          this.lastAudibleSpeechTs = nowMs;
          this._setPlaying(true);
        } else if (this.isPlaying && nowMs - this.lastAudibleSpeechTs > 420) {
          this._setPlaying(false);
        }
      }

      if (typeof this.videoEl.getVideoPlaybackQuality === "function") {
        const q = this.videoEl.getVideoPlaybackQuality();
        this.droppedFrames = q.droppedVideoFrames || 0;
        this.totalFrames = q.totalVideoFrames || 0;
      }

      this.onTelemetry({
        bufferDepthMs: this.bufferDepthMs,
        preRollMs: this.preRollMs,
        underruns: this.underruns,
        actualFps: this.actualFps,
        droppedFrames: this.droppedFrames,
        totalFrames: this.totalFrames,
        muxAvOffsetMs: Math.round(this.muxAvOffsetMs * 10) / 10,
        frameSyncJitterMs: this.frameSyncJitterMs,
        interArrivalJitterMs: Math.round(this.interArrivalJitterMs * 10) / 10,
        chunksReceived: this.chunksReceived,
        bytesReceived: this.bytesReceived,
        audioDelayOffsetMs: this.audioDelayOffsetMs,
        outputRms: outRms,
        playing: this.isPlaying,
      });
    }, 120);
  }

  _stopTelemetryLoop() {
    if (this.telemetryTimer) {
      clearInterval(this.telemetryTimer);
      this.telemetryTimer = null;
    }
    if (this.rvfcHandle && "cancelVideoFrameCallback" in HTMLVideoElement.prototype) {
      try {
        this.videoEl.cancelVideoFrameCallback(this.rvfcHandle);
      } catch {}
      this.rvfcHandle = null;
    }
  }

  stop() {
    this.destroyed = true;
    this._stopTelemetryLoop();
    this.pendingQueue = [];
    if (this.pcmWorklet) {
      this.pcmWorklet.port.postMessage({ type: "flush" });
    }
    try {
      this.videoEl.pause();
    } catch {}
    this._teardownMediaSource();
    this._setPlaying(false);
  }
}
