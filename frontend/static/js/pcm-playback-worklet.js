/**
 * Ring-buffered 24 kHz PCM Jitter Buffer AudioWorkletProcessor for Audio-Only mode.
 * Implements configurable ~200 ms pre-roll jitter buffering (per Google Live API docs)
 * with instant < 5 ms flush on barge-in interruptions and underrun telemetry.
 */
class PcmJitterBufferProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.inputRateHz = opts.sampleRate || 24000;
    this.outputRateHz = sampleRate || 48000;
    this.resampleRatio = this.inputRateHz / this.outputRateHz; // 0.5 when 24k -> 48k
    this.preRollSamples = Math.round((this.inputRateHz * (opts.preRollMs || 200)) / 1000);
    // 12-second circular ring buffer @ 24 kHz
    this.capacity = this.inputRateHz * 12;
    this.ring = new Float32Array(this.capacity);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.buffered = 0;
    this.phase = 0;
    this.prevSample = 0;
    this.currSample = 0;
    this.playing = false;
    this.underruns = 0;
    this.telemetryTick = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "push" && msg.pcm) {
        const int16 = new Int16Array(msg.pcm);
        for (let i = 0; i < int16.length; i++) {
          if (this.buffered >= this.capacity) {
            // Overrun protection: advance read pointer
            this.readIdx = (this.readIdx + 1) % this.capacity;
            this.buffered--;
          }
          this.ring[this.writeIdx] = int16[i] / 32768.0;
          this.writeIdx = (this.writeIdx + 1) % this.capacity;
          this.buffered++;
        }
        if (!this.playing && this.buffered >= this.preRollSamples) {
          this.playing = true;
          this.port.postMessage({ type: "playback_state", playing: true });
        }
      } else if (msg.type === "flush") {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.buffered = 0;
        this.phase = 0;
        this.prevSample = 0;
        this.currSample = 0;
        if (this.playing) {
          this.playing = false;
          this.port.postMessage({ type: "playback_state", playing: false });
        }
      } else if (msg.type === "config" && typeof msg.preRollMs === "number") {
        this.preRollSamples = Math.round((this.inputRateHz * msg.preRollMs) / 1000);
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0] && outputs[0][0];
    if (!out) return true;

    let sumSq = 0;
    if (this.playing) {
      for (let i = 0; i < out.length; i++) {
        this.phase += this.resampleRatio;
        while (this.phase >= 1.0) {
          this.phase -= 1.0;
          this.prevSample = this.currSample;
          if (this.buffered > 0) {
            this.currSample = this.ring[this.readIdx];
            this.readIdx = (this.readIdx + 1) % this.capacity;
            this.buffered--;
          } else {
            this.currSample = 0;
          }
        }
        const sample = this.prevSample + (this.currSample - this.prevSample) * this.phase;
        out[i] = sample;
        sumSq += sample * sample;
      }
      if (this.buffered === 0) {
        this.underruns++;
        this.playing = false;
        this.port.postMessage({ type: "playback_state", playing: false });
      }
    } else {
      out.fill(0);
    }

    this.telemetryTick++;
    if (this.telemetryTick >= 30) {
      this.telemetryTick = 0;
      const rms = Math.sqrt(sumSq / out.length);
      this.port.postMessage({
        type: "stats",
        bufferMs: Math.round((this.buffered / this.inputRateHz) * 1000),
        underruns: this.underruns,
        playing: this.playing,
        rms,
      });
    }
    return true;
  }
}

registerProcessor("pcm-jitter-buffer", PcmJitterBufferProcessor);
