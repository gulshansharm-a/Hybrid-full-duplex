// A single AudioContext clocks capture and the actual post-gain speaker mix.
// Every 20 ms packet preserves BOTH channels, even during overlap or silence.
class VaniDuplex extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.delay = options.processorOptions.delay;
    this.offset = 0;
    this.packet = new ArrayBuffer(8 + 4 * 960);
  }
  process(inputs) {
    const mic = inputs[0][0];
    const render = inputs[1][0];
    const count = mic?.length ?? render?.length ?? 128;
    const pcm = x => Math.max(-32768, Math.min(32767, Math.round(x * 32768)));
    let view = new DataView(this.packet);
    for (let i = 0; i < count; i++) {
      if (!this.offset) {
        view.setUint32(0, currentFrame + i, true);
        view.setUint16(4, this.delay, true);
        view.setUint16(6, 0, true);
      }
      view.setInt16(8 + 2 * this.offset, pcm(mic?.[i] ?? 0), true);
      view.setInt16(8 + 2 * (960 + this.offset), pcm(render?.[i] ?? 0), true);
      if (++this.offset === 960) {
        this.port.postMessage(this.packet, [this.packet]);
        this.packet = new ArrayBuffer(8 + 4 * 960);
        view = new DataView(this.packet);
        this.offset = 0;
      }
    }
    return true; // Output intentionally remains silent; never monitor the mic.
  }
}
registerProcessor('vani-duplex', VaniDuplex);
