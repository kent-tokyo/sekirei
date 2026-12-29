let context: AudioContext | undefined;

/** A short synthesized "koma" click; no audio files needed. */
export function playPieceSound() {
  try {
    context ??= new AudioContext();
    void context.resume();
    const length = Math.floor(context.sampleRate * 0.06);
    const buffer = context.createBuffer(1, length, context.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (length / 8));
    const source = context.createBufferSource();
    const filter = context.createBiquadFilter();
    const gain = context.createGain();
    source.buffer = buffer;
    filter.type = "bandpass";
    filter.frequency.value = 1800;
    filter.Q.value = 1.2;
    gain.gain.value = 0.8;
    source.connect(filter).connect(gain).connect(context.destination);
    source.start();
  } catch {
    // No audio device: stay silent.
  }
}
