"""Per-connection duplex audio processing; no network lookahead or mic gate."""

import ctypes as C
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLES = 960  # Paired 20 ms audio at 48 kHz.
PACKET_BYTES = 8 + 4 * SAMPLES
APM_PATH = Path(os.getenv("VANI_APM_LIB", Path(__file__).with_name("models") / "audio-dsp/libvani_apm.so"))
DEFAULT_RNNOISE = APM_PATH.parent / "lib/librnnoise.so.0"
RNNOISE_PATH = os.getenv("VANI_RNNOISE_LIB", str(DEFAULT_RNNOISE) if DEFAULT_RNNOISE.is_file() else "")
P = C.c_void_p
TAPS = np.sinc(0.30 * np.arange(-12, 13)) * np.hamming(25)
TAPS = (TAPS / TAPS.sum()).astype(np.float32)


class Aec3:
    def __init__(self):
        self.lib = C.CDLL(str(APM_PATH))
        self.lib.vani_apm_create.argtypes = [C.c_int]
        self.lib.vani_apm_create.restype = P
        self.lib.vani_apm_destroy.argtypes = [P]
        self.lib.vani_apm_destroy.restype = None
        self.lib.vani_apm_process.argtypes = [P, P, P, C.c_int, P]
        self.lib.vani_apm_process.restype = C.c_int
        self.rn = None
        self.denoiser = None
        if RNNOISE_PATH:
            self.rn = C.CDLL(RNNOISE_PATH)
            self.rn.rnnoise_create.argtypes = [P]
            self.rn.rnnoise_create.restype = P
            self.rn.rnnoise_get_frame_size.argtypes = []
            self.rn.rnnoise_get_frame_size.restype = C.c_int
            if self.rn.rnnoise_get_frame_size() != 480:
                raise RuntimeError("RNNoise must support 480-sample frames")
            self.rn.rnnoise_destroy.argtypes = [P]
            self.rn.rnnoise_destroy.restype = None
            self.rn.rnnoise_process_frame.argtypes = [P, P, P]
            self.rn.rnnoise_process_frame.restype = C.c_float
            self.denoiser = self.rn.rnnoise_create(None)
            if not self.denoiser:
                raise RuntimeError("RNNoise initialization failed")
        self.state = self.lib.vani_apm_create(int(self.rn is None))
        if not self.state:
            self.close()
            raise RuntimeError("AEC3 initialization failed")

    def close(self):
        if self.state:
            self.lib.vani_apm_destroy(self.state)
            self.state = None
        if self.denoiser:
            self.rn.rnnoise_destroy(self.denoiser)
            self.denoiser = None

    def process(self, mic, render, delay_ms):
        clean = np.empty(SAMPLES, dtype=np.int16)
        for offset in (0, 480):
            rc = self.lib.vani_apm_process(self.state, mic[offset:].ctypes.data,
                                           render[offset:].ctypes.data, delay_ms,
                                           clean[offset:].ctypes.data)
            if rc:
                raise RuntimeError(f"AEC3 processing failed ({rc})")
            if self.denoiser:
                audio = clean[offset:offset + 480].astype(np.float32)
                out = np.empty_like(audio)
                self.rn.rnnoise_process_frame(self.denoiser, out.ctypes.data, audio.ctypes.data)
                clean[offset:offset + 480] = np.clip(out, -32768, 32767)
        return clean


@dataclass(frozen=True)
class CleanFrame:
    pcm: bytes
    playback: bool
    echo_only: bool
    double_talk: bool
    delay_ms: float
    correlation: float
    rms: float
    processing_ms: float


class DuplexAudio:
    # 300 ms of past render, searched at 4 kHz. AEC3 maintains its own finer
    # adaptive filter and delay tracker; this second tracker classifies only.
    def __init__(self, mode):
        self.mode = mode
        self.apm = Aec3() if mode == "aec3" else None
        self.reset_buffers()
        self.next_tick = None

    def reset_buffers(self):
        self.render_history = np.zeros(1280, dtype=np.float32)
        self.fir_history = np.zeros(24, dtype=np.float32)
        self.delay_ms = None

    def close(self):
        if self.apm:
            self.apm.close()

    @staticmethod
    def narrow(samples):
        return samples.astype(np.float32).reshape(-1, 12).mean(axis=1) / 32768

    def match(self, audio):
        signal = self.narrow(audio)
        signal -= signal.mean()
        render = self.render_history
        energy = np.cumsum(np.r_[0., render * render])
        sums = np.cumsum(np.r_[0., render])
        length = len(signal)
        variance = energy[length:] - energy[:-length] - (sums[length:] - sums[:-length]) ** 2 / length
        dot = np.correlate(render, signal, mode="valid")
        norm = float(signal @ signal)
        scores = np.where(variance >= length * 0.0015 ** 2,
                          dot ** 2 / np.maximum(variance * norm, 1e-12), 0.)
        idx = int(scores.argmax())
        coherence = min(1., float(scores[idx]))
        return coherence, (len(scores) - 1 - idx) / 4, (norm * (1 - coherence) / length) ** 0.5

    def process(self, packet):
        started = time.perf_counter()
        if len(packet) != PACKET_BYTES:
            raise ValueError("unexpected duplex frame size")
        tick, delay, reserved = struct.unpack_from("<IHH", packet)
        if reserved or delay > 300:
            raise ValueError("invalid duplex header")
        if self.next_tick is not None and tick != self.next_tick:
            # Never reuse stale reference following a suspended audio device or frame gap.
            self.reset_buffers()
            if self.apm:
                self.apm.close()
                self.apm = Aec3()
        self.next_tick = (tick + SAMPLES) & 0xFFFFFFFF
        mic, render = np.frombuffer(packet, dtype="<i2", offset=8).reshape(2, SAMPLES)
        self.render_history[:-80] = self.render_history[80:]
        self.render_history[-80:] = self.narrow(render)
        playback = np.max(np.abs(self.render_history)) >= 0.003
        if playback:
            raw_coherence, lag, _ = self.match(mic)
            if raw_coherence > 0.70:
                self.delay_ms = lag if self.delay_ms is None else 0.85 * self.delay_ms + 0.15 * lag
        estimate = self.delay_ms if self.delay_ms is not None else delay
        cleaned = self.apm.process(mic, render, round(estimate)) if self.apm else mic
        signal = cleaned.astype(np.float32)
        filtered = np.convolve(np.r_[self.fir_history, signal], TAPS, mode="valid")[::3]
        self.fir_history = signal[-24:]
        rms = float(np.sqrt(np.mean(filtered ** 2))) / 32768
        coherence, _, independent = self.match(cleaned) if playback else (0., 0., 0.)
        # A strong independent component protects double-talk even with loud playback.
        double_talk = bool(playback and independent >= 0.009 and (coherence < 0.65 or independent >= 0.022))
        echo_only = bool(playback and coherence >= 0.72 and not double_talk)
        pcm = np.rint(filtered).clip(-32768, 32767).astype("<i2").tobytes()
        return CleanFrame(pcm, bool(playback), echo_only, double_talk, estimate, coherence ** 0.5,
                          rms, (time.perf_counter() - started) * 1000)
