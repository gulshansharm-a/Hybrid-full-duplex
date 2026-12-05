import json
import struct
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

import main
from audio_frontend import APM_PATH, RNNOISE_PATH, SAMPLES, DuplexAudio


def packet(index, mic, render, delay=43):
    return struct.pack('<IHH', (index * SAMPLES) & 0xFFFFFFFF, delay, 0) + np.asarray(
        [mic, render], dtype='<i2').tobytes()


def signals(frames=180):
    rng = np.random.default_rng(42)
    size = frames * SAMPLES
    far = np.convolve(rng.normal(0, 13000, size), np.ones(10) / 10, 'same')
    lag = 48 * 43
    echo = np.r_[np.zeros(lag), 0.65 * far[:-lag]]
    near = np.convolve(rng.normal(0, 18000, size), np.ones(5) / 5, 'same')
    return far.reshape(-1, SAMPLES), echo.reshape(-1, SAMPLES), near.reshape(-1, SAMPLES)


class AudioFrontendTests(unittest.TestCase):
    def test_reference_tracks_delay_and_preserves_simultaneous_input(self):
        far, echo, near = signals(12)
        dsp = DuplexAudio('native')
        frames = [dsp.process(packet(i, echo[i], far[i])) for i in range(8)]
        self.assertTrue(all(f.echo_only for f in frames[3:]))
        self.assertAlmostEqual(frames[-1].delay_ms, 43, delta=0.5)
        mixed = dsp.process(packet(8, echo[8] + near[8], far[8]))
        self.assertTrue(mixed.double_talk)
        self.assertFalse(mixed.echo_only)
        self.assertEqual(len(mixed.pcm), 640)
        self.assertGreater(mixed.rms, 0.04)

    def test_silence_after_discontinuity_clears_old_playback_reference(self):
        far, echo, _ = signals(6)
        dsp = DuplexAudio('native')
        for i in range(5):
            dsp.process(packet(i, echo[i], far[i]))
        frame = dsp.process(packet(17, np.zeros(SAMPLES), np.zeros(SAMPLES)))
        self.assertFalse(frame.playback)
        self.assertEqual(frame.pcm, bytes(640))
        with self.assertRaises(ValueError):
            dsp.process(b'invalid')

    @unittest.skipUnless(APM_PATH.is_file(), 'build_audio_apm.sh required for native DSP test')
    def test_aec3_attenuates_delayed_echo_with_low_cpu_time(self):
        far, echo, _ = signals()
        dsp = DuplexAudio('aec3')
        self.addCleanup(dsp.close)
        frames = [dsp.process(packet(i, echo[i], far[i])) for i in range(len(far))]
        output = np.mean([f.rms ** 2 for f in frames[-50:]])
        input_power = np.mean((echo[-50:] / 32768) ** 2)
        reduction = 10 * np.log10(input_power / max(output, 1e-12))
        p95 = np.percentile([f.processing_ms for f in frames], 95)
        print(f'AEC3 synthetic delay: attenuation={reduction:.1f} dB, DSP p95={p95:.2f} ms')
        self.assertGreater(reduction, 15)
        self.assertLess(p95, 10)

    @unittest.skipUnless(APM_PATH.is_file() and RNNOISE_PATH, 'RNNoise build required')
    def test_rnnoise_attenuates_stationary_room_noise_without_render(self):
        rng = np.random.default_rng(59)
        noise = rng.normal(0, 900, (120, SAMPLES))
        dsp = DuplexAudio('aec3')
        self.addCleanup(dsp.close)
        frames = [dsp.process(packet(i, mic, np.zeros(SAMPLES))) for i, mic in enumerate(noise)]
        self.assertTrue(all(not f.playback and not f.echo_only for f in frames))
        self.assertLess(np.median([f.rms for f in frames[-50:]]), np.std(noise) / 32768 / 3)


class AudioOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_echo_does_not_schedule_decisions_and_double_talk_reaches_asr(self):
        session = main.Converse(AsyncMock())
        session.asr_ws = AsyncMock()
        session.duplex_audio = DuplexAudio('native')
        session.reply_id = 'playing-reply'
        session.reply_audio_until = time.monotonic() + 30
        self.addAsyncCleanup(session.cleanup)
        far, echo, near = signals(20)
        with patch.object(session, 'schedule_decision') as decide:
            for i in range(12):
                await session.handle_audio(packet(i, echo[i], far[i]))
            self.assertFalse(session.mic_active)
            echo_context = [json.loads(c.args[0]) for c in session.asr_ws.send.await_args_list
                            if isinstance(c.args[0], str)]
            self.assertTrue(echo_context[-1]['echo_only'])
            self.assertEqual(session.reply_id, 'playing-reply')
            for i in range(12, 16):
                await session.handle_audio(packet(i, echo[i] + near[i], far[i]))
            self.assertTrue(session.mic_active)
            double_context = [json.loads(c.args[0]) for c in session.asr_ws.send.await_args_list
                              if isinstance(c.args[0], str)][-1]
            self.assertFalse(double_context['echo_only'])
            self.assertIsNone(double_context['vad_threshold'])
            decide.assert_not_called()  # The controller waits for ASR evidence, not RMS edges.
        pcm = [c.args[0] for c in session.asr_ws.send.await_args_list if isinstance(c.args[0], bytes)]
        self.assertEqual(len(pcm), 16)
        self.assertTrue(all(len(frame) == 640 for frame in pcm))
        self.assertNotEqual(pcm[-1], bytes(640))
