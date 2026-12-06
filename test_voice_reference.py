import base64
import io
import unittest
import wave
from unittest.mock import AsyncMock, patch

import av
import httpx
import numpy as np
from fastapi.testclient import TestClient

import main
from voice_reference import reference_wav


def reference_audio(format_name='mp3', seconds=3):
    buf = io.BytesIO()
    with av.open(buf, 'w', format=format_name) as container:
        codec = {'mp3': 'libmp3lame', 'flac': 'flac', 'wav': 'pcm_s16le'}[format_name]
        stream = container.add_stream(codec, rate=48000)
        stream.layout = 'stereo'
        for _ in range(seconds * 10):
            track = (np.sin(np.arange(4800) * 0.035) * 4000).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(np.tile(track, (2, 1)), format='s16p', layout='stereo')
            frame.sample_rate = 48000
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return base64.b64encode(buf.getvalue()).decode()


class ReferenceTests(unittest.TestCase):
    def test_mp3_wav_flac_normalize_to_maya_pcm(self):
        for fmt in ('mp3', 'wav', 'flac'):
            with self.subTest(format=fmt):
                pcm = base64.b64decode(reference_wav(reference_audio(fmt)))
                with wave.open(io.BytesIO(pcm)) as clip:
                    self.assertEqual((clip.getnchannels(), clip.getframerate(), clip.getsampwidth()), (1, 24000, 2))
                    self.assertAlmostEqual(clip.getnframes() / 24000, 3, places=1)

    def test_full_30_second_upload_is_preserved(self):
        pcm = base64.b64decode(reference_wav(reference_audio(seconds=30)))
        with wave.open(io.BytesIO(pcm)) as clip:
            self.assertEqual(clip.getnframes(), 30 * 24000)

    def test_malformed_and_oversized_duration_fail_before_maya(self):
        for encoded, reason in [('$$', 'Invalid'), (reference_audio(seconds=31), 'longer than 30')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                reference_wav(encoded)

    def test_maya_html_failure_returns_readable_json(self):
        def upstream(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'voices': []})
            return httpx.Response(500, text='<!DOCTYPE html><title>Error</title>')

        async_client = httpx.AsyncClient
        with patch.object(main, 'API_KEY', 'unit-key'), patch.object(
            main.httpx, 'AsyncClient', lambda **kwargs: async_client(transport=httpx.MockTransport(upstream), **kwargs),
        ), patch.object(main.gemma, 'start', AsyncMock()), TestClient(main.app) as client:
            result = client.post('/api/voice-clones', headers={'X-API-Key': 'unit-key'}, json={
                'voice_id': 'test-voice', 'lang': 'hi', 'ref_text': 'नमस्ते', 'consent': True,
                'ref_audio_b64': reference_audio(),
            })
        self.assertEqual(result.status_code, 503)
        self.assertIn('Try again', result.json()['detail'])
