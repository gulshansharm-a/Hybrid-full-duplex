"""Opt-in AEC3/RNNoise/Silero smoke with a simulated speaker-to-mic loop."""

import asyncio
import json
import os
import struct

import httpx
import numpy as np
import websockets


async def main():
    maya = os.getenv('MAYA_HTTP', 'http://127.0.0.1:8080')
    uri = os.getenv('VANI_WS', 'ws://127.0.0.1:9000/ws/converse')
    async with httpx.AsyncClient(timeout=45) as client:
        async def sample(text):
            response = await client.post(f'{maya}/v1/audio/speech', json={
                'input': text, 'language': 'hi', 'voice': 'Ahana', 'response_format': 'pcm',
            })
            response.raise_for_status()
            pcm = np.frombuffer(response.content, dtype='<i2')
            return np.interp(np.arange(len(pcm) * 2) / 2, np.arange(len(pcm)), pcm)

        far = await sample('आपकी मदद करके मुझे खुशी होगी। आज आप क्या जानना चाहते हैं?')
        near = await sample('मुझे एक कहानी सुनाओ।')

    key = os.getenv('AGENT_API_KEY')
    headers = {'x-api-key': key} if key else {}
    async with websockets.connect(uri, additional_headers=headers) as ws:
        await ws.send(json.dumps(dict(type='session.start', language='hi', voice='Ahana', audio_mode='aec3')))
        assert json.loads(await asyncio.wait_for(ws.recv(), 10))['type'] == 'session.ready'
        events = []
        got_audio = asyncio.Event()
        rng = np.random.default_rng(42)
        tick = 0

        async def collect():
            async for row in ws:
                event = json.loads(row)
                events.append(event)
                if event['type'] == 'tts.audio':
                    got_audio.set()

        async def feed(count, user=False):
            nonlocal tick
            for i in range(count):
                frame = np.arange(tick, tick + 960)
                render = far[frame % len(far)]
                echo = np.where(frame >= 2064, far[(frame - 2064) % len(far)] * .35, 0.)
                index = np.arange(i * 960, (i + 1) * 960)
                utterance = np.where(index < len(near), near[np.minimum(index, len(near) - 1)] * .85, 0.) if user else 0.
                capture = echo + utterance + rng.normal(0, 100, 960)
                pcm = np.clip([capture, render], -32768, 32767).astype('<i2').tobytes()
                await ws.send(struct.pack('<IHH', tick, 43, 0) + pcm)
                tick += 960
                await asyncio.sleep(.02)

        reader = asyncio.create_task(collect())
        try:
            await feed(140)
            forbidden = {'speech.started', 'asr.partial', 'asr.final', 'decision', 'response.start', 'error'}
            assert not (forbidden & {e['type'] for e in events}), 'echo plus noise started a turn'
            await feed((len(near) + 959) // 960 + 80, user=True)
            await asyncio.wait_for(got_audio.wait(), 20)
            assert any(e['type'] == 'asr.final' and 'कहानी' in e['text'] for e in events)
            diagnostics = [e for e in events if e['type'] == 'audio.diagnostics']
            assert diagnostics[-1]['double_talk_frames'] > 0
            print('Echo + noise: no turn. Double-talk: Hindi ASR final and Maya reply received.')
            print(f"Peak sampled frame DSP: {max(e['peak_ms'] for e in diagnostics):.2f} ms")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


if __name__ == '__main__':
    asyncio.run(main())
