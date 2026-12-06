"""Optional GPU smoke test with all three VANI services already running."""

import asyncio
import json
import os
import subprocess
import time

import httpx
import websockets


async def main() -> None:
    maya = os.getenv("MAYA_HTTP", "http://127.0.0.1:8080")
    uri = os.getenv("VANI_WS", "ws://127.0.0.1:9000/ws/converse")
    async with httpx.AsyncClient(timeout=60) as client:
        speech = await client.post(f"{maya}/v1/audio/speech", json={
            "input": "नमस्ते, आप कैसे हैं?", "language": "hi",
            "voice": "Ahana", "response_format": "pcm",
        })
        speech.raise_for_status()
    pcm = subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "-",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-",
    ], input=speech.content, capture_output=True, check=True).stdout
    pcm += bytes(32_000 + (-len(pcm) % 640))
    key = os.getenv("AGENT_API_KEY")
    headers = {"x-api-key": key} if key else {}
    async with websockets.connect(uri, additional_headers=headers) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": "hi", "voice": "Ahana",
                                  "agent_task": os.getenv("VANI_AGENT_TASK", "")}))
        event = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if event["type"] != "session.ready":
            raise RuntimeError(event.get("message", event["type"]))

        async def feed() -> None:
            for offset in range(0, len(pcm), 640):
                await ws.send(pcm[offset:offset + 640])
                await asyncio.sleep(0.02)

        producer = asyncio.create_task(feed())
        saw_final = False
        final_revision = None
        reply_id = None
        audio_replies = set()
        asr_revisions = set()
        model_revisions = set()
        live_contexts = set()
        applied = []
        reply_started = first_text = first_audio = None
        show_reply = os.getenv("VANI_SHOW_REPLY") == "1"
        test_follow_up = os.getenv("VANI_TEST_FOLLOW_UP") == "1"
        follow_up_decision = follow_up_audio = False
        playback_done_at = None
        audio_seconds = 0.0
        final_reply = None
        try:
            async with asyncio.timeout(90):
                while not (saw_final and live_contexts and applied
                           and reply_id in audio_replies and (not show_reply or final_reply is not None)
                           and (not test_follow_up or follow_up_decision and follow_up_audio)):
                    event = json.loads(await ws.recv())
                    match event["type"]:
                        case "error":
                            raise RuntimeError(event.get("message", "unexpected server error"))
                        case "asr.final":
                            saw_final |= bool(event.get("text"))
                            if event.get("text"):
                                asr_revisions.add(event["revision"])
                                final_revision = event["revision"]
                        case "asr.partial":
                            asr_revisions.add(event["revision"])
                        case "decision.context":
                            live_contexts.add(event["revision"])
                            assert "current_time_ms" in event["context"]
                            assert "state" in event["context"] and "timeline" in event["context"]
                        case "decision.input":
                            model_revisions.add(event["revision"])
                        case "decision":
                            if event["status"] == "applied":
                                applied.append(event["action"])
                            print(f"Revision {event['revision']}: {event['action']} ({event['status']}), "
                                  f"decision={event.get('latency_ms', '?')} ms", flush=True)
                        case "response.start" if event.get("action") == "REPLY":
                            reply_id = event["reply_id"]
                            reply_started = time.monotonic()
                            first_text = first_audio = None
                            final_reply = None
                            audio_seconds = 0.0
                        case "response.start" if event.get("action") == "FOLLOW_UP":
                            assert follow_up_decision
                            follow_up_id = event["reply_id"]
                        case "tts.end" if test_follow_up and event.get("reply_id") == reply_id:
                            await asyncio.sleep(audio_seconds)
                            playback_done_at = time.monotonic()
                            await ws.send(json.dumps({"type": "playback.done", "reply_id": reply_id}))
                        case "follow_up.decision" if test_follow_up:
                            assert playback_done_at is not None
                            elapsed = time.monotonic() - playback_done_at
                            assert elapsed >= 5.5
                            assert event["action"] == "FOLLOW_UP", event
                            follow_up_decision = True
                            print(f"Gemma selected FOLLOW_UP {elapsed:.2f}s after playback ended", flush=True)
                        case "response.partial" | "response.text" if event.get("reply_id") == reply_id:
                            if reply_started is not None and first_text is None:
                                first_text = time.monotonic() - reply_started
                            if event["type"] == "response.text":
                                final_reply = event["text"]
                        case "tts.audio" if event.get("label") == "final" and event.get("audio"):
                            audio_replies.add(event["reply_id"])
                            if event["reply_id"] == reply_id:
                                audio_seconds += (len(event["audio"].rstrip("=")) * 3 // 4) / (2 * event["sample_rate"])
                            elif follow_up_decision and event["reply_id"] == follow_up_id:
                                follow_up_audio = True
                            if event["reply_id"] == reply_id and reply_started is not None and first_audio is None:
                                first_audio = time.monotonic() - reply_started
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
    print(f"Live Hindi smoke passed: {len(asr_revisions)} ASR revisions, "
          f"{len(model_revisions)} Gemma decisions, {len(live_contexts)} live contexts, "
          f"actions {applied}, Gemma reply, matching Maya audio.")
    if first_audio is not None:
        print(f"From reply start: first audio {first_audio:.2f}s"
              + (f", first visible text {first_text:.2f}s" if first_text is not None else ""))
    if show_reply:
        print(f"Agent reply: {final_reply}")


if __name__ == "__main__":
    asyncio.run(main())
