import httpx

body = {
    "input": "मौसम के बारे में बताइए।",
    "language": "hi",
    "voice": "plain",
    "response_format": "pcm",
    "normalize": True,
}
r = httpx.post("http://127.0.0.1:8080/v1/audio/speech", json=body, timeout=60)
print(r.status_code)
print(r.text[:2000] if r.status_code != 200 else f"ok bytes={len(r.content)}")
