"""Bound reference audio decoding before forwarding it to the Maya GPU."""

import base64
import binascii
import io
import wave

import av

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
RATE = 24_000
MAX_SECONDS = 30


def reference_wav(encoded: str) -> str:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid reference audio upload. Select the file again.") from exc
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Reference audio exceeds 12 MB.")
    if raw.startswith((b"RIFF", b"RF64")) and raw[8:12] == b"WAVE":
        fmt = "wav"
    elif raw.startswith(b"fLaC"):
        fmt = "flac"
    elif raw.startswith(b"ID3") or (len(raw) >= 2 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        fmt = "mp3"
    else:
        raise ValueError("Choose a valid MP3, WAV, or FLAC recording.")

    pcm = bytearray()

    def append(frames):
        for frame in frames:
            if len(pcm) + frame.samples * 2 > RATE * MAX_SECONDS * 2:
                raise ValueError(f"Recording is longer than {MAX_SECONDS} seconds. Trim it and enter only the words in that clip.")
            pcm.extend(bytes(frame.planes[0])[:frame.samples * 2])

    try:
        with av.open(io.BytesIO(raw), format=fmt) as container:
            if not container.streams.audio:
                raise ValueError("The reference file has no audio track.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            for frame in container.decode(audio=0):
                append(resampler.resample(frame))
            if pcm:
                append(resampler.resample(None))
    except av.FFmpegError as exc:
        raise ValueError("The reference recording could not be decoded. Try exporting it again.") from exc
    if len(pcm) < RATE:  # 0.5 seconds of PCM16.
        raise ValueError("Recording is too short. Use at least 0.5 seconds of audio; 3–10 seconds works best.")

    wav = io.BytesIO()
    with wave.open(wav, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    return base64.b64encode(wav.getvalue()).decode("ascii")
