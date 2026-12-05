# VANI-FD

For browser echo cancellation, noisy-room setup, Silero thresholds, and acoustic testing, see [Duplex audio frontend](AUDIO_FRONTEND.md).

For the current six-action runtime behavior, see [the conversation controller](FULL_DUPLEX.md#current-controller). The earlier early-draft and WAIT/SPEAK descriptions below are historical.

### Run a fresh checkout locally

Install `uv`, Git, FFmpeg and a compatible NVIDIA driver. Put an approved Hugging Face read token for `ai4bharat/indic-conformer-600m-multilingual` in a private file and set `HF_TOKEN_FILE` to its path (or use `.secrets/hf_token` with mode `600`). From the checkout:

```bash
bash bootstrap.sh
```

The bootstrap installs separate environments for vLLM, Maya and ASR. It downloads Gemma, Maya, the Mimi audio codec, the ECAPA speaker encoder and the pinned IndicConformer snapshot. For a CUDA 12 host that needs the NVIDIA CUDA 12.9 build of vLLM on Linux x86-64, run bootstrap with `UV_TORCH_BACKEND=cu129` and `VLLM_PACKAGE='vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl'`.

Start `bash start_asr.sh` and `bash start_maya.sh` in separate terminals. Set `AGENT_API_KEY` to your local agent password (distinct from your Hugging Face token), then run `bash start_orchestrator.sh` and open <http://127.0.0.1:9000/>. Headphones help distinguish real overlapping speech from speaker echo.

With the three services running and `AGENT_API_KEY` set, run `venvs/orchestrator/bin/python test_live_hindi.py` to check the complete Hindi audio → ASR → Gemma → Maya path.

**Full-duplex Hindi/Hinglish voice agent — bote hi early LLM draft, naye words par extension, aur Maya voice mein jawab.**

`Mic PCM16 → WebSocket/Cloudflare → FastAPI orchestrator → IndicConformer ASR → stable partial → Gemma/vLLM draft + USER_ADDITION → final answer → Maya2 PCM TTS → browser audio with echo-gate/barge-in`

---

## 1. What this project does

VANI-FD is a real-time voice conversation system for Hindi/Hinglish. It is **not** a simple record → transcribe → reply pipeline. It behaves like a full-duplex assistant:

- It listens continuously while the user speaks.
- It starts a **draft answer from stable partial ASR text**, before the user finishes the turn.
- If the user adds more words, the draft is extended with `USER_ADDITION` context instead of being thrown away.
- A tiny controller model emits action tokens (`A/L/F/W`) for backchannels, listening, finalizing, or waiting.
- Final speech is produced by Maya2 TTS and streamed back to the browser as PCM audio.
- The duplex audio frontend uses the speaker reference and cleaned capture to prevent the agent from reacting to playback.

The project currently runs on an RTX 3090 VPS with three local services and one public tunnel.

---

## 2. High-level architecture

```text
                         ┌──────────────────────────────┐
                         │ Browser UI (single HTML/JS)  │
                         │ - mic capture                │
                         │ - echo gate / barge-in       │
                         │ - live transcript + logs     │
                         │ - PCM playback               │
                         └───────────────┬──────────────┘
                                         │ WebSocket
                                         │ 16 kHz PCM16, 640-byte frames
                                         ▼
                         ┌──────────────────────────────┐
     Cloudflare tunnel   │ FastAPI orchestrator :9000   │
     wss://<tunnel>  ───► │ /ws/converse                 │
                         │ /, /app, /health              │
                         └───────┬───────────────┬──────┘
                                 │               │
                 ASR WS          │               │  HTTP PCM
                                 ▼               ▼
        ┌────────────────────────────┐   ┌────────────────────────┐
        │ IndicConformer ASR :8000   │   │ Maya2 TTS server :8080 │
        │ ShivamB25 realtime service │   │ /v1/audio/speech       │
        │ Hindi/Indic streaming ASR  │   │ pcm_s16le, 24 kHz      │
        └────────────┬───────────────┘   └────────────────────────┘
                     │ transcript.partial / final
                     ▼
        ┌──────────────────────────────────────────────────────┐
        │ Gemma 4 12B QAT via vLLM AsyncLLM (same process)      │
        │ - controller: one-token A/L/F/W decisions             │
        │ - early draft generation from stable ASR prefix       │
        │ - final answer seeded from incomplete draft            │
        └──────────────────────────────────────────────────────┘
```

---

## 3. Component stack

| Layer | Technology | Purpose |
|---|---|---|
| Browser UI | Plain HTML + CSS + JavaScript, embedded as `WEB_UI` in `main.py` | Mic capture, live transcript, event stream, latency cards, audio playback |
| Audio input | Shared 48 kHz AudioWorklet, browser AEC/NS or reference AEC3, Silero VAD | Continuously pairs capture with speaker PCM; sends cleaned 16 kHz PCM to ASR |
| Public access | Cloudflare quick tunnel | Exposes local `:9000` as `wss://<tunnel>.trycloudflare.com` |
| Orchestrator | FastAPI + uvicorn + asyncio, port `9000` | WebSocket session, auth, state machine, event routing |
| ASR | `ShivamB25/indicconformer-realtime-asr` + `ai4bharat/indic-conformer-600m-multilingual`, port `8000` | Streaming Hindi/Indic speech-to-text |
| LLM | `google/gemma-4-12B-it-qat-w4a16-ct`, vLLM `0.31.0`, direct `AsyncLLM` | Controller + draft + final answer generation |
| TTS | Maya2-native, port `8080`, HTTP PCM stream | Natural Hindi speech synthesis |
| Transport | WebSocket for mic/events, HTTP streaming for TTS | Low-latency bidirectional control + audio |
| GPU | RTX 3090 24 GB | Runs vLLM, Maya, and ASR locally |

Important: the project deliberately does **not** use vLLM `/v1/realtime`. It calls `AsyncLLM.generate()` directly with `StreamingInput`.

---

## 4. Runtime flow

### 4.1 Session start

1. Browser opens `wss://<host>/ws/converse?key=<agent-key>`.
2. Server accepts the WebSocket first, then validates the key.
3. Invalid key closes with `1008 invalid api key`; browser shows a clear reset-key hint.
4. Browser sends:

```json
{"type":"session.start","language":"hi","mode":"latency","voice":"plain"}
```

5. Orchestrator opens ASR WebSocket and sends `session.ready`.

### 4.2 Audio input

1. Browser captures mic at 16 kHz mono.
2. Every audio block is split into 640-byte PCM16 frames.
3. Each frame is sent as a binary WebSocket message.
4. Orchestrator validates size and forwards the frame to the ASR service.
5. While the agent is speaking, browser echo gate pauses ASR-bound frames and only allows a sustained loud voice to trigger barge-in.

### 4.3 ASR and stable prefix

The ASR emits `transcript.partial` and `transcript.final`.

A stable prefix is computed by comparing the current partial with the previous partial:

```text
previous = "नमस्"
current  = "नमस्ते"
stable   = common_prefix(previous, current) = "नमस्"
```

The first partial seeds the stable prefix. This matters because early generation needs a trustworthy prefix before the final transcript arrives.

### 4.4 Controller

On each stable-prefix growth, orchestrator feeds a short state string into a persistent vLLM streaming request:

```text
STATE language=hi ack_sent=false last_action=L phase=partial
NEW_ASR: नमस्ते आज मौसम
```

Sampling is constrained to the single-token action vocabulary:

| Token | Meaning |
|---|---|
| `A` | Send short backchannel: “हाँ, अच्छा।” |
| `L` | Keep listening, say nothing |
| `F` | User turn is complete, generate final answer |
| `W` | Wait, utterance looks incomplete |

Action token IDs are discovered at startup from the Gemma tokenizer and must each encode to exactly one token.

### 4.5 Early draft generation

This is the main full-duplex behavior.

```text
stable partial ≥ 10 chars + contains space
        │
        ▼
draft.start + response.draft stream
        │
        ├── new ASR words arrive → USER_ADDITION: <delta>
        │
        ▼
ASR final → cancel unfinished draft → final respond() seeded with draft text
```

Details:

- `DRAFT_MIN_CHARS` defaults to `10`; set via environment variable.
- Draft uses `DRAFT_SYSTEM`, which extends `FINAL_SYSTEM` with: include later user words, build on previous draft, do not restart.
- New stable words are injected into the same vLLM streaming request as `USER_ADDITION: ...`.
- If the draft is still incomplete at ASR final, it is cancelled and used as an **assistant seed** for a fresh final generation. This prevents truncated answers like “नमस्ते! आज का” while preserving earlier reasoning.
- Final answer is sent as `response.text` and then spoken.

### 4.6 Final answer and TTS

1. Orchestrator sends `response.start`.
2. Final answer text is generated and sent as `response.text`.
3. `state.speaking = True`.
4. Maya is called through HTTP:

```text
POST http://127.0.0.1:8080/v1/audio/speech
{
  "input": "<final answer>",
  "language": "hi",
  "voice": "plain",
  "response_format": "pcm",
  "normalize": true
}
```

5. PCM chunks are base64-encoded and sent as `tts.audio` events.
6. Browser decodes 24 kHz mono `pcm_s16le`, queues buffers, and plays them through Web Audio.
7. `tts.end` marks completion; `response.done` returns UI to ready.

HTTP streaming is used for TTS instead of Maya WebSocket because the WS path had a 64 KiB message limit.

### 4.7 ACK path

Short backchannel text is cached per language in `ack_cache`. It is fetched once from Maya and sent with label `ack`. ACK audio does not kill the final answer anymore; final `tts.start` clears the queue cleanly.

### 4.8 Barge-in and echo control (historical)

The current path is described in [Duplex audio frontend](AUDIO_FRONTEND.md). It does not pause mic frames during playback. The original echo-gate behavior below is retained for historical context.

There are two cancellation paths:

| Path | Trigger | Result |
|---|---|---|
| Voice barge-in | Sustained high RMS while agent audio is active | `barge_in` event, playback stopped, mic resumes |
| Manual cancel | User clicks **Cancel speech** | `barge_in` event, playback stopped |

Echo gate behavior:

- Active while `playing === true` or state is `speaking`.
- Logs `echo.gate · mic paused while agent speaks`.
- Tracks an adaptive `echoFloor`.
- Requires two consecutive frames above `max(0.09, min(0.22, echoFloor * 1.8))` to accept a voice barge-in.
- Silence/echo frames no longer cancel TTS and no longer feed ASR.

---

## 5. WebSocket protocol

### Client → server

| Message | Payload | Purpose |
|---|---|---|
| `session.start` | `language`, `mode`, `voice` | Start ASR + controller |
| binary frame | 640-byte PCM16 @ 16 kHz | Mic audio |
| `input.commit` | — | Force ASR final |
| `barge_in` | — | Cancel current TTS |
| `tts.cancel` | — | Cancel current TTS |
| `session.stop` | — | Stop session |

Auth is via `?key=` query parameter or `x-api-key` header.

### Server → client

| Event | Payload | Meaning |
|---|---|---|
| `session.ready` | `session_id`, `sample_rate` | Session initialized |
| `asr.partial` | `text`, `stable` | Live transcript |
| `asr.final` | `text` | Final user utterance |
| `draft.start` | `text` | Early generation started |
| `response.draft` | `text` | Streaming draft answer |
| `decision` | `action` | Controller chose A/L/F/W |
| `ack` | `text` | Backchannel |
| `response.start` | — | Final response phase |
| `response.text` | `text` | Final answer |
| `tts.start` | `sample_rate` | TTS stream begins |
| `tts.audio` | `label`, `encoding`, `audio` | Base64 PCM chunk |
| `tts.end` | `reason` | TTS stream ended |
| `tts.cancelled` | — | Playback cancelled |
| `response.done` | — | Turn complete |
| `error` | `message` | Error detail |

---

## 6. Repository layout (local working copy)

```text
main.py                  Orchestrator + embedded browser UI
remote_helper.py         SSH/SFTP helper for VPS deployment
bootstrap.sh             Install deps, download models, set up venvs
start_orchestrator.sh    vLLM/FastAPI environment and launch
start_asr.sh             IndicConformer ASR launch with CUDA libs
start_maya.sh            Maya2 TTS launch
start_cloudflare.sh      Quick tunnel install/start
restart_orchestrator.sh  Safe orchestrator restart with health wait
status.sh                PIDs, processes, logs, GPU, health
verify_ui.sh             Compile, restart, UI/health verification
verify_cloudflare.sh     Public WebSocket smoke test
test_client.py           Generic WS smoke client
test_early_draft.py      Verifies draft starts before ASR final
test_no_auto_cancel.py   Verifies silence does not cancel TTS
test_wrong_key.py        Verifies 1008 invalid api key behavior
extract_js.py            Extract embedded JS for node --check
ui_check.js              Generated JS syntax check artifact
diag_ws.sh               WS/auth/service diagnostic
```

Remote deployment root is `/root/voice-agent`:

```text
/root/voice-agent/app/main.py
/root/voice-agent/models/gemma-4-12b-qat-w4a16-ct
/root/voice-agent/models/maya2-native
/root/voice-agent/models/indicconformer
/root/voice-agent/indicconformer-realtime-asr
/root/voice-agent/.secrets/agent_api_key
/root/voice-agent/.secrets/hf_token
/root/voice-agent/logs/*.pid
/root/voice-agent/logs/*.log
```

Secrets are read from files at runtime and must never be printed, committed, or pasted into UI logs.

---

## 7. Deployment notes

### Bootstrap

```bash
bash /root/voice-agent/bootstrap.sh
```

It installs:

- `vllm==0.31.0`
- `fastapi`, `uvicorn[standard]`, `websockets`
- `scipy`, `numpy`, `soundfile`, `librosa`
- Maya server in `/root/voice-agent/venvs/maya`
- Official ASR service via `uv sync --frozen --extra official-gpu --no-group dev`

Models:

- Gemma: `google/gemma-4-12B-it-qat-w4a16-ct`
- Maya: `maya-research/maya2-native`
- ASR: `ai4bharat/indic-conformer-600m-multilingual`, revision pinned in `start_asr.sh`

### vLLM settings

From `start_orchestrator.sh`:

```bash
GEMMA_MODEL=/root/voice-agent/models/gemma-4-12b-qat-w4a16-ct
VLLM_GPU_UTIL=0.48
VLLM_MAX_LEN=2048
VLLM_MAX_SEQS=2
VLLM_USE_FLASHINFER_SAMPLER=0
PORT=9000
```

`VLLM_USE_FLASHINFER_SAMPLER=0` is required because FlashInfer JIT needs `nvcc`, which is not available on this box. `enforce_eager=True` is set in `Gemma.start()`.

### Starting services

```bash
bash /root/voice-agent/start_asr.sh
bash /root/voice-agent/start_maya.sh
bash /root/voice-agent/start_orchestrator.sh
bash /root/voice-agent/start_cloudflare.sh
```

Cloudflare quick tunnel URL is written to `/root/voice-agent/logs/cloudflared.log`. Quick tunnel URLs change if the tunnel is restarted.

### Updating code

From the local helper environment:

```powershell
$env:REMOTE_PASS='<password>'
$h="C:\Users\NRIINF~1\AppData\Local\Temp\opencode\remote_helper.py"
python $h put "C:\Users\NRIINF~1\AppData\Local\Temp\opencode\main.py" "/root/voice-agent/app/main.py"
python $h exec 'bash /root/voice-agent/verify_ui.sh'
```

---

## 8. Verification

### UI + local health

```bash
bash /root/voice-agent/verify_ui.sh
```

Checks:

- Python compile
- Safe orchestrator restart
- `http://127.0.0.1:9000/` returns 200
- Public `/` returns 200
- `/health` reports `gemma` and `maya`

### Public WebSocket smoke

```bash
bash /root/voice-agent/verify_cloudflare.sh
```

Expected event sequence:

```text
session.ready
asr.partial
draft.start
response.draft
asr.final
response.start
decision
response.text
tts.start
tts.end
response.done
```

### Early-draft test

```bash
python3 /root/voice-agent/test_early_draft.py
```

Expected assertions:

```text
DRAFT_STARTED True
DRAFT_BEFORE_FINAL True
CANCELS 0
```

### No-auto-cancel test

```bash
python3 /root/voice-agent/test_no_auto_cancel.py
```

Expected:

```text
TTS_CANCELLED 0
TTS_END 1
```

### Wrong-key test

```bash
python3 /root/voice-agent/test_wrong_key.py
```

Expected:

```text
close 1008 invalid api key
```

---

## 9. Browser usage

1. Open the tunnel URL or `http://<vps>:9000/`.
2. Paste the **agent API key** from `/root/voice-agent/.secrets/agent_api_key`. Do **not** paste the Hugging Face token.
3. Select language, usually `Hindi`.
4. Click **Start mic**.
5. Speak naturally. Watch:
   - `first draft` metric — early LLM start
   - `response.draft` rows — live growing answer
   - `barge_in` — interruption detected
   - `echo.gate` — mic paused during agent playback
6. Use **Cancel speech** for manual interruption.
7. Use **Reset key** if a stale/wrong key was saved in `localStorage`.
8. Hard reload with `Ctrl+F5` after UI updates.

Headphones are recommended; echo gate helps, but acoustic separation is still better.

---

## 10. Known constraints and troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `close 1008 invalid api key` | Wrong key in browser, often HF token | Click **Reset key**, paste agent API key only |
| `websocket error` / `1006` | Older server closed before accept | Already fixed; server now accepts before auth |
| Agent hears itself | Speaker echo into mic | Echo gate enabled; use headphones |
| `input.commit requires buffered audio` | Commit sent with no speech frames | Browser now commits only after 8+ voice frames |
| Truncated final answer | Draft cut off at ASR final | Final now seeded from draft and regenerated completely |
| `NaN ms` metrics | `nowMs()` string passed to numeric metric | `deltaMs()` returns number; metrics fixed |
| ASR import/CUDA failure | CUDA library path missing | `start_asr.sh` prepends venv `nvidia/*/lib` dirs to `LD_LIBRARY_PATH` |
| Maya WS size error | 64 KiB WS frame limit | TTS uses HTTP PCM streaming |
| GPU near full | RTX 3090 with three local models | Expected around 23.4/24 GB; avoid broad process kills |

---

## 11. Design decisions

1. **No hosted realtime APIs.** ASR, LLM, and TTS all run locally on the VPS.
2. **Direct vLLM control.** `AsyncLLM` + `StreamingInput` gives token-level control for action tokens and draft injection.
3. **Early draft, late speech.** Text generation starts before silence, but TTS waits for a complete final answer so the user does not hear a draft that may be revised.
4. **Seeded final answer.** Incomplete drafts are reused as context, not discarded.
5. **Echo gate in browser.** The safest place to know exactly when playback is active is the browser that plays the audio.
6. **HTTP PCM for TTS.** Avoids Maya's WebSocket frame-size limit and gives simple chunk streaming.
7. **PID-file supervision.** Restart scripts target exact process groups and wait for health instead of broad `pkill`.

---

## 12. One-line summary

**VANI-FD = Web Audio mic → FastAPI WebSocket → IndicConformer ASR → Gemma/vLLM controller + early draft → Maya2 PCM TTS → browser playback, with echo gate and barge-in.**

---

## 13. Sources and attribution

This repository bundles the ASR **source code** so a fresh clone does not need a second clone step. Model weights are intentionally **not** bundled; `bootstrap.sh` downloads them, and that is the only large download required after `git clone`.

| Component | Source | Bundled in repo? | Notes |
|---|---|---|---|
| Realtime ASR service | `https://github.com/ShivamB25/indicconformer-realtime-asr` | Yes, at commit `371dbfd5ebb382c51518d2332d967f591ffea91c` | Located in `indicconformer-realtime-asr/`; keep its own license/attribution |
| ASR model | `https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual` | No | Downloaded by `bootstrap.sh`; revision pinned in `start_asr.sh` |
| LLM model | `https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct` | No | Downloaded by `bootstrap.sh` into `models/` |
| LLM runtime | `vllm==0.31.0` | No | Installed by `bootstrap.sh`; direct `AsyncLLM` API used |
| TTS server source | `https://github.com/MayaResearch/maya2-native` | No | Installed by `bootstrap.sh` into `venvs/maya` |
| TTS model | `https://huggingface.co/maya-research/maya2-native` | No | Downloaded by `bootstrap.sh` into `models/` |
| Orchestrator/UI | This repository | Yes | `main.py` contains FastAPI app and embedded browser UI |

After cloning:

```bash
git clone https://github.com/gulshansharm-a/VANI-FD.git
cd VANI-FD
bash bootstrap.sh
bash start_asr.sh
bash start_maya.sh
bash start_orchestrator.sh
bash start_cloudflare.sh
```

Only the model download remains; all source code needed to run the stack is in this repository.
