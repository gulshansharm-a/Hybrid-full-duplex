import asyncio
import base64
import json
import logging
import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

try:
    from vllm import AsyncEngineArgs, SamplingParams
except ImportError:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import SamplingParams

try:
    from vllm.inputs.data import StreamingInput
except ImportError:
    from vllm.engine.protocol import StreamingInput

try:
    from vllm.v1.engine.async_llm import AsyncLLM
except ImportError:
    from vllm.engine.async_llm import AsyncLLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("voice-agent")

MODEL = os.getenv("GEMMA_MODEL", "/root/voice-agent/models/gemma-4-12b-qat-w4a16-ct")
ASR_WS = os.getenv("ASR_WS", "ws://127.0.0.1:8000/v1/realtime/native")
MAYA_WS = os.getenv("MAYA_WS", "ws://127.0.0.1:8080/v1/tts/stream")
MAYA_HTTP = os.getenv("MAYA_HTTP", "http://127.0.0.1:8080")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "9000"))
API_KEY = os.getenv("AGENT_API_KEY", "")

SYSTEM = """You are a realtime dialogue controller for a Hindi/Hinglish voice agent.
Read incremental ASR text and output exactly one action token.
A = send a short backchannel such as hmm/haan/achha.
L = keep listening, say nothing.
F = the user's turn is complete; generate a final answer.
W = wait because the utterance looks incomplete.
Never output words. Output exactly one token: A, L, F, or W.
State includes language, whether an ACK was already sent, and the latest stable transcript.
Incomplete speech often ends with aur, kyunki, agar, and, because, if, ya, toh, matlab, or a dangling comma.
"""

FINAL_SYSTEM = """You are a warm, concise Hindi/Hinglish voice assistant.
Answer in the same language and script as the user. Keep answers short and spoken, usually 1-4 sentences.
Do not mention ASR, controllers, or internal state. If the user is casual, be casual. If unsure, ask a brief clarifying question.
"""

DRAFT_SYSTEM = FINAL_SYSTEM + """ If extra user words arrive later, naturally extend or revise your answer using all of them. If a previous draft is shown, build on it instead of starting from scratch."""

DRAFT_MIN_CHARS = int(os.getenv("DRAFT_MIN_CHARS", "10"))

WEB_UI = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice Agent — Live Console</title>
<style>
:root{--bg:#0b0f14;--panel:#121821;--line:#22303f;--txt:#e8eef5;--mut:#8da0b5;--ok:#3ddc97;--warn:#ffc857;--err:#ff6b6b;--info:#5aa9ff;--audio:#c084fc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.app{max-width:1500px;margin:auto;padding:18px}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:14px}
h1{font-size:18px;margin:0;letter-spacing:.3px}
.sub{color:var(--mut);font-size:12px;margin-top:3px}
.pill{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);background:#0e141c;border-radius:999px;padding:7px 13px;font-size:12px;text-transform:uppercase;letter-spacing:1px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mut)}
.pill[data-state="ready"] .dot,.pill[data-state="idle"] .dot{background:var(--mut)}
.pill[data-state="listening"] .dot{background:var(--info);box-shadow:0 0 12px var(--info)}
.pill[data-state="thinking"] .dot{background:var(--warn);box-shadow:0 0 12px var(--warn)}
.pill[data-state="speaking"] .dot{background:var(--ok);box-shadow:0 0 12px var(--ok)}
main{display:grid;grid-template-columns:minmax(320px,42%) 1fr;gap:14px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;min-height:620px}
.panel.right{display:flex;flex-direction:column;min-height:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
label{display:block;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.7px;margin-bottom:5px}
input,select{width:100%;background:#0c1219;border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:9px 10px;outline:none;font:inherit}
input:focus,select:focus{border-color:var(--info)}
.btns{display:flex;gap:8px;margin-top:14px;flex-wrap:wrap}
button{border:1px solid var(--line);background:#18212c;color:var(--txt);border-radius:8px;padding:9px 14px;font:inherit;cursor:pointer}
button:hover{border-color:var(--info)}
button:disabled{opacity:.45;cursor:not-allowed}
button.primary{background:var(--ok);color:#04231a;border-color:var(--ok);font-weight:700}
button.danger{background:#2a1519;border-color:#5c2b33;color:#ffb3b3}
.meter{height:7px;border-radius:99px;background:#0c1219;border:1px solid var(--line);overflow:hidden;margin:12px 0 4px}
.meter > i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--info),var(--ok));transition:width .08s linear}
.small{color:var(--mut);font-size:11px}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:16px}
.metric{background:#0c1219;border:1px solid var(--line);border-radius:9px;padding:9px}
.metric b{display:block;font-size:16px;color:var(--txt)}
.metric span{font-size:10px;color:var(--mut);text-transform:uppercase;letter-spacing:.5px}
.card{margin-top:14px;background:#0c1219;border:1px solid var(--line);border-radius:9px;padding:11px;min-height:58px}
.card .k{color:var(--mut);font-size:10px;text-transform:uppercase;letter-spacing:.7px}
.card .v{margin-top:5px;white-space:pre-wrap;word-break:break-word}
.logs{flex:1;overflow:auto;min-height:420px;max-height:60vh;border:1px solid var(--line);border-radius:10px;background:#090d12;padding:8px}
.row{display:grid;grid-template-columns:82px 150px 1fr auto;gap:9px;align-items:start;padding:5px 6px;border-bottom:1px solid #161f29;font-size:12px}
.row:last-child{border-bottom:0}
.time{color:#5f7488}
.ev{color:var(--info)}
.msg{color:var(--txt);white-space:pre-wrap;word-break:break-word}
.badge{color:var(--mut);font-size:11px}
.row.ok .ev{color:var(--ok)}
.row.warn .ev{color:var(--warn)}
.row.err .ev,.row.err .msg{color:var(--err)}
.row.audio .ev{color:var(--audio)}
.bar{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:9px}
.bar h2{font-size:13px;margin:0;letter-spacing:.6px;text-transform:uppercase;color:var(--mut)}
.note{margin-top:10px;color:var(--mut);font-size:11px}
@media(max-width:980px){main{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body>
<div class="app">
<header>
<div><h1>Voice Agent — Live Console</h1><div class="sub">Continuous ASR → controller → Gemma answer → Maya speech</div></div>
<div class="pill" id="pill" data-state="idle"><i class="dot"></i><span id="stateText">idle</span></div>
</header>
<main>
<section class="panel">
<div class="grid">
<div><label for="key">API key</label><input id="key" type="password" autocomplete="off" placeholder="paste agent key"></div>
<div><label for="lang">Language</label><select id="lang"><option value="hi">Hindi</option><option value="en">English</option><option value="mr">Marathi</option><option value="gu">Gujarati</option><option value="ta">Tamil</option><option value="te">Telugu</option></select></div>
</div>
<div class="btns">
<button id="start" class="primary">Start mic</button>
<button id="stop" disabled>Stop</button>
<button id="cancel" class="danger" disabled>Cancel speech</button>
<button id="clear">Clear logs</button>
<button id="resetKey">Reset key</button>
</div>
<div class="meter"><i id="level"></i></div>
<div class="small"><span id="conn">not connected</span> · frames <span id="frames">0</span> · <span id="note">headphones recommended</span></div>
<div class="metrics">
<div class="metric"><b id="mPartial">—</b><span>first partial</span></div>
<div class="metric"><b id="mDraft">—</b><span>first draft</span></div>
<div class="metric"><b id="mFinal">—</b><span>asr final</span></div>
<div class="metric"><b id="mDecision">—</b><span>decision</span></div>
<div class="metric"><b id="mAudio">—</b><span>first audio</span></div>
<div class="metric"><b id="mTotal">—</b><span>total</span></div>
</div>
<div class="card"><div class="k">Live transcript</div><div class="v" id="partial">—</div></div>
<div class="card"><div class="k">Final user utterance</div><div class="v" id="final">—</div></div>
<div class="card"><div class="k">Assistant answer</div><div class="v" id="answer">—</div></div>
</section>
<section class="panel right">
<div class="bar"><h2>Event stream</h2><span class="small" id="clk">—</span></div>
<div class="logs" id="logs"></div>
<div class="note">Latency measured from first detected voice frame. Barge-in: start speaking while the agent talks.</div>
</section>
</main>
</div>
<script>
const $ = id => document.getElementById(id);
const logBox = $('logs');
let ws = null, micCtx = null, playCtx = null, stream = null, source = null, processor = null, sink = null;
let micOn = false, busy = false, sessionReady = false, frames = 0, inSpeech = false, speechStart = 0, lastVoice = 0, committed = true, barged = false, currentState = 'idle', echoFloor = 0.03, highVoiceFrames = 0, echoGateActive = false;
let firstPartial = false, finalAt = 0, commitAt = 0, audioChunks = 0, audioRow = null, framesSinceSpeech = 0, lastAudioLabel = '', draftRow = null, draftAt = 0;
let audioQueue = [], activeSources = new Set(), playing = false;
const keyInput = $('key');
const queryKey = new URLSearchParams(location.search).get('key') || '';
keyInput.value = localStorage.getItem('agentKey') || queryKey;

function setState(s){ currentState = s; $('pill').dataset.state = s; $('stateText').textContent = s; }
function metric(id, v){ $(id).textContent = (typeof v !== 'number' || !isFinite(v)) ? '—' : Math.round(v) + ' ms'; }
function deltaMs(t){ return t ? performance.now() - t : null; }
function nowMs(t){ const d = deltaMs(t); return d === null ? '—' : Math.round(d) + ' ms'; }
function resetTurn(){ firstPartial = false; finalAt = 0; commitAt = 0; audioChunks = 0; audioRow = null; framesSinceSpeech = 0; barged = false; draftRow = null; draftAt = 0; $('answer').textContent = ''; ['mPartial','mDraft','mFinal','mDecision','mAudio','mTotal'].forEach(id => metric(id, null)); }
function clsFor(t){
  if (t.includes('error') || t.includes('failed') || t === 'tts.cancelled') return 'err';
  if (t === 'asr.final' || t === 'response.draft' || t === 'draft.start' || t === 'response.text' || t === 'tts.end' || t === 'session.ready') return 'ok';
  if (t === 'decision' || t === 'input.commit' || t === 'barge_in') return 'warn';
  if (t === 'tts.audio' || t === 'tts.start') return 'audio';
  return '';
}
function logEvent(type, msg, badge){
  const row = document.createElement('div');
  row.className = 'row ' + clsFor(type);
  const time = document.createElement('span'); time.className = 'time'; time.textContent = new Date().toLocaleTimeString();
  const ev = document.createElement('span'); ev.className = 'ev'; ev.textContent = type;
  const body = document.createElement('span'); body.className = 'msg'; body.textContent = msg || '';
  const tag = document.createElement('span'); tag.className = 'badge'; tag.textContent = badge || '';
  row.append(time, ev, body, tag);
  logBox.appendChild(row);
  while (logBox.children.length > 240) logBox.removeChild(logBox.firstChild);
  logBox.scrollTop = logBox.scrollHeight;
  return row;
}
function sendJson(obj){ if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
function wsUrl(){
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  return proto + location.host + '/ws/converse';
}
function stopPlayback(){
  for (const s of activeSources) { try { s.stop(); } catch (e) {} }
  activeSources.clear(); audioQueue = []; playing = false;
}
function playNext(){
  if (playing || !audioQueue.length || !playCtx) return;
  const src = playCtx.createBufferSource();
  src.buffer = audioQueue.shift();
  activeSources.add(src);
  src.onended = () => { activeSources.delete(src); playing = false; playNext(); };
  src.connect(playCtx.destination);
  src.start();
  playing = true;
}
function decodePcm(b64){
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer);
  const buf = playCtx.createBuffer(1, pcm.length, 24000), ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  return buf;
}
function commitTurn(){
  if (!sessionReady || !ws || ws.readyState !== 1) {
    logEvent('error', 'cannot commit: websocket not connected', '');
    return;
  }
  if (committed || !speechStart) return;
  if (framesSinceSpeech < 8) { committed = true; inSpeech = false; return; }
  committed = true; commitAt = performance.now(); inSpeech = false;
  sendJson({type:'input.commit'});
  setState('thinking');
  logEvent('input.commit', 'silence detected, forcing ASR final', framesSinceSpeech + ' frames');
}
async function startMic(){
  if (micOn) return;
  const AudioCtor = window.AudioContext || window.webkitAudioContext;
  playCtx = playCtx || new AudioCtor();
  await playCtx.resume();
  try { micCtx = new AudioCtor({sampleRate:16000}); } catch (e) { micCtx = new AudioCtor(); }
  await micCtx.resume();
  stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
  source = micCtx.createMediaStreamSource(stream);
  processor = micCtx.createScriptProcessor(4096, 1, 1);
  sink = micCtx.createGain(); sink.gain.value = 0;
  processor.onaudioprocess = e => {
    const data = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length), t = performance.now();
    $('level').style.width = Math.min(100, Math.round(rms * 900)) + '%';
    if (playing || currentState === 'speaking') {
      if (!echoGateActive) {
        echoGateActive = true; echoFloor = 0.03; highVoiceFrames = 0;
        logEvent('echo.gate', 'mic paused while agent speaks', 'ASR muted');
      }
      echoFloor = Math.max(echoFloor * 0.995, rms);
      const threshold = Math.max(0.09, Math.min(0.22, echoFloor * 1.8));
      highVoiceFrames = rms > threshold ? highVoiceFrames + 1 : 0;
      if (highVoiceFrames >= 2 && !barged) {
        barged = false; stopPlayback(); sendJson({type:'barge_in'});
        setState('listening'); inSpeech = true; speechStart = t; committed = false; framesSinceSpeech = 0; echoGateActive = false;
        logEvent('barge_in', 'voice interrupted playback', rms.toFixed(3));
      }
      return;
    }
    if (echoGateActive) {
      echoGateActive = false; highVoiceFrames = 0;
      logEvent('echo.gate', 'mic resumed', 'ASR active');
    }
    if (rms > 0.025) {
      lastVoice = t;
      if (!inSpeech) { inSpeech = true; speechStart = t; committed = false; resetTurn(); }
      framesSinceSpeech++;
    }
    for (let off = 0; off < data.length; off += 320) {
      const frame = new Int16Array(320);
      for (let j = 0; j < 320; j++) {
        const v = data[off + j] || 0;
        frame[j] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      }
      if (micOn && sessionReady && ws && ws.readyState === 1) { ws.send(frame.buffer); frames++; $('frames').textContent = frames; }
    }
    if (inSpeech && !committed && t - lastVoice > 700) commitTurn();
  };
  source.connect(processor); processor.connect(sink); sink.connect(micCtx.destination);
  micOn = true;
  logEvent('mic.start', '16k mono PCM16 stream active', micCtx.sampleRate + ' Hz');
}
function stopMic(){
  micOn = false;
  if (processor) processor.onaudioprocess = null;
  if (source) source.disconnect();
  if (sink) sink.disconnect();
  if (stream) stream.getTracks().forEach(t => t.stop());
  processor = source = sink = stream = null;
  $('level').style.width = '0%';
  logEvent('mic.stop', 'microphone released', '');
}
function onMessage(raw){
  let m;
  try { m = JSON.parse(raw); } catch (e) { return; }
  const type = m.type || 'event';
  switch (type) {
    case 'session.ready':
      sessionReady = true;
      setState('ready'); $('conn').textContent = 'connected · ' + location.host;
      logEvent(type, 'session ' + (m.session_id || ''), m.sample_rate + ' Hz');
      break;
    case 'asr.partial':
      $('partial').textContent = m.text || '';
      if (!firstPartial) { firstPartial = true; metric('mPartial', deltaMs(speechStart)); }
      logEvent(type, m.text || '', m.stable ? ('stable: ' + m.stable) : '');
      break;
    case 'asr.final':
      $('partial').textContent = '';
      $('final').textContent = m.text || '';
      if (m.text) finalAt = performance.now();
      metric('mFinal', deltaMs(speechStart));
      setState('thinking');
      logEvent(type, m.text || '', nowMs(speechStart));
      break;
    case 'decision':
      metric('mDecision', deltaMs(finalAt));
      logEvent(type, 'controller chose ' + m.action, '');
      break;
    case 'ack':
      logEvent(type, m.text || '', '');
      break;
    case 'draft.start':
      draftAt = performance.now(); draftRow = null; $('answer').textContent = '';
      metric('mDraft', deltaMs(speechStart));
      logEvent(type, m.text || '', 'early generation');
      break;
    case 'response.draft':
      $('answer').textContent = m.text || '';
      if (!draftRow) draftRow = logEvent(type, m.text || '', 'streaming');
      else { draftRow.querySelector('.msg').textContent = m.text || ''; draftRow.querySelector('.badge').textContent = (m.text || '').length + ' chars'; }
      break;
    case 'response.start':
      setState('thinking');
      logEvent(type, '', '');
      break;
    case 'response.text':
      $('answer').textContent = m.text || '';
      logEvent(type, m.text || '', (m.text || '').length + ' chars');
      break;
    case 'tts.start':
      resetTurnAudioOnly(); setState('speaking'); lastAudioLabel = 'final';
      logEvent(type, '', m.sample_rate + ' Hz');
      break;
    case 'tts.audio':
      lastAudioLabel = m.label || 'final';
      if (lastAudioLabel === 'final' && !audioChunks) { metric('mAudio', deltaMs(finalAt)); audioRow = logEvent(type, 'PCM16 stream started', m.encoding || ''); }
      if (lastAudioLabel === 'final') audioChunks++;
      audioQueue.push(decodePcm(m.audio));
      playNext();
      break;
    case 'tts.end':
      if (lastAudioLabel === 'final') {
        if (audioRow) audioRow.querySelector('.badge').textContent = audioChunks + ' chunks';
        metric('mTotal', deltaMs(commitAt));
        logEvent(type, m.reason || '', audioChunks + ' chunks');
      }
      break;
    case 'tts.cancelled':
      stopPlayback(); setState('listening');
      logEvent(type, 'playback stopped', '');
      break;
    case 'response.done':
      setState(commitAt ? 'ready' : 'idle');
      logEvent(type, '', '');
      break;
    case 'session.stopped':
      setState('idle'); logEvent(type, '', '');
      break;
    case 'error':
      logEvent(type, m.message || '', '');
      break;
    default:
      logEvent(type, JSON.stringify(m).slice(0, 180), '');
  }
}
function resetTurnAudioOnly(){ audioChunks = 0; audioRow = null; barged = false; stopPlayback(); }
async function start(){
  if (busy) return;
  const key = keyInput.value.trim();
  if (!key) { logEvent('error', 'API key required', ''); keyInput.focus(); return; }
  localStorage.setItem('agentKey', key);
  busy = true; sessionReady = false; $('start').disabled = true; resetTurn();
  ws = new WebSocket(wsUrl() + '?key=' + encodeURIComponent(key));
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    logEvent('ws.open', wsUrl(), '');
    sendJson({type:'session.start', language:$('lang').value, mode:'latency', voice:'plain'});
    $('stop').disabled = false; $('cancel').disabled = false;
  };
  ws.onmessage = e => onMessage(e.data);
  ws.onerror = () => logEvent('error', 'websocket error', '');
  ws.onclose = e => {
    sessionReady = false;
    logEvent('ws.close', 'code ' + e.code + (e.reason ? ' · ' + e.reason : ''), '');
    if (e.code === 1008) logEvent('error', 'wrong API key — click Reset key, then paste the correct key', '');
    setState('idle'); $('start').disabled = false; $('stop').disabled = true; $('cancel').disabled = true; busy = false;
  };
  try { await startMic(); } catch (e) { logEvent('error', 'mic failed: ' + e.message, ''); }
}
function stop(){
  sessionReady = false;
  sendJson({type:'session.stop'});
  stopMic(); stopPlayback();
  if (ws) { ws.close(); ws = null; }
  busy = false; $('start').disabled = false; $('stop').disabled = true; $('cancel').disabled = true;
  setState('idle'); $('conn').textContent = 'not connected';
}
$('start').addEventListener('click', start);
$('stop').addEventListener('click', stop);
$('cancel').addEventListener('click', () => { sendJson({type:'barge_in'}); stopPlayback(); setState('listening'); logEvent('barge_in', 'manual cancel sent', ''); });
$('clear').addEventListener('click', () => { logBox.innerHTML = ''; });
$('resetKey').addEventListener('click', () => { localStorage.removeItem('agentKey'); keyInput.value = ''; logEvent('key.reset', 'saved key cleared', ''); });
setInterval(() => { $('clk').textContent = new Date().toLocaleTimeString(); }, 1000);
logEvent('ui.ready', 'browser client loaded', '');
</script>
</body>
</html>
"""

LANG_NAME = {
    "hi": "Hindi",
    "en": "English",
    "mr": "Marathi",
    "gu": "Gujarati",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
}

ACK_TEXT = {
    "hi": "हाँ, अच्छा।",
    "en": "Mm-hm, right.",
    "mr": "हो, ठीक आहे.",
    "gu": "હા, સારું.",
    "ta": "ஆம், சரி.",
    "te": "అవును, సరి.",
    "ml": "അതെ, ശരി.",
    "kn": "ಹೌದು, ಸರಿ.",
}

VALID_ACTIONS = {"A": "ACK", "L": "LISTEN", "F": "FINAL", "W": "WAIT"}
INCOMPLETE = ("aur", "kyunki", "agar", "ya", "toh", "matlab", "and", "because", "if", "but", "so", ",")


@dataclass
class SessionState:
    sid: str
    language: str = "hi"
    voice: str = "plain"
    mode: str = "latency"
    committed: str = ""
    last_partial: str = ""
    ack_sent: bool = False
    speaking: bool = False
    finalized: bool = False
    listener_task: asyncio.Task | None = None
    tts_task: asyncio.Task | None = None
    tts_ws: Any = None
    tts_context: str | None = None
    tts_cancel: asyncio.Event | None = None
    input_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    input_done: asyncio.Event = field(default_factory=asyncio.Event)
    draft_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    draft_task: asyncio.Task | None = None
    draft_started: bool = False
    draft_prefix: str = ""
    draft_text: str = ""


class Gemma:
    def __init__(self) -> None:
        self.llm: Any = None
        self.tokenizer: Any = None
        self.action_ids: dict[str, int] = {}

    async def start(self) -> None:
        args = AsyncEngineArgs(
            model=MODEL,
            tokenizer=MODEL,
            gpu_memory_utilization=float(os.getenv("VLLM_GPU_UTIL", "0.42")),
            max_model_len=int(os.getenv("VLLM_MAX_LEN", "4096")),
            max_num_seqs=int(os.getenv("VLLM_MAX_SEQS", "2")),
            enforce_eager=True,
            disable_log_stats=True,
            seed=0,
        )
        self.llm = AsyncLLM.from_engine_args(args)
        try:
            self.tokenizer = self.llm.get_tokenizer()
        except Exception:
            self.tokenizer = None
        if self.tokenizer is None:
            raise RuntimeError("Gemma tokenizer unavailable")
        for label in VALID_ACTIONS:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"Action token {label!r} is not a single token: {ids}")
            self.action_ids[label] = ids[0]
        log.info("Gemma loaded: %s actions=%s", MODEL, self.action_ids)

    def decode(self, token_id: int) -> str:
        try:
            text = self.tokenizer.decode([token_id], skip_special_tokens=True).strip()
        except Exception:
            text = ""
        return text

    def action_from_token(self, token_id: int) -> str | None:
        for label, tid in self.action_ids.items():
            if tid == token_id:
                return label
        text = self.decode(token_id).upper()
        return text if text in VALID_ACTIONS else None

    def sampling(self, final: bool = False) -> Any:
        kwargs: dict[str, Any] = {
            "temperature": 0.0 if not final else 0.6,
            "max_tokens": 1 if not final else int(os.getenv("FINAL_MAX_TOKENS", "256")),
            "top_p": 1.0 if not final else 0.9,
        }
        if not final:
            try:
                kwargs["allowed_token_ids"] = list(self.action_ids.values())
            except Exception:
                pass
        return SamplingParams(**kwargs)

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def chat_tokens(self, messages: list[dict[str, str]]) -> list[int]:
        try:
            out = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
            if isinstance(out, str):
                return self.tokenize(out)
            if isinstance(out, Mapping):
                return [int(x) for x in out.get("input_ids", [])]
            if out is not None:
                return [int(x) for x in out]
        except Exception as exc:
            log.warning("apply_chat_template failed: %s", exc)
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self.tokenize(text)

    async def decide(self, queue: asyncio.Queue, on_action: Any) -> None:
        request_id = "listen-" + uuid.uuid4().hex

        async def inputs() -> AsyncIterator[Any]:
            first = await queue.get()
            if first is None:
                return
            yield StreamingInput(prompt={"type": "token", "prompt_token_ids": first})
            while True:
                item = await queue.get()
                if item is None:
                    return
                yield StreamingInput(prompt={"type": "token", "prompt_token_ids": item})

        try:
            async for output in self.llm.generate(
                prompt=inputs(),
                sampling_params=self.sampling(False),
                request_id=request_id,
            ):
                if not output.outputs:
                    continue
                token_ids = output.outputs[0].token_ids
                if not token_ids:
                    continue
                action = self.action_from_token(int(token_ids[-1]))
                if action:
                    await on_action(action)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("listener failed: %s", exc)

    async def respond(
        self,
        transcript: str,
        language: str,
        history: list[dict[str, str]],
        seed: str | None = None,
    ) -> str:
        lang = LANG_NAME.get(language, language)
        system = DRAFT_SYSTEM if seed else FINAL_SYSTEM
        messages = [
            {"role": "system", "content": system + f" Language: {lang}."},
            *history[-8:],
        ]
        if seed:
            messages.append({"role": "assistant", "content": seed})
        messages.append({"role": "user", "content": transcript})
        prompt = self.chat_tokens(messages)
        text = ""
        try:
            async for output in self.llm.generate(
                prompt=prompt,
                sampling_params=self.sampling(True),
                request_id="final-" + uuid.uuid4().hex,
            ):
                if output.outputs:
                    text = output.outputs[0].text
        except Exception as exc:
            log.exception("final generation failed: %s", exc)
        return clean_answer(text)

    async def respond_stream(
        self,
        queue: asyncio.Queue,
        on_text: Any,
        language: str,
        history: list[dict[str, str]],
        seed: str | None = None,
    ) -> str:
        lang = LANG_NAME.get(language, language)
        messages = [
            {"role": "system", "content": DRAFT_SYSTEM + f" Language: {lang}."},
            *history[-8:],
        ]
        if seed:
            messages.append({"role": "assistant", "content": seed})
        first = await queue.get()
        if first is None:
            return ""
        messages.append({"role": "user", "content": first})
        prompt = self.chat_tokens(messages)

        async def inputs() -> AsyncIterator[Any]:
            yield StreamingInput(prompt={"type": "token", "prompt_token_ids": prompt})
            while True:
                item = await queue.get()
                if item is None:
                    return
                yield StreamingInput(prompt={"type": "token", "prompt_token_ids": item})

        text = ""
        try:
            async for output in self.llm.generate(
                prompt=inputs(),
                sampling_params=self.sampling(True),
                request_id="draft-" + uuid.uuid4().hex,
            ):
                if not output.outputs:
                    continue
                candidate = clean_answer(output.outputs[0].text)
                if candidate and candidate != text:
                    text = candidate
                    await on_text(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("draft generation failed: %s", exc)
        return text


def clean_answer(text: str) -> str:
    text = re.sub(r"<\|channel\|>thought.*?<\|channel\|>", "", text, flags=re.S)
    text = re.sub(r"<\|channel\|>(thought|answer)\n?", "", text)
    text = re.sub(r"<\|turn\|>", "", text)
    text = re.sub(r"<\|[^>|]+\|>", "", text)
    return text.strip()


app = FastAPI(title="Full-duplex voice orchestrator")
gemma = Gemma()
ack_cache: dict[str, bytes] = {}


def stable_prefix(old: str, new: str) -> str:
    n = min(len(old), len(new))
    i = 0
    while i < n and old[i] == new[i]:
        i += 1
    return old[:i].strip()


async def health() -> JSONResponse:
    status: dict[str, Any] = {"service": "ok", "gemma": bool(gemma.llm)}
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(MAYA_HTTP + "/health")
            status["maya"] = r.status_code == 200
    except Exception:
        status["maya"] = False
    return JSONResponse(status)


app.add_api_route("/health", health, methods=["GET"])


async def ui() -> HTMLResponse:
    return HTMLResponse(WEB_UI)


app.add_api_route("/", ui, methods=["GET"])
app.add_api_route("/app", ui, methods=["GET"])


class Converse:
    def __init__(self, ws: WebSocket, accepted: bool = False) -> None:
        self.ws = ws
        self.accepted = accepted
        self.send_lock = asyncio.Lock()
        self.state = SessionState(sid=uuid.uuid4().hex[:12])
        self.history: list[dict[str, str]] = []
        self.asr_ws: Any = None
        self.pending_tts: set[asyncio.Task] = set()

    async def send(self, obj: dict[str, Any]) -> None:
        try:
            async with self.send_lock:
                await self.ws.send_json(obj)
        except Exception:
            pass

    async def send_audio(self, pcm: bytes, sample_rate: int, label: str) -> None:
        await self.send({
            "type": "tts.audio",
            "label": label,
            "sample_rate": sample_rate,
            "encoding": "pcm_s16le",
            "audio": base64.b64encode(pcm).decode(),
        })

    async def run(self) -> None:
        if not self.accepted:
            await self.ws.accept()
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await self.handle_audio(bytes(msg["bytes"]))
                    continue
                try:
                    event = json.loads(msg.get("text") or "{}")
                except json.JSONDecodeError:
                    await self.send({"type": "error", "message": "invalid_json"})
                    continue
                await self.handle_event(event)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            log.exception("session failed: %s", exc)
            await self.send({"type": "error", "message": str(exc)})
        finally:
            await self.cleanup()

    async def handle_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "session.start":
            self.state.language = str(event.get("language") or "hi")
            self.state.voice = str(event.get("voice") or "plain")
            self.state.mode = str(event.get("mode") or "latency")
            await self.start_asr()
            return
        if kind == "input.commit":
            if self.asr_ws is not None:
                await self.asr_ws.send(json.dumps({"type": "input.commit"}))
            return
        if kind == "tts.cancel" or kind == "barge_in":
            await self.cancel_tts()
            return
        if kind == "session.stop":
            await self.send({"type": "session.stopped"})

    async def handle_audio(self, frame: bytes) -> None:
        if len(frame) != 640:
            await self.send({"type": "error", "message": "expected 640-byte PCM16 16k frame"})
            return
        if self.asr_ws is None:
            await self.send({"type": "error", "message": "session not started"})
            return
        await self.asr_ws.send(frame)

    async def start_asr(self) -> None:
        if self.asr_ws is not None:
            return
        try:
            self.asr_ws = await websockets.connect(ASR_WS, max_size=None, open_timeout=10)
            await self.asr_ws.send(json.dumps({
                "type": "session.start",
                "language": self.state.language,
                "format": "pcm_s16le",
                "sample_rate": 16000,
                "channels": 1,
                "mode": self.state.mode,
                "vad": True,
            }))
            self.state.listener_task = asyncio.create_task(gemma.decide(self.state.input_queue, self.on_action))
            asyncio.create_task(self.asr_reader())
            await self.send({"type": "session.ready", "session_id": self.state.sid, "sample_rate": 16000})
        except Exception as exc:
            await self.send({"type": "error", "message": f"asr_connect_failed: {exc}"})

    async def asr_reader(self) -> None:
        try:
            async for raw in self.asr_ws:
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "transcript.partial":
                    text = str(event.get("text") or "")
                    previous = self.state.last_partial
                    stable = stable_prefix(previous, text) if previous else text
                    self.state.last_partial = text
                    if len(stable) > len(self.state.committed):
                        self.state.committed = stable
                        await self.feed_listener(stable, "partial")
                        await self.feed_draft(stable)
                    await self.send({"type": "asr.partial", "text": text, "stable": self.state.committed})
                elif kind == "transcript.final":
                    text = str(event.get("text") or "").strip()
                    if text:
                        self.state.committed = text
                        await self.feed_listener(text, "final")
                    await self.send({"type": "asr.final", "text": text})
                    await self.finalize(text)
                elif kind == "error":
                    await self.send({"type": "error", "message": str(event.get("message") or "asr_error")})
        except Exception as exc:
            log.exception("asr reader failed: %s", exc)
            await self.send({"type": "error", "message": f"asr_reader_failed: {exc}"})

    async def feed_listener(self, text: str, phase: str) -> None:
        if self.state.finalized or gemma.llm is None:
            return
        last_action = getattr(self.state, "last_action", "L")
        state_text = (
            f"STATE language={self.state.language} ack_sent={str(self.state.ack_sent).lower()} "
            f"last_action={last_action} phase={phase}\nNEW_ASR: {text}"
        )
        await self.state.input_queue.put(gemma.tokenize(state_text))

    async def start_draft(self, transcript: str, seed: str | None = None) -> asyncio.Task:
        self.state.draft_started = True
        self.state.draft_prefix = transcript
        self.state.draft_queue = asyncio.Queue()
        self.state.draft_task = asyncio.create_task(
            gemma.respond_stream(
                self.state.draft_queue,
                self.on_draft,
                self.state.language,
                self.history,
                seed,
            )
        )
        await self.state.draft_queue.put(transcript)
        await self.send({"type": "draft.start", "text": transcript})
        return self.state.draft_task

    async def on_draft(self, text: str) -> None:
        self.state.draft_text = text
        await self.send({"type": "response.draft", "text": text})

    async def feed_draft(self, text: str) -> None:
        if self.state.finalized or gemma.llm is None:
            return
        text = text.strip()
        if not self.state.draft_started:
            if len(text) >= DRAFT_MIN_CHARS and " " in text:
                await self.start_draft(text)
            return
        if len(text) <= len(self.state.draft_prefix):
            return
        addition = text[len(self.state.draft_prefix):].strip()
        if not addition:
            return
        self.state.draft_prefix = text
        task = self.state.draft_task
        if task is not None and not task.done():
            await self.state.draft_queue.put("USER_ADDITION: " + addition)
        else:
            await self.start_draft(text, seed=self.state.draft_text or None)

    async def finish_draft(self, transcript: str) -> str:
        if not self.state.draft_started or gemma.llm is None:
            return await gemma.respond(transcript, self.state.language, self.history)
        task = self.state.draft_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        return await gemma.respond(
            transcript,
            self.state.language,
            self.history,
            seed=self.state.draft_text or None,
        )

    async def on_action(self, action: str) -> None:
        self.state.last_action = action
        await self.send({"type": "decision", "action": action})
        if action == "A" and not self.state.ack_sent and not self.state.speaking:
            self.state.ack_sent = True
            await self.play_ack()

    async def play_ack(self) -> None:
        lang = self.state.language
        if lang not in ack_cache:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    r = await client.post(MAYA_HTTP + "/v1/audio/speech", json={
                        "input": ACK_TEXT.get(lang, ACK_TEXT["hi"]),
                        "language": lang,
                        "voice": self.state.voice,
                        "response_format": "pcm",
                    })
                    r.raise_for_status()
                    ack_cache[lang] = r.content
            except Exception as exc:
                log.warning("ack generation failed: %s", exc)
                await self.send({"type": "ack", "text": ACK_TEXT.get(lang, "हाँ")})
                return
        await self.send({"type": "ack", "text": ACK_TEXT.get(lang, "हाँ")})
        await self.send_audio(ack_cache[lang], 24000, "ack")

    async def finalize(self, transcript: str) -> None:
        if self.state.finalized or not transcript:
            return
        self.state.finalized = True
        if self.state.input_queue is not None and self.state.listener_task is not None:
            await self.state.input_queue.put(None)
        self.history.append({"role": "user", "content": transcript})
        await self.send({"type": "response.start"})
        answer = await self.finish_draft(transcript)
        if not answer:
            answer = await gemma.respond(transcript, self.state.language, self.history)
        self.history.append({"role": "assistant", "content": answer})
        await self.send({"type": "response.text", "text": answer})
        if answer:
            self.state.speaking = True
            task = asyncio.create_task(self.speak(answer))
            self.pending_tts.add(task)
            task.add_done_callback(self.pending_tts.discard)
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                log.exception("tts failed: %s", exc)
        self.state.speaking = False
        await self.send({"type": "response.done"})
        self.reset_turn()

    def reset_turn(self) -> None:
        self.state.committed = ""
        self.state.last_partial = ""
        self.state.ack_sent = False
        self.state.finalized = False
        if self.state.draft_task is not None and not self.state.draft_task.done():
            self.state.draft_task.cancel()
        self.state.draft_started = False
        self.state.draft_prefix = ""
        self.state.draft_text = ""
        self.state.draft_queue = asyncio.Queue()
        if self.state.listener_task is not None and not self.state.listener_task.done():
            self.state.listener_task.cancel()
        self.state.listener_task = asyncio.create_task(gemma.decide(self.state.input_queue, self.on_action))

    async def speak(self, text: str) -> None:
        cancel = asyncio.Event()
        self.state.tts_cancel = cancel
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", MAYA_HTTP + "/v1/audio/speech", json={
                    "input": text,
                    "language": self.state.language,
                    "voice": self.state.voice,
                    "response_format": "pcm",
                    "normalize": True,
                }) as response:
                    response.raise_for_status()
                    await self.send({"type": "tts.start", "sample_rate": 24000})
                    async for chunk in response.aiter_bytes():
                        if cancel.is_set():
                            break
                        for i in range(0, len(chunk), 4800):
                            await self.send_audio(chunk[i:i + 4800], 24000, "final")
                    await self.send({"type": "tts.end", "reason": "cancelled" if cancel.is_set() else "done"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("tts stream failed: %s", exc)
            await self.send({"type": "error", "message": f"tts_failed: {exc}"})
        finally:
            self.state.tts_cancel = None

    async def cancel_tts(self) -> None:
        cancel = self.state.tts_cancel
        if cancel is not None:
            cancel.set()
        for task in list(self.pending_tts):
            task.cancel()
        await self.send({"type": "tts.cancelled"})

    async def cleanup(self) -> None:
        if self.asr_ws is not None:
            try:
                await self.asr_ws.close()
            except Exception:
                pass
        await self.cancel_tts()
        if self.state.draft_task is not None and not self.state.draft_task.done():
            self.state.draft_task.cancel()
        if self.state.listener_task is not None and not self.state.listener_task.done():
            self.state.listener_task.cancel()


@app.websocket("/ws/converse")
async def converse(ws: WebSocket) -> None:
    await ws.accept()
    supplied = ws.query_params.get("key") or ws.headers.get("x-api-key")
    if API_KEY and supplied != API_KEY:
        await ws.close(code=1008, reason="invalid api key")
        return
    await Converse(ws, accepted=True).run()


@app.on_event("startup")
async def startup() -> None:
    await gemma.start()


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, ws_max_size=16 * 1024 * 1024)
