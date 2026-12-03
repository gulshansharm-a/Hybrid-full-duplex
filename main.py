import asyncio
import base64
import hmac
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

try:
    from vllm import AsyncEngineArgs, SamplingParams
except ImportError:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import SamplingParams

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
DEFAULT_VOICE = "Ahana"
AMBIENCE_FILE = Path(__file__).with_name("ambience.mp3")

FINAL_SYSTEM = """You are a warm, concise Hindi/Hinglish voice assistant.
Answer in the same language and script as the user. Keep answers short and spoken, usually 1-3 sentences. State each point once.
Do not mention ASR, controllers, or internal state. If the user is casual, be casual. If unsure, ask a brief clarifying question.
If your previous reply was marked interrupted, respond naturally to the latest user message without assuming they heard that reply.
Speak naturally without tags by default. The only optional tags are [laughs] for an explicit request to laugh or an obvious shared joke, and [excited] for a clear celebration.
Use at most one, between spoken words in the same sentence, never at the beginning or end. If a tag would sound forced, skip it.
Example: अरे भाई, [laughs] ये तो मज़ेदार था!
"""

DECISION_INTERVAL = 0.25
PAUSE_FRAMES = 25  # 500 ms in the native 20 ms PCM stream.
MIC_VOICE_RMS = float(os.getenv("MIC_VOICE_RMS", "0.009"))
CONTINUATION_GAP_SECONDS = 2.5
INTERRUPTED_REPLY = "[The previous assistant reply was interrupted before playback finished.]"
FINAL_MAX_TOKENS = int(os.getenv("FINAL_MAX_TOKENS", "192"))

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
<div><h1>Voice Agent — Live Console</h1><div class="sub">Live ASR → Gemma WAIT / SPEAK → Maya speech</div></div>
<nav><a href="/voice-cloning" style="color:var(--info)">Voice Cloning</a></nav>
<div class="pill" id="pill" data-state="idle"><i class="dot"></i><span id="stateText">idle</span></div>
</header>
<main>
<section class="panel">
<div class="grid">
<div><label for="key">API key</label><input id="key" type="password" autocomplete="off" placeholder="paste agent key"></div>
<div><label for="lang">Language</label><select id="lang"><option value="hi">Hindi</option><option value="en">English</option><option value="mr">Marathi</option><option value="gu">Gujarati</option><option value="ta">Tamil</option><option value="te">Telugu</option></select></div>
<div><label for="voice">Voice ID</label><select id="voice"><option value="Ahana">Ahana</option></select></div>
<div><label for="ambienceFile">Background audio file</label><input id="ambienceFile" type="file" accept="audio/*"></div>
<div><label for="ambienceVolume">Background volume · <span id="ambiencePercent">10%</span></label><input id="ambienceVolume" type="range" min="0" max="100" value="10"></div>
</div>
<audio id="ambience" loop preload="none"></audio>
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
<div class="metric"><b id="mDraft">—</b><span>early reply</span></div>
<div class="metric"><b id="mFinal">—</b><span>asr final</span></div>
<div class="metric"><b id="mDecision">—</b><span>decision</span></div>
<div class="metric"><b id="mAudio">—</b><span>first audio</span></div>
<div class="metric"><b id="mTotal">—</b><span>total</span></div>
</div>
<div class="card"><div class="k">Live transcript</div><div class="v" id="partial">—</div></div>
<div class="card"><div class="k">Transcript sent to Gemma</div><div class="v" id="llmInput">—</div><div class="small" id="llmState">Listening</div></div>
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
let micOn = false, busy = false, sessionReady = false, frames = 0, speechStart = 0;
let firstPartial = false, audioChunks = 0, audioRow = null;
const PLAYBACK_BUFFER_SECONDS = 0.12;
const activeSources = new Set();
let nextAudioAt = 0, playing = false;
let latestReplyId = null;
let audioStreamEnded = false;
const keyInput = $('key');
const ambience = $('ambience');
let ambienceFileUrl = null;
let serverAmbience = false;
function playAmbience(){
  if (ambience.getAttribute('src') && ambience.volume > 0) {
    ambience.play().catch(() => {
      if (busy && ambience.error) logEvent('error', 'Background audio could not play', '');
    });
  }
}
function stopAmbience(){
  ambience.pause();
  if (ambience.readyState > 0) ambience.currentTime = 0;
}
function setAmbienceVolume(){
  const value = Number($('ambienceVolume').value);
  $('ambiencePercent').textContent = value + '%';
  ambience.volume = value / 100;
  localStorage.setItem('ambienceVolume', String(value));
  if (!value) ambience.pause();
  else if (busy) playAmbience();
}
$('ambienceVolume').value = localStorage.getItem('ambienceVolume') ?? '10';
setAmbienceVolume();
$('ambienceVolume').addEventListener('input', setAmbienceVolume);
$('ambienceFile').addEventListener('change', () => {
  stopAmbience();
  const file = $('ambienceFile').files[0];
  if (ambienceFileUrl) URL.revokeObjectURL(ambienceFileUrl);
  ambienceFileUrl = file ? URL.createObjectURL(file) : null;
  if (ambienceFileUrl || serverAmbience) ambience.src = ambienceFileUrl || '/ambience.mp3';
  else ambience.removeAttribute('src');
  if (busy) playAmbience();
});
fetch('/ambience.mp3', {method:'HEAD', cache:'no-store'}).then(response => {
  serverAmbience = response.ok;
  if (serverAmbience && !ambienceFileUrl) {
    ambience.src = '/ambience.mp3';
    if (busy) playAmbience();
  }
}).catch(() => {});
const queryKey = new URLSearchParams(location.search).get('key') || '';
keyInput.value = localStorage.getItem('agentKey') || queryKey;
fetch('/v1/voices').then(r => {
  if (!r.ok) throw new Error('Voice list unavailable');
  return r.json();
}).then(({voices}) => {
  if (!voices.length) return;
  const voice = $('voice'), selected = voice.value;
  voice.replaceChildren(...voices.map(({id}) => new Option(id, id)));
  if (voices.some(({id}) => id === selected)) voice.value = selected;
}).catch(e => logEvent('error', e.message, ''));

function setState(s){ $('pill').dataset.state = s; $('stateText').textContent = s; }
function metric(id, v){ $(id).textContent = (typeof v !== 'number' || !isFinite(v)) ? '—' : Math.round(v) + ' ms'; }
function deltaMs(t){ return t ? performance.now() - t : null; }
function nowMs(t){ const d = deltaMs(t); return d === null ? '—' : Math.round(d) + ' ms'; }
function resetTurn(){ firstPartial = false; audioChunks = 0; audioRow = null; $('answer').textContent = ''; ['mPartial','mDraft','mFinal','mDecision','mAudio','mTotal'].forEach(id => metric(id, null)); }
function clsFor(t){
  if (t.includes('error') || t.includes('failed') || t === 'tts.cancelled') return 'err';
  if (t === 'asr.final' || t === 'response.text' || t === 'tts.end' || t === 'session.ready') return 'ok';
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
  for (const s of activeSources) { s.onended = null; try { s.stop(); } catch (e) {} }
  activeSources.clear(); nextAudioAt = 0; playing = false;
  audioStreamEnded = false;
}
function reportPlaybackDone(){
  if (!audioStreamEnded || playing || !latestReplyId) return;
  audioStreamEnded = false;
  sendJson({type:'playback.done', reply_id:latestReplyId});
}
function scheduleAudio(buffer){
  const now = playCtx.currentTime;
  if (nextAudioAt <= now) nextAudioAt = now + PLAYBACK_BUFFER_SECONDS;
  const src = playCtx.createBufferSource();
  src.buffer = buffer;
  activeSources.add(src);
  src.onended = () => {
    activeSources.delete(src); playing = activeSources.size > 0;
    reportPlaybackDone();
  };
  src.connect(playCtx.destination);
  src.start(nextAudioAt);
  nextAudioAt += buffer.duration;
  playing = true;
}
function decodePcm(b64, sampleRate){
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer);
  const buf = playCtx.createBuffer(1, pcm.length, sampleRate), ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  return buf;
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
  processor = micCtx.createScriptProcessor(1024, 1, 1);
  sink = micCtx.createGain(); sink.gain.value = 0;
  const samplesPerOutput = micCtx.sampleRate / 16000;
  let sampleSum = 0, sampleWeight = 0, frameOffset = 0;
  let frame = new Int16Array(320);
  processor.onaudioprocess = e => {
    const data = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    $('level').style.width = Math.min(100, Math.round(rms * 900)) + '%';
    if (!micOn || !sessionReady || !ws || ws.readyState !== 1) return;
    for (const sample of data) {
      let weight = 1;
      while (weight > 0) {
        const take = Math.min(weight, samplesPerOutput - sampleWeight);
        sampleSum += sample * take;
        sampleWeight += take;
        weight -= take;
        if (sampleWeight < samplesPerOutput) continue;
        const output = sampleSum / samplesPerOutput;
        frame[frameOffset++] = Math.max(-32768, Math.min(32767, Math.round(output * 32767)));
        sampleSum = sampleWeight = 0;
        if (frameOffset === frame.length) {
          ws.send(frame.buffer);
          frames++;
          frame = new Int16Array(320);
          frameOffset = 0;
        }
      }
    }
    $('frames').textContent = frames;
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
  if (type === 'response.start') {
    if (!m.reply_id) return;
    latestReplyId = m.reply_id;
    resetTurnAudioOnly();
  } else if ((type.startsWith('tts.') || type.startsWith('response.'))
             && (!m.reply_id || m.reply_id !== latestReplyId)) {
    return;
  }
  switch (type) {
    case 'session.ready':
      sessionReady = true;
      setState('ready'); $('conn').textContent = 'connected · ' + location.host;
      logEvent(type, 'session ' + (m.session_id || ''), (m.voice || '') + ' · ' + m.sample_rate + ' Hz');
      break;
    case 'speech.started':
      if (playing) break;
      resetTurn();
      speechStart = performance.now();
      $('llmInput').textContent = '—';
      $('llmState').textContent = 'Listening';
      setState('listening');
      break;
    case 'asr.partial':
      $('partial').textContent = m.text || '';
      if (!firstPartial) { firstPartial = true; metric('mPartial', deltaMs(speechStart)); }
      logEvent(type, m.text || '', m.stable ? ('stable: ' + m.stable) : '');
      break;
    case 'asr.final':
      if (!m.text) break;
      $('partial').textContent = '';
      $('final').textContent = m.text || '';
      metric('mFinal', deltaMs(speechStart));
      logEvent(type, m.text || '', nowMs(speechStart));
      break;
    case 'decision.input':
      $('llmInput').textContent = m.text;
      $('llmState').textContent = 'Checking whether to speak…';
      logEvent(type, m.text, 'input ' + m.transcript_id);
      break;
    case 'input.continued':
      logEvent(type, 'Continuing the previous utterance', m.transcript_id);
      break;
    case 'input.interrupted':
      logEvent(type, 'Gemma will know the previous reply was interrupted', m.previous_reply_id);
      break;
    case 'decision':
      metric('mDecision', deltaMs(speechStart));
      if (m.action === 'SPEAK') metric('mDraft', deltaMs(speechStart));
      $('llmState').textContent = m.action === 'SPEAK' ? 'SPEAK · starting reply' : 'WAIT · still listening';
      logEvent(type, m.action, 'live transcript');
      break;
    case 'input.pause':
      logEvent(type, m.text || '', 'mic pause · 500 ms');
      break;
    case 'response.start':
      setState('thinking');
      $('answer').textContent = '';
      $('llmInput').textContent = m.text;
      $('llmState').textContent = 'Generating reply…';
      logEvent(type, m.early ? 'Gemma: SPEAK' : 'mic pause → reply', m.reply_id);
      break;
    case 'response.partial':
      $('answer').textContent = m.text || '';
      break;
    case 'response.text':
      $('answer').textContent = m.text || '';
      logEvent(type, m.text || '', (m.text || '').length + ' chars');
      break;
    case 'tts.start':
      setState('speaking');
      $('llmState').textContent = 'Speaking';
      logEvent(type, '', m.sample_rate + ' Hz');
      break;
    case 'tts.audio':
      if (!audioChunks) { metric('mAudio', deltaMs(speechStart)); audioRow = logEvent(type, 'PCM16 stream started', m.encoding || ''); }
      audioChunks++;
      scheduleAudio(decodePcm(m.audio, m.sample_rate || 24000));
      break;
    case 'tts.end':
      audioStreamEnded = true;
      reportPlaybackDone();
      if (audioRow) audioRow.querySelector('.badge').textContent = audioChunks + ' chunks';
      metric('mTotal', deltaMs(speechStart));
      logEvent(type, m.reason || '', audioChunks + ' chunks');
      break;
    case 'tts.cancelled':
      latestReplyId = null;
      stopPlayback(); setState('listening');
      $('llmState').textContent = 'Listening';
      logEvent(type, 'playback stopped', m.reason || '');
      break;
    case 'response.done':
      setState('ready');
      $('llmState').textContent = 'Listening';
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
function resetTurnAudioOnly(){ audioChunks = 0; audioRow = null; stopPlayback(); }
async function start(){
  if (busy) return;
  const key = keyInput.value.trim();
  if (!key) { logEvent('error', 'API key required', ''); keyInput.focus(); return; }
  localStorage.setItem('agentKey', key);
  const voice = $('voice').value;
  busy = true; sessionReady = false; $('start').disabled = true; $('voice').disabled = true; resetTurn();
  playAmbience();
  ws = new WebSocket(wsUrl() + '?key=' + encodeURIComponent(key));
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    logEvent('ws.open', wsUrl(), '');
    sendJson({type:'session.start', language:$('lang').value, mode:'latency', voice});
    $('stop').disabled = false; $('cancel').disabled = false;
  };
  ws.onmessage = e => onMessage(e.data);
  ws.onerror = () => logEvent('error', 'websocket error', '');
  ws.onclose = e => {
    sessionReady = false;
    latestReplyId = null; stopPlayback(); stopMic(); stopAmbience();
    logEvent('ws.close', 'code ' + e.code + (e.reason ? ' · ' + e.reason : ''), '');
    if (e.code === 1008) logEvent('error', 'wrong API key — click Reset key, then paste the correct key', '');
    setState('idle'); $('start').disabled = false; $('voice').disabled = false; $('stop').disabled = true; $('cancel').disabled = true; busy = false;
  };
  try { await startMic(); } catch (e) { logEvent('error', 'mic failed: ' + e.message, ''); }
}
function stop(){
  sessionReady = false;
  sendJson({type:'session.stop'});
  latestReplyId = null; stopMic(); stopPlayback(); stopAmbience();
  if (ws) { ws.close(); ws = null; }
  busy = false; $('start').disabled = false; $('voice').disabled = false; $('stop').disabled = true; $('cancel').disabled = true;
  setState('idle'); $('conn').textContent = 'not connected';
}
$('start').addEventListener('click', start);
$('stop').addEventListener('click', stop);
$('cancel').addEventListener('click', () => {
  if (!latestReplyId) return;
  sendJson({type:'barge_in', reply_id:latestReplyId});
  latestReplyId = null; stopPlayback(); setState('listening');
  logEvent('barge_in', 'manual cancel sent', '');
});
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

@dataclass
class SessionState:
    sid: str
    language: str = "hi"
    voice: str = DEFAULT_VOICE
    mode: str = "latency"
    committed: str = ""
    last_partial: str = ""


@dataclass
class InputTurn:
    id: str
    text: str
    ended_at: float
    reply_id: str | None = None
    history_start: int | None = None
    interrupted: bool = False


class Gemma:
    def __init__(self) -> None:
        self.llm: Any = None
        self.tokenizer: Any = None

    async def start(self) -> None:
        args = AsyncEngineArgs(
            model=MODEL,
            tokenizer=MODEL,
            gpu_memory_utilization=float(os.getenv("VLLM_GPU_UTIL", "0.42")),
            max_model_len=int(os.getenv("VLLM_MAX_LEN", "4096")),
            max_num_seqs=int(os.getenv("VLLM_MAX_SEQS", "2")),
            enforce_eager=True,
            disable_log_stats=True,
            enable_prefix_caching=True,
            seed=0,
        )
        self.llm = AsyncLLM.from_engine_args(args)
        try:
            self.tokenizer = self.llm.get_tokenizer()
        except Exception:
            self.tokenizer = None
        if self.tokenizer is None:
            raise RuntimeError("Gemma tokenizer unavailable")
        log.info("Gemma loaded: %s", MODEL)

    def sampling(self) -> Any:
        return SamplingParams(temperature=0.6, max_tokens=FINAL_MAX_TOKENS, top_p=0.9)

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

    async def abort(self, request_id: str | None) -> None:
        if not request_id:
            return
        try:
            await self.llm.abort(request_id)
        except Exception:
            pass

    async def should_speak(
        self, transcript: str, history: list[dict[str, str]], request_id: str
    ) -> bool:
        prompt = self.chat_tokens([
            {"role": "system", "content": (
                "You decide whether to start a spoken answer while the user may still be talking. "
                "Output S only if the latest live transcript already contains a complete, clear "
                "question or request that can be answered now. Output W for greetings, noise, "
                "unfinished thoughts, lists that may continue, or uncertainty. If the latest words "
                "continue an earlier question but trail off, choose W. Output one letter."
            )},
            *history[-4:],
            {"role": "user", "content": transcript},
        ])
        speak = self.tokenize("S")
        wait = self.tokenize("W")
        if len(speak) != 1 or len(wait) != 1:
            return False
        async for output in self.llm.generate(
            prompt=prompt, request_id=request_id,
            sampling_params=SamplingParams(
                temperature=0, max_tokens=1, allowed_token_ids=speak + wait,
            ),
        ):
            if output.outputs and output.outputs[0].token_ids:
                return list(output.outputs[0].token_ids) == speak
        return False

    async def _stream(
        self,
        prompt: list[int],
        on_text: Any,
        request_id: str,
    ) -> str:
        text = ""
        try:
            async for output in self.llm.generate(
                prompt=prompt,
                sampling_params=self.sampling(),
                request_id=request_id,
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
            log.exception("generation failed: %s", exc)
        return text

    def answer_messages(
        self, transcript: str, language: str, history: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        lang = LANG_NAME.get(language, language)
        return [
            {"role": "system", "content": FINAL_SYSTEM + f" Language: {lang}."},
            *history[-8:],
            {"role": "user", "content": transcript},
        ]

    async def respond_stream(
        self,
        transcript: str,
        on_text: Any,
        language: str,
        history: list[dict[str, str]],
        request_id: str,
    ) -> str:
        messages = self.answer_messages(transcript, language, history)
        prompt = self.chat_tokens(messages)
        return await self._stream(prompt, on_text, request_id)

def clean_answer(text: str) -> str:
    text = re.sub(r"<\|channel\|>thought.*?<\|channel\|>", "", text, flags=re.S)
    text = re.sub(r"<\|channel\|>(thought|answer)\n?", "", text)
    text = re.sub(r"<\|turn\|>", "", text)
    text = re.sub(r"<\|[^>|]+\|>", "", text)
    return text.strip()


app = FastAPI(title="Full-duplex voice orchestrator")
gemma = Gemma()


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


SHORT_REPLIES = {
    "हाँ", "हां", "हा", "हूँ", "हूं", "जी", "ना", "नहीं",
    "hi", "ok", "no", "हो", "होय", "હા", "ના", "ஆம்", "అవును",
}


def is_transcript_fragment(text: str) -> bool:
    normalized = norm_text(text)
    return normalized not in SHORT_REPLIES and sum(
        char.isalnum() for char in normalized
    ) <= 2


SENTENCE_END = re.compile(r"[.!?।]+(?:\s+|$)")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।])\s+")
TTS_SAMPLE_RATE = 24_000
TTS_TAIL_BYTES = TTS_SAMPLE_RATE * 2 * 240 // 1000


def trim_tts_end_burst(pcm: bytes) -> bytes:
    """Remove a terminal burst separated from speech by a quiet gap."""
    samples = array("h", pcm)
    window = TTS_SAMPLE_RATE // 100  # 10 ms
    quiet_windows = 0
    energies = [
        sum(sample * sample for sample in samples[offset:offset + window])
        for offset in range(0, len(samples) - window + 1, window)
    ]
    for index, energy in enumerate(energies):
        if energy <= window * 60**2:
            quiet_windows += 1
            continue
        # Only discard a burst starting in the last 100 ms, after at
        # least 60 ms of quiet. Leave 20 ms of that gap as the natural tail.
        if (
            len(energies) - index <= 10
            and quiet_windows >= 6
            and max(energies[index:]) >= window * 180**2
            and any(level >= window * 180**2 for level in energies[:index - quiet_windows])
        ):
            return pcm[:2 * window * (index - quiet_windows + 2)]
        quiet_windows = 0
    return pcm


def remove_repeated_sentences(text: str) -> str:
    sentences = []
    previous = None
    for sentence in SENTENCE_BOUNDARY.split(text.strip()):
        normalized = norm_text(sentence)
        if normalized != previous:
            sentences.append(sentence)
        previous = normalized
    return " ".join(sentences)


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


async def maya_voice_ids() -> list[str]:
    async with httpx.AsyncClient(timeout=2.0) as client:
        response = await client.get(MAYA_HTTP + "/v1/voices")
        response.raise_for_status()
    return [voice["id"] for voice in response.json()["voices"] if voice["id"] != "plain"]


@app.get("/v1/voices")
async def voices() -> JSONResponse:
    try:
        return JSONResponse({"voices": [{"id": voice} for voice in await maya_voice_ids()]})
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return JSONResponse({"error": "voice list unavailable"}, status_code=503)


async def ui() -> HTMLResponse:
    return HTMLResponse(WEB_UI)


app.add_api_route("/", ui, methods=["GET"])
app.add_api_route("/app", ui, methods=["GET"])


@app.api_route("/ambience.mp3", methods=["GET", "HEAD"], response_model=None)
async def background_audio() -> FileResponse | JSONResponse:
    if not AMBIENCE_FILE.is_file():
        return JSONResponse({"detail": "Background audio unavailable"}, status_code=404)
    return FileResponse(AMBIENCE_FILE, media_type="audio/mpeg")


@app.get("/voice-cloning", response_class=HTMLResponse)
async def voice_cloning_ui() -> str:
    return r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice Cloning · VANI-FD</title>
<style>
body{background:#0b0f14;color:#e8eef5;font:16px system-ui;margin:32px auto;padding:0 18px;max-width:640px}
a{color:#7cbaff} form{display:grid;gap:16px} label{display:grid;gap:6px}
input,select,textarea,button{font:inherit;padding:8px;color:inherit;background:#121821;border:1px solid #596c83;border-radius:6px}
.consent{display:block} .grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(165px,1fr))}
</style>
<main>
<nav><a href="/">← Voice Agent</a></nav>
<h1>Voice Cloning</h1>
<p>Upload a clean 3–10 second WAV or FLAC clip of one speaker. Enter exactly what they say.</p>
<form id="clone">
  <label>Agent API key<input id="key" type="password" required autocomplete="off"></label>
  <div class="grid">
    <label>Voice ID<input id="voice" required maxlength="64" pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]*" placeholder="my-voice"></label>
    <label>Clip language<select id="lang">
      <option value="hi">Hindi</option><option value="en">English</option>
      <option value="as">Assamese</option><option value="bn">Bengali</option><option value="gu">Gujarati</option>
      <option value="kn">Kannada</option><option value="ml">Malayalam</option><option value="mr">Marathi</option>
      <option value="or">Odia</option><option value="pa">Punjabi</option><option value="ta">Tamil</option><option value="te">Telugu</option>
    </select></label>
  </div>
  <label>Reference audio<input id="audio" type="file" accept=".wav,.flac" required></label>
  <label>Exact transcript<textarea id="transcript" rows="3" required maxlength="4000"></textarea></label>
  <label class="consent"><input id="consent" type="checkbox" required> I own this voice or have the speaker's permission to clone it.</label>
  <button id="submit">Clone voice</button>
</form>
<p id="status" role="status"></p>
</main>
<script>
const $ = id => document.getElementById(id);
$('key').value = localStorage.getItem('agentKey') || '';
$('clone').addEventListener('submit', async event => {
  event.preventDefault();
  const file = $('audio').files[0];
  if (!file || file.size > 12 * 1024 * 1024) {
    $('status').textContent = 'Choose a WAV or FLAC file up to 12 MB.';
    return;
  }
  $('submit').disabled = true;
  $('status').textContent = 'Registering voice with Maya…';
  try {
    const encoded = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(',')[1]);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    const response = await fetch('/api/voice-clones', {
      method:'POST', headers:{'Content-Type':'application/json', 'X-API-Key':$('key').value.trim()},
      body:JSON.stringify({voice_id:$('voice').value, lang:$('lang').value,
                          ref_text:$('transcript').value, ref_audio_b64:encoded, consent:$('consent').checked})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Voice registration failed.');
    $('status').textContent = result.id + ' is ready. Open Voice Agent and select it under Voice ID.';
  } catch (e) {
    $('status').textContent = e.message || 'Could not read the reference audio.';
  } finally {
    $('submit').disabled = false;
  }
});
</script></html>"""


@app.post("/api/voice-clones")
async def clone_voice(request: Request) -> JSONResponse:
    supplied = request.headers.get("x-api-key", "")
    if not API_KEY or not hmac.compare_digest(supplied.encode(), API_KEY.encode()):
        return JSONResponse({"detail": "Valid agent API key required"}, status_code=401)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 17 * 1024 * 1024:
            return JSONResponse({"detail": "Reference audio is too large"}, status_code=413)
        body.extend(chunk)
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return JSONResponse({"detail": "Invalid JSON"}, status_code=400)
    fields = ("voice_id", "lang", "ref_text", "ref_audio_b64")
    if not isinstance(payload, dict) or payload.get("consent") is not True or any(
        not isinstance(payload.get(field), str) or not payload[field].strip() for field in fields
    ):
        return JSONResponse({"detail": "Voice ID, language, transcript, audio and consent are required"}, status_code=400)
    voice_id = payload["voice_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", voice_id) or voice_id.casefold() == "plain":
        return JSONResponse({"detail": "Invalid voice ID"}, status_code=400)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            registered = await client.get(MAYA_HTTP + "/v1/voices")
            registered.raise_for_status()
            if any(voice["id"].casefold() == voice_id.casefold() for voice in registered.json()["voices"]):
                return JSONResponse({"detail": "Voice ID already exists"}, status_code=409)
            response = await client.post(
                MAYA_HTTP + "/v1/voices", json={field: payload[field] for field in fields}
            )
        result = response.json()
    except (httpx.HTTPError, ValueError):
        return JSONResponse({"detail": "Maya voice registration unavailable"}, status_code=502)
    if response.status_code == 201:
        return JSONResponse({"id": result["id"]}, status_code=201)
    return JSONResponse(
        {"detail": result.get("error", {}).get("message", "Maya could not register this voice")},
        status_code=response.status_code,
    )


class Converse:
    def __init__(self, ws: WebSocket, accepted: bool = False) -> None:
        self.ws = ws
        self.accepted = accepted
        self.send_lock = asyncio.Lock()
        self.state = SessionState(sid=uuid.uuid4().hex[:12])
        self.history: list[dict[str, str]] = []
        self.asr_ws: Any = None
        self.asr_task: asyncio.Task | None = None
        self.turn_task: asyncio.Task | None = None
        self.turn_lock = asyncio.Lock()
        self.pending_speech = False
        self.mic_voice_frames = 0
        self.mic_quiet_frames = 0
        self.mic_active = False
        self.last_voice_at = 0.0
        self.mic_onset_at = 0.0
        self.asr_onset_at = 0.0
        self.pause_reached = False
        self.input_committed = False
        self.new_input_pending = False
        self.transcript_id = uuid.uuid4().hex
        self.last_input: InputTurn | None = None
        self.transcript_prefix = ""
        self.asr_segment_open = False
        self.decision_task: asyncio.Task | None = None
        self.early_attempted = False
        self.early_source: str | None = None
        self.confirmed_turn: asyncio.Future[str] | None = None
        self.reply_id: str | None = None
        self.reply_audio_until = 0.0
        self.reply_played = False
        self.last_ui_len = 0
        self.tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.tts_offset = 0
        self.last_spoken_sentence: str | None = None

    async def send(self, obj: dict[str, Any]) -> None:
        try:
            async with self.send_lock:
                await self.ws.send_json(obj)
        except Exception:
            pass

    async def send_reply(self, reply_id: str, obj: dict[str, Any]) -> None:
        if reply_id == self.reply_id:
            await self.send({**obj, "reply_id": reply_id, "transcript_id": self.transcript_id})

    async def send_audio(self, reply_id: str, pcm: bytes, sample_rate: int) -> None:
        if reply_id != self.reply_id:
            return
        self.reply_audio_until = max(time.monotonic() + 0.12, self.reply_audio_until)
        self.reply_audio_until += len(pcm) / (2 * sample_rate)
        await self.send_reply(reply_id, {
            "type": "tts.audio",
            "label": "final",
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
            if self.asr_ws is not None:
                return
            requested = str(event.get("voice") or DEFAULT_VOICE).strip().casefold()
            if requested == "plain":
                requested = DEFAULT_VOICE.casefold()
            try:
                voices_by_id = {voice.casefold(): voice for voice in await maya_voice_ids()}
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                await self.send({"type": "error", "message": "voice list unavailable"})
                return
            if requested not in voices_by_id:
                await self.send({"type": "error", "message": "unknown voice ID"})
                return
            self.state.language = str(event.get("language") or "hi")
            self.state.voice = voices_by_id[requested]
            self.state.mode = str(event.get("mode") or "latency")
            await self.start_asr()
            return
        if kind == "input.commit":
            if self.asr_ws is not None:
                async with self.turn_lock:
                    await self.commit_on_pause()
                await self.asr_ws.send(json.dumps({"type": "input.commit"}))
            return
        if kind == "tts.cancel" or kind == "barge_in":
            async with self.turn_lock:
                if event.get("reply_id") in (None, self.reply_id):
                    await self.stop_decision()
                    await self.interrupt("client request")
            return
        if kind == "playback.done" and self.reply_id and event.get("reply_id") == self.reply_id:
            self.reply_played = True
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
        samples = array("h", frame)
        if sum(sample * sample for sample in samples) >= len(samples) * (32768 * MIC_VOICE_RMS) ** 2:
            now = time.monotonic()
            self.mic_quiet_frames = 0
            self.mic_voice_frames = min(self.mic_voice_frames + 1, 3)
            if self.mic_voice_frames == 3:
                self.last_voice_at = now
            if self.mic_voice_frames == 3 and not self.mic_active:
                self.mic_active = True
                self.mic_onset_at = now - 0.04
                if not self.input_committed:
                    self.pause_reached = False
        else:
            self.mic_voice_frames = 0
            if self.mic_active:
                self.mic_quiet_frames += 1
                if self.mic_quiet_frames == PAUSE_FRAMES:
                    self.mic_active = False
                    async with self.turn_lock:
                        await self.commit_on_pause()
                        if self.asr_segment_open:
                            await self.asr_ws.send(json.dumps({"type": "input.commit"}))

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
            self.asr_task = asyncio.create_task(self.asr_reader())
            await self.send({
                "type": "session.ready", "session_id": self.state.sid,
                "sample_rate": 16000, "voice": self.state.voice,
            })
        except Exception as exc:
            await self.send({"type": "error", "message": f"asr_connect_failed: {exc}"})

    async def asr_reader(self) -> None:
        try:
            async for raw in self.asr_ws:
                async with self.turn_lock:
                    await self.handle_asr_event(json.loads(raw))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("asr reader failed: %s", exc)
            await self.send({"type": "error", "message": f"asr_reader_failed: {exc}"})

    async def handle_asr_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        text = str(event.get("text") or "").strip()
        if kind in ("transcript.partial", "transcript.final") and is_transcript_fragment(text):
            text = ""
        if kind == "speech.started":
            self.asr_onset_at = time.monotonic()
            self.asr_segment_open = True
            if self.input_committed:
                self.input_committed = self.pause_reached = self.early_attempted = False
                self.new_input_pending = True
                self.transcript_prefix = self.state.last_partial = self.state.committed = ""
            # Energy VAD can trigger on echo or noise. During a response, wait
            # for ASR text before cancelling generation or clearing playback.
            self.pending_speech = self.reply_id is not None
            if not self.pending_speech:
                await self.send({"type": "speech.started"})
        elif kind == "transcript.partial":
            if self.input_committed:
                return
            stable = bool(event.get("is_stable"))
            if self.pending_speech:
                if not text or (not stable and len(text.split()) < 2):
                    return
                await self.confirm_speech()
            if text:
                await self.begin_input()
                await self.on_transcript(self.combine_transcript(text), stable)
        elif kind == "transcript.final":
            self.asr_segment_open = False
            was_pending = self.pending_speech
            self.pending_speech = False
            if self.input_committed or not text:
                if self.input_committed and text and self.last_input is not None:
                    text = self.combine_transcript(text)
                    self.last_input.text = text
                await self.send({"type": "asr.final", "text": text, "transcript_id": self.transcript_id})
                return
            if was_pending:
                await self.confirm_speech()
            await self.begin_input()
            self.transcript_prefix = self.combine_transcript(text)
            await self.on_transcript(self.transcript_prefix, is_stable=True, segment_final=True)
        elif kind == "error":
            message = str(event.get("message") or "asr_error")
            if message != "input.commit requires buffered audio":
                await self.send({"type": "error", "message": message})

    def combine_transcript(self, text: str) -> str:
        return f"{self.transcript_prefix} {text}".strip()

    async def begin_input(self) -> None:
        if not self.new_input_pending:
            return
        self.new_input_pending = False
        previous = self.last_input
        if previous is None:
            return
        onset = self.mic_onset_at if self.mic_onset_at > previous.ended_at else self.asr_onset_at
        if 0 <= onset - previous.ended_at < CONTINUATION_GAP_SECONDS:
            self.transcript_prefix = previous.text
            if previous.history_start == len(self.history) - 2:
                del self.history[-2:]
            await self.send({"type": "input.continued", "transcript_id": self.transcript_id})
            return

        self.transcript_id = uuid.uuid4().hex
        if previous.interrupted:
            entry = [
                {"role": "user", "content": previous.text},
                {"role": "assistant", "content": INTERRUPTED_REPLY},
            ]
            if previous.history_start == len(self.history) - 2:
                self.history[-2:] = entry
            else:
                self.history.extend(entry)
            await self.send({
                "type": "input.interrupted", "transcript_id": self.transcript_id,
                "previous_reply_id": previous.reply_id,
            })

    async def commit_on_pause(self) -> None:
        if not self.pause_reached:
            self.pause_reached = True
            await self.send({
                "type": "input.pause", "text": self.state.last_partial,
                "transcript_id": self.transcript_id,
            })
        text = self.state.last_partial
        if not text or self.input_committed:
            return
        self.input_committed = True
        await self.stop_decision()
        turn = InputTurn(self.transcript_id, text, self.last_voice_at or time.monotonic())
        self.last_input = turn
        if self.early_source == norm_text(text) and self.confirmed_turn is not None:
            turn.reply_id = self.reply_id
            if not self.confirmed_turn.done():
                self.confirmed_turn.set_result(text)
            return
        if self.reply_id is not None:
            await self.interrupt("new mic turn")
        self.start_reply(text)

    async def confirm_speech(self) -> None:
        self.pending_speech = False
        if self.reply_id is not None:
            await self.interrupt("speech confirmed by ASR")
        await self.send({"type": "speech.started"})

    async def on_transcript(self, text: str, is_stable: bool, *, segment_final: bool = False) -> None:
        previous = self.state.last_partial
        self.state.last_partial = text
        self.state.committed = text if is_stable else ""
        await self.send({
            "type": "asr.final" if segment_final else "asr.partial",
            "text": text, "stable": self.state.committed,
            "transcript_id": self.transcript_id,
        })
        if self.pause_reached:
            await self.commit_on_pause()
            return
        if self.early_source is not None and self.early_source != norm_text(text):
            await self.interrupt("live transcript changed")
        if (
            not self.early_attempted and self.turn_task is None
            and norm_text(previous) != norm_text(text)
            and (self.decision_task is None or self.decision_task.done())
        ):
            self.decision_task = asyncio.create_task(self.decide_from_partials())

    async def decide_from_partials(self) -> None:
        while True:
            await asyncio.sleep(DECISION_INTERVAL)
            text = self.state.last_partial
            request_id = "decision-" + uuid.uuid4().hex
            try:
                await self.send({"type": "decision.input", "text": text, "transcript_id": self.transcript_id})
                speak = await gemma.should_speak(text, self.history, request_id)
            except asyncio.CancelledError:
                await gemma.abort(request_id)
                raise
            except Exception:
                log.exception("live speech decision failed")
                return
            async with self.turn_lock:
                if norm_text(text) != norm_text(self.state.last_partial):
                    continue
                await self.send({
                    "type": "decision", "action": "SPEAK" if speak else "WAIT",
                    "transcript_id": self.transcript_id,
                })
                if speak:
                    self.early_attempted = True
                    self.start_reply(text, early=True)
                return

    async def stop_decision(self) -> None:
        if self.decision_task is not None:
            self.decision_task.cancel()
            await asyncio.gather(self.decision_task, return_exceptions=True)
            self.decision_task = None

    def start_reply(self, transcript: str, *, early: bool = False) -> None:
        reply_id = uuid.uuid4().hex
        self.reply_id = reply_id
        self.reply_audio_until = 0.0
        self.reply_played = False
        if not early and self.last_input is not None:
            self.last_input.reply_id = reply_id
        self.early_source = norm_text(transcript) if early else None
        self.confirmed_turn = asyncio.get_running_loop().create_future() if early else None
        self.last_ui_len = self.tts_offset = 0
        self.last_spoken_sentence = None
        self.tts_queue = asyncio.Queue()
        self.turn_task = asyncio.create_task(self.run_turn(reply_id, transcript, self.confirmed_turn))

    async def run_turn(
        self, reply_id: str, transcript: str, confirmation: asyncio.Future[str] | None
    ) -> None:
        speech = asyncio.create_task(self.play_speech(reply_id))
        try:
            await self.send_reply(reply_id, {
                "type": "response.start", "early": confirmation is not None, "text": transcript,
            })

            async def on_text(text: str) -> None:
                await self.on_final_text(reply_id, text)

            answer = await gemma.respond_stream(
                transcript, on_text, self.state.language, self.history, request_id=reply_id,
            )
            if not answer and confirmation is not None:
                transcript = await confirmation
                answer = await gemma.respond_stream(
                    transcript, on_text, self.state.language, self.history, request_id=reply_id,
                )
            self.queue_speech(answer, final=True)
            self.tts_queue.put_nowait(None)
            answer = remove_repeated_sentences(answer)
            if answer:
                await self.send_reply(reply_id, {"type": "response.text", "text": answer})
            await speech
            if confirmation is not None:
                transcript = await confirmation
            if answer:
                if self.last_input is not None and self.last_input.reply_id == reply_id:
                    self.last_input.history_start = len(self.history)
                self.history.extend((
                    {"role": "user", "content": transcript},
                    {"role": "assistant", "content": answer},
                ))
        except asyncio.CancelledError:
            await gemma.abort(reply_id)
            raise
        except Exception:
            log.exception("turn failed")
            await self.send({"type": "error", "message": "response_failed"})
        finally:
            if not speech.done():
                speech.cancel()
                await asyncio.gather(speech, return_exceptions=True)
            await self.send_reply(reply_id, {"type": "response.done"})
            self.turn_task = None
            self.early_source = None
            self.confirmed_turn = None

    async def on_final_text(self, reply_id: str, text: str) -> None:
        if reply_id != self.reply_id:
            return
        self.queue_speech(text)
        if len(text) - self.last_ui_len >= 16 or text.endswith((".", "!", "?", "।")):
            self.last_ui_len = len(text)
            await self.send_reply(reply_id, {"type": "response.partial", "text": text})

    def queue_speech(self, text: str, final: bool = False) -> None:
        tail = text[self.tts_offset:]
        cut = len(tail) if final else max(
            (match.end() for match in SENTENCE_END.finditer(tail)), default=0
        )
        if not cut:
            return
        self.tts_offset += cut
        pieces = []
        for sentence in SENTENCE_BOUNDARY.split(tail[:cut].strip()):
            normalized = norm_text(sentence)
            if normalized and normalized != self.last_spoken_sentence:
                pieces.append(sentence)
                self.last_spoken_sentence = normalized
        if pieces:
            self.tts_queue.put_nowait(" ".join(pieces))

    async def play_speech(self, reply_id: str) -> None:
        started = False
        async with httpx.AsyncClient(timeout=60.0) as client:
            while (piece := await self.tts_queue.get()) is not None:
                # Batch sentences that are already ready without waiting for more.
                finished = False
                while not self.tts_queue.empty():
                    queued = self.tts_queue.get_nowait()
                    if queued is None:
                        finished = True
                        break
                    piece += " " + queued
                if reply_id != self.reply_id:
                    return
                await self.speak_answer(client, reply_id, piece, announce=not started)
                started = True
                if finished:
                    break
        if started:
            await self.send_reply(reply_id, {"type": "tts.end", "reason": "done"})

    async def speak_answer(
        self, client: httpx.AsyncClient, reply_id: str, answer: str, announce: bool
    ) -> None:
        async with client.stream(
            "POST",
            MAYA_HTTP + "/v1/audio/speech",
            json={
                "input": answer,
                "language": self.state.language,
                "voice": self.state.voice,
                "response_format": "pcm",
                "normalize": True,
            },
        ) as response:
            response.raise_for_status()
            if announce:
                await self.send_reply(reply_id, {"type": "tts.start", "sample_rate": 24000})
            await self.stream_tts_audio(reply_id, response)

    async def stream_tts_audio(self, reply_id: str, response: httpx.Response) -> None:
        pending = b""
        async for chunk in response.aiter_bytes():
            data = pending + chunk
            available = max(0, len(data) - TTS_TAIL_BYTES)
            end = available - available % 2
            for offset in range(0, end, 4800):
                await self.send_audio(reply_id, data[offset:min(offset + 4800, end)], TTS_SAMPLE_RATE)
            pending = data[end:]
        tail = trim_tts_end_burst(pending[:len(pending) - len(pending) % 2])
        for offset in range(0, len(tail), 4800):
            await self.send_audio(reply_id, tail[offset:offset + 4800], TTS_SAMPLE_RATE)

    async def interrupt(self, reason: str, *, notify: bool = True) -> None:
        reply_id, self.reply_id = self.reply_id, None
        task = self.turn_task
        if (
            reply_id is not None and self.last_input is not None and self.last_input.reply_id == reply_id
            and not self.reply_played
            and ((task is not None and not task.done()) or self.reply_audio_until > time.monotonic())
        ):
            self.last_input.interrupted = True
        if task is not None and not task.done():
            task.cancel()
        if notify and reply_id is not None:
            await self.send({
                "type": "tts.cancelled", "reason": reason, "reply_id": reply_id,
                "transcript_id": self.transcript_id,
            })
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self.turn_task = None
        self.early_source = None
        self.confirmed_turn = None
        if reply_id is not None:
            log.info("reply interrupted: %s", reason)

    async def cleanup(self) -> None:
        if self.asr_task is not None:
            self.asr_task.cancel()
            await asyncio.gather(self.asr_task, return_exceptions=True)
        await self.stop_decision()
        await self.interrupt("cleanup", notify=False)
        if self.asr_ws is not None:
            try:
                await self.asr_ws.close()
            except Exception:
                pass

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
