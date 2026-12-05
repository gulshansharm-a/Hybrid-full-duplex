# Duplex audio frontend

Start with **Browser (AEC3 fallback)**. If the agent still hears itself through speakers, stop the session, select **Reference AEC3**, and reconnect. Browser mode requests native AEC and noise suppression with automatic gain disabled. Reference mode disables browser processing and runs WebRTC AEC3 followed by one denoiser (RNNoise if installed, otherwise WebRTC NS). Browser/OS audio settings may affect capture performance. Nearby human voices and TV dialogue can still resemble the intended speaker; denoising is not speaker identification.

The 48 kHz AudioWorklet taps the actual speaker mix (Maya PCM plus the app's post-volume ambience), not the network arrival time or the TTS text. It sends contiguous 20 ms frames with two PCM channels, a render-clock sample counter, and a device latency hint. The origin keeps its own 300 ms render history, resets on stream discontinuity, estimates the acoustic delay and feeds AEC3 in 10 ms blocks. Both modes send continuous cleaned 16 kHz PCM to Silero. High-confidence echo cannot open the endpoint. Independent near-end speech during playback uses the normal VAD threshold, so overlapping speech can reach ASR and the controller. No playback-based capture mute is used.

## Provisioning and tuning

- Run `bash bootstrap.sh` to provision the pinned Silero model; on an existing installation, run `cd indicconformer-realtime-asr` and `.venv/bin/python -m scripts.download_vad_model --output-dir ../models/silero`.
- For fallback on Linux, install a C/C++ toolchain, Meson, Ninja, pkg-config, and Abseil headers (`libabsl-dev` on Debian/Ubuntu). Run `bash build_audio_apm.sh`. For RNNoise also install Autoconf, Automake and Libtool and run `WITH_RNNOISE=1 bash build_audio_apm.sh`. Libraries install under the ignored `models/audio-dsp/` directory. `VANI_APM_LIB` and `VANI_RNNOISE_LIB` override library paths; an empty `VANI_RNNOISE_LIB` selects WebRTC NS.
- `VANI_PLAYBACK_VAD_THRESHOLD` (default `0.65`) is the extra Silero score floor while render is present without confirmed double-talk. `VANI_PLAYBACK_MIC_RMS` (default `0.014`) tunes the orchestrator's pause tracking in the same condition. Normal levels return during double-talk. Lower the playback thresholds if quiet speech is missed; raise them incrementally if residual echo is still transcribed.
- `VANI_AUDIO_DEBUG=1` enables server and browser diagnostics: echo-only and overlap counts, delay estimate, RMS, correlation and peak DSP time. These contain no audio or transcript. DSP time excludes the 20 ms frame accumulation, device I/O, network, and inference.

## Verification

From the project root run `venvs/orchestrator/bin/python -m unittest test_audio_frontend test_turn_controller`; in the ASR checkout run `pytest -q tests/websocket`. With all services running, set `AGENT_API_KEY` and run `venvs/orchestrator/bin/python test_live_duplex_audio.py` to exercise delayed Maya playback plus synthetic room noise, then add a second Hindi voice over the same render. Set `VANI_WS` to test through the deployed tunnel.

On a real device, test each mode with speakers: let a reply finish without talking, then overlap a reply with a clear new request or “रुको”, and repeat with the app ambience and with external room noise. Check that echo-only playback does not produce a new transcript/action, the user remains intelligible during overlap, and the frame counter advances throughout playback. Measure browser-to-first-audio latency separately from the DSP metric.
