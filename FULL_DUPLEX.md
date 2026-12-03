# VANI-FD: full-duplex progress and Moshi roadmap

VANI-FD keeps the microphone open while the assistant generates and plays speech. It can start a reply from a live transcript before ASR emits a final, and it can stop a stale reply when the user continues or interrupts. The current system is a streaming cascade: **IndicConformer ASR → Gemma on vLLM → Maya 2 Native → browser playback**. The browser and orchestrator coordinate overlap; Gemma itself receives text snapshots, not continuous audio.

## What we built

| Area | Current behavior |
| --- | --- |
| Live ASR | The browser sends 20 ms, 16 kHz PCM frames while playback continues. Browser echo cancellation is requested. Empty transcripts and most one- or two-letter fragments are filtered, with exceptions for useful short replies. Revised partials can replace earlier hypotheses instead of locking in a prefix by length. |
| Overlapping generation | Gemma gets snapshots of the latest usable partial and decides `WAIT` or `SPEAK`. A short interval coalesces updates. `SPEAK` can start audible output while the ASR segment is still open. |
| Independent pause handling | The orchestrator detects 500 ms of mic silence and starts a reply using the latest usable transcript. An ASR `final` does not independently trigger a second answer. When a matching early reply is already running, the orchestrator keeps it. |
| Interruptions | Confirmed new speech invalidates the old `reply_id`, cancels the model/TTS task, and clears scheduled browser audio. The browser ignores late chunks for older replies. Raw ASR speech onset alone does not hard-cancel the assistant. |
| Conversation repair | Speech that resumes within 2.5 seconds can continue the same `transcript_id`. The previous and current text are combined and the new reply gets its own ID. After a longer gap, a reply interrupted before playback finished is represented as interrupted in Gemma's context. The current user transcript is supplied once per generation. |
| Streaming playback | Complete sentences or ready sentence groups go to Maya as they become available. Browser PCM chunks are scheduled ahead with a 120 ms start/rebuffer window. A bounded 240 ms tail filter removes detected noise bursts separated from speech by a quiet gap. |
| Visibility and controls | The UI shows the text sent to Gemma, `WAIT`/`SPEAK`, generation/playback state and reply correlation. Voice ID stays fixed during a session. A separate cloning page registers voices with Maya, and uploaded `ambience.mp3` can loop at an independent browser volume. Clones are in memory in Maya's current deployment. |

The deployment was smoke-tested with streamed Hindi audio through ASR, Gemma and Maya. A controlled test kept the ASR segment open and verified that an early reply could emit PCM before ASR final. A two-utterance test verified that a short-gap continuation kept its transcript ID, replaced the reply ID and stopped the old audio. These are behavior checks, not broad latency or recognition benchmarks.

## What Moshi does differently

Moshi is a **joint speech–text dialogue model**. It receives the user's streaming audio tokens and predicts its own audio tokens on the same timeline. It also predicts text aligned to **its own** speech, called *Inner Monologue*. That text is not a user transcript handed off by a separate ASR service.

Mimi encodes 24 kHz audio into frames every 80 ms. Moshi's Temporal Transformer models the two audio streams over time. Its smaller Depth Transformer models the codebooks within each time step. Listening and speaking are represented together, including silence and overlap, so typical output does not need an external STT final, a separate `WAIT`/`SPEAK` request, or a sentence-sized TTS request. The project reports an architectural latency of 160 ms and practical overall latency as low as 200 ms on an L4; those are Moshi's reported figures, not measurements for VANI-FD or a public tunnel.

Sources: [Kyutai Moshi architecture](https://github.com/kyutai-labs/moshi#model-architecture), [Moshi paper](https://arxiv.org/abs/2410.00037).

## Improvement order

1. **Make overlap responsive.** Detect likely user voice locally during agent playback and briefly lower assistant volume without muting the mic. Keep hard cancel behind confirmation; restore volume on false triggers. Compare speaker and headset tests with ambience on and off. Measure mic onset → volume duck → confirmed cancel, alongside false cuts and first-word capture.
2. **Make turn decisions aware of timing.** Pass speech activity, pause duration, speech resume and recent transcript changes alongside text. Coalesce pending revisions into the latest snapshot and keep at most one decision in flight. Evaluate a causal turn detector trained on Hindi/Hinglish hesitations, completions and interruptions against the current 500 ms fallback.
3. **Keep track of what actually played.** Associate generated sentence boundaries with browser playback progress. On interruption, carry only completed spoken material plus an interruption marker into the next response. Measure gaps at Maya synthesis boundaries separately from network rebuffering; a persistent WebSocket with independent synthesis requests alone does not guarantee continuous prosody.
4. **Prototype a joint speech stack separately.** Evaluate a Moshi-style checkpoint with persistent state, simultaneous audio streams and aligned auxiliary text. Benchmark Hindi/Hinglish and voice fit before replacing the cascade. If language or overlap quality is insufficient, adaptation needs suitable conversational audio with natural timing and overlaps, plus a held-out evaluation set. Retain the current stack as a comparison baseline.

For each experiment, record first audible response after the user stops, time to yield on real interruptions, false interruptions, clipped words and listening judgments on multi-turn Hindi/Hinglish conversations. A fast single question–answer demo does not establish natural turn-taking.
