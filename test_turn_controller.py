import asyncio
import json
import time
import unittest
from unittest.mock import AsyncMock, patch

import main


class TurnControllerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ws = AsyncMock()
        self.session = main.Converse(self.ws)
        self.start_reply = unittest.mock.Mock()
        self.session.start_reply = self.start_reply
        interval = patch.object(main, "DECISION_MIN_INTERVAL_SECONDS", 0.0)
        interval.start()
        self.addCleanup(interval.stop)
        self.addAsyncCleanup(self.session.cleanup)

    async def asr(self, kind, text="", *, stable=True):
        async with self.session.turn_lock:
            await self.session.handle_asr_event({"type": kind, "text": text, "is_stable": stable})

    async def settle(self):
        while (task := self.session.decision_task) is not None and not task.done():
            await asyncio.wait_for(task, 1)

    def playing(self):
        self.session.reply_id = "old-reply"
        self.session.reply_audio_until = time.monotonic() + 30

    def test_all_six_actions_have_explicit_availability(self):
        base = {"assistant_active": False, "user_speaking": True, "can_acknowledge": True, "interjected": False}
        codes = main.Gemma.available_codes
        self.assertEqual(codes(base), "WRAI")
        self.assertEqual(codes({**base, "assistant_active": True}), "WKS")
        self.assertEqual(codes({**base, "user_speaking": False}), "WR")
        self.assertEqual(codes({**base, "can_acknowledge": False}), "WRI")
        self.assertEqual(codes({**base, "interjected": True}), "WRA")
        self.assertEqual(codes(base, observation_only=True), "W")
        self.assertEqual(codes({**base, "assistant_active": True}, observation_only=True), "WKS")

    async def test_agent_task_is_scoped_to_session_and_keeps_fixed_prompt(self):
        task = "Help callers book a test drive."
        other = main.Converse(AsyncMock())
        with patch.object(main, "maya_voice_ids", return_value=[main.DEFAULT_VOICE]), patch.object(
            self.session, "start_asr", new_callable=AsyncMock,
        ), patch.object(main.gemma, "tokenize", return_value=[1]):
            await self.session.handle_event({"type": "session.start", "agent_task": task})
        self.assertEqual(other.state.agent_task, main.DEFAULT_AGENT_TASK)
        messages = main.gemma.answer_messages("Hello", "en", [], self.session.state.agent_task)
        self.assertIn(task, messages[0]["content"])
        self.assertIn(main.FINAL_SYSTEM, messages[0]["content"])
        self.assertNotIn("₹15,000", messages[0]["content"])

    async def test_overlong_agent_task_is_rejected_before_asr(self):
        with patch.object(self.session, "start_asr", new_callable=AsyncMock) as start:
            await self.session.handle_event({"type": "session.start", "agent_task": "x" * 1501})
        start.assert_not_awaited()
        self.ws.close.assert_awaited_once_with(code=1009)

    async def test_unsupported_language_is_rejected_before_connecting(self):
        with patch.object(self.session, "start_asr", new_callable=AsyncMock) as start:
            await self.session.handle_event({"type": "session.start", "language": "en"})
        start.assert_not_awaited()
        self.ws.close.assert_awaited_once_with(code=1003)

    async def test_asr_rejection_does_not_report_session_ready(self):
        upstream = AsyncMock()
        upstream.recv.return_value = json.dumps({"type": "error", "message": "ASR rejected session"})
        with patch.object(main.websockets, "connect", new_callable=AsyncMock, return_value=upstream):
            await self.session.start_asr()
        self.ws.send_json.assert_awaited_once_with({"type": "error", "message": "ASR rejected session"})
        self.assertIsNone(self.session.asr_task)

    async def test_silence_after_playback_asks_llm_once_and_honors_its_decision(self):
        session = self.session
        for engage in (False, True):
            with self.subTest(engage=engage), patch.object(main, "FOLLOW_UP_SILENCE_SECONDS", 0.01), patch.object(
                main.gemma, "should_follow_up", return_value=engage,
            ) as decide:
                session.transcript_id = str(engage)
                session.reply_id = "original"
                session.reply_transcript_id = session.transcript_id
                session.reply_action = "REPLY"
                session.reply_played = False
                session.audio_sent = 1.0
                session.tts_pieces = [(0, "What day works for you?")]
                self.start_reply.reset_mock()
                event = {"type": "playback.done", "reply_id": "original"}
                await session.handle_event(event)
                task = session.follow_up_task
                await session.handle_event(event)
                decide.assert_not_awaited()
                await asyncio.wait_for(task, 1)
                decide.assert_awaited_once()
                if engage:
                    self.start_reply.assert_called_once_with(
                        "", action="FOLLOW_UP", previous_reply="What day works for you?",
                    )
                else:
                    self.start_reply.assert_not_called()

    async def test_new_speech_cancels_pending_silence_follow_up(self):
        session = self.session
        session.reply_id = "original"
        session.reply_transcript_id = session.transcript_id
        session.reply_action = "REPLY"
        session.audio_sent = 1.0
        session.tts_pieces = [(0, "What day works for you?")]
        with patch.object(main.gemma, "should_follow_up") as decide:
            await session.handle_event({"type": "playback.done", "reply_id": "original"})
            task = session.follow_up_task
            await asyncio.sleep(0)
            await self.asr("speech.started")
            await asyncio.wait_for(task, 1)
        decide.assert_not_awaited()
        self.start_reply.assert_not_called()

    async def test_acknowledge_happens_at_most_once_per_turn(self):
        with patch.object(main, "ACK_COOLDOWN_SECONDS", 0.05), patch.object(
            main.gemma, "decide", return_value="ACKNOWLEDGE",
        ):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मैं बताता हूँ")
            await self.settle()
            self.assertFalse(self.session.conversation_state()["state"]["can_acknowledge"])
            await asyncio.sleep(0.06)
            await self.asr("transcript.partial", "मैं बताता हूँ पूरी बात")
            await self.settle()
        self.assertEqual([c.kwargs["action"] for c in self.start_reply.call_args_list],
                         ["ACKNOWLEDGE"])
        self.assertEqual(self.session.last_action, "ACKNOWLEDGE")

    async def test_stop_is_honored_on_an_already_answered_turn(self):
        self.playing()
        self.session.input_committed = True
        self.session.segment_has_text = True
        self.session.asr_segment_open = True
        with patch.object(main.gemma, "decide", side_effect=["STOP", "WAIT"]) as decide:
            await self.asr("transcript.partial", "रुको ज़रा")
            await self.settle()
        decide.assert_not_awaited()
        self.assertIn("tts.cancelled", [c.args[0]["type"] for c in self.ws.send_json.await_args_list])
        self.assertFalse(self.session.input_committed)

    async def test_browser_playback_edges_refresh_decision_without_new_words(self):
        self.playing()
        self.session.audio_sent = 2.0
        with patch.object(main.gemma, "decide", return_value="WAIT") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मेरी बात सुनो", stable=False)
            await self.settle()
            for position, playing in [(0.1, True), (0.2, True), (0.3, False)]:
                await self.session.handle_event({"type": "playback.progress", "reply_id": "old-reply",
                                                 "position_seconds": position, "playing": playing})
                await self.settle()
        snapshots = [call.args[0] for call in decide.await_args_list]
        self.assertEqual([s["state"]["ai_speaking"] for s in snapshots], [False, True, False])
        self.assertEqual([s["transcript_revision"] for s in snapshots], [1, 1, 1])
        self.assertTrue(snapshots[1]["state"]["overlap"])
        self.assertGreaterEqual(snapshots[1]["state"]["ms_since_last_word_end"], 0)

    async def test_wait_through_pause_then_reply_to_continuation(self):
        with patch.object(main.gemma, "decide", side_effect=["WAIT", "WAIT", "REPLY"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मुझे दिल्ली से")
            await self.settle()
            await self.asr("transcript.final", "मुझे दिल्ली से")
            await self.settle()
            self.start_reply.assert_not_called()
            transcript_id = self.session.transcript_id
            await self.asr("speech.started")
            await self.asr("transcript.final", "मुंबई जाना है")
            await self.settle()
        self.assertEqual(self.session.transcript_id, transcript_id)
        self.start_reply.assert_called_once_with("मुझे दिल्ली से मुंबई जाना है", action="REPLY")
        snapshot = decide.await_args.args[0]
        self.assertEqual(" ".join(event["text"] for event in snapshot["timeline"]), "मुझे दिल्ली से मुंबई जाना है")

    async def test_keep_saying_does_not_answer_backchannel_after_playback_ends(self):
        self.playing()
        with patch.object(main.gemma, "decide", return_value="KEEP_SAYING") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हाँ")
            await self.settle()
            self.assertFalse(self.session.input_committed)
            await self.session.handle_event({"type": "playback.done", "reply_id": "old-reply"})
            await self.asr("transcript.final", "हाँ।")
            await self.settle()
        self.assertEqual(decide.await_count, 2)
        self.assertEqual(self.session.reply_id, "old-reply")
        self.start_reply.assert_not_called()

    async def test_stop_cuts_playback_then_rechecks_the_user(self):
        self.playing()
        self.session.reply_action = "REPLY"
        self.session.reply_input = "What is available?"
        self.session.audio_sent = 3
        self.session.tts_pieces = [(0, "First sentence."), (2, "Second sentence.")]
        self.session.piece_ends = {0: 2, 2: 3}
        await self.session.handle_event({"type": "playback.progress", "reply_id": "old-reply",
                                         "position_seconds": 2.3, "playing": True})
        with patch.object(main.gemma, "decide", return_value="KEEP_SAYING") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "रुको, मुझे")
            await self.settle()
            await self.asr("transcript.final", "रुको, मुझे दूसरी तारीख चाहिए")
            await self.settle()
        decide.assert_not_awaited()
        self.assertIn("First sentence.", self.session.history[-1]["content"])
        self.assertNotIn("Second sentence.", self.session.history[-1]["content"])
        self.assertIn("tts.cancelled", [c.args[0]["type"] for c in self.ws.send_json.await_args_list])
        self.start_reply.assert_called_once_with("रुको, मुझे दूसरी तारीख चाहिए", action="REPLY")

    async def test_important_new_detail_can_stop_an_in_flight_reply_without_keywords(self):
        self.playing()
        self.session.turn_task = asyncio.create_task(asyncio.sleep(10))
        active_reply = self.session.turn_task
        self.session.last_decision_started = time.monotonic()
        with patch.object(main, "DECISION_MIN_INTERVAL_SECONDS", 60), patch.object(
            main.gemma, "decide", return_value="KEEP_SAYING",
        ) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मुझे दूसरी तारीख चाहिए")
            await self.settle()
        decide.assert_not_awaited()
        self.assertTrue(active_reply.cancelled())
        self.assertIn("tts.cancelled", [c.args[0]["type"] for c in self.ws.send_json.await_args_list])

    async def test_stop_only_cancels_once_and_does_not_reply(self):
        self.playing()
        with patch.object(main.gemma, "decide") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "बस करो")
            await self.asr("transcript.final", "बस करो।")
            await self.settle()
        decide.assert_not_awaited()
        self.start_reply.assert_not_called()
        self.assertEqual([c.args[0]["type"] for c in self.ws.send_json.await_args_list].count("tts.cancelled"), 1)

    async def test_one_word_correction_replaces_active_reply(self):
        self.playing()
        await self.asr("speech.started")
        await self.asr("transcript.final", "कल।")
        await self.settle()
        self.assertIsNone(self.session.reply_id)
        self.start_reply.assert_called_once_with("कल।", action="REPLY")

    async def test_brief_backchannel_does_not_interrupt_an_in_flight_reply(self):
        self.playing()
        self.session.turn_task = asyncio.create_task(asyncio.sleep(10))
        with patch.object(main.gemma, "decide") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हाँ जी")
            await self.settle()
        decide.assert_not_awaited()
        self.assertFalse(self.session.turn_task.done())
        self.assertTrue(main.has_stop_intent("रुको ज़रा"))

    async def test_backchannel_and_interjection_do_not_consume_input(self):
        with patch.object(main.gemma, "decide", side_effect=["ACKNOWLEDGE", "INTERRUPT", "REPLY"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मैं पहले वहाँ गया")
            await self.settle()
            await self.asr("transcript.partial", "मैं पहले वहाँ गया और गलत ट्रेन पकड़ी")
            await self.settle()
            self.assertFalse(self.session.input_committed)
            await self.asr("transcript.final", "मैं पहले वहाँ गया और गलत ट्रेन पकड़ी, अब क्या करूँ?")
            await self.settle()
        self.assertEqual([c.kwargs["action"] for c in self.start_reply.call_args_list],
                         ["ACKNOWLEDGE", "INTERRUPT", "REPLY"])
        self.assertTrue(decide.await_args.args[0]["state"]["interjected"])

    async def test_rapid_revisions_coalesce_and_stale_early_reply_is_dropped(self):
        entered, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def decide(snapshot, *_):
            text = snapshot["current_turn"]["text"]
            seen.append((snapshot["transcript_revision"], text))
            if text == "मुझे कुछ बताओ":
                entered.set()
                await release.wait()
                return "REPLY"
            return "WAIT"

        with patch.object(main.gemma, "decide", side_effect=decide):
            await self.asr("transcript.partial", "मुझे कुछ बताओ")
            first = self.session.decision_task
            await asyncio.wait_for(entered.wait(), 1)
            await self.asr("transcript.partial", "मुझे कुछ बताओ लेकिन पहले")
            await self.asr("transcript.partial", "मुझे कुछ बताओ लेकिन पहले ठहरो")
            self.assertFalse(first.done())
            self.assertEqual(len(self.session.decision_tasks), 1)
            release.set()
            await asyncio.wait_for(first, 1)
            await self.settle()
        self.start_reply.assert_not_called()
        self.assertEqual(seen[0], (1, "मुझे कुछ बताओ"))
        self.assertEqual(seen[-1], (3, "मुझे कुछ बताओ लेकिन पहले ठहरो"))
        self.assertLessEqual(len(seen), 2)
        results = [call.args[0] for call in self.ws.send_json.await_args_list if call.args[0]["type"] == "decision"]
        self.assertEqual([item["revision"] for item in results if item["status"] == "applied"], [3])
        self.assertEqual(next(item["status"] for item in results if item["revision"] == 1), "superseded")

    async def test_reply_can_start_on_partial_without_discarding_following_words(self):
        with patch.object(main.gemma, "decide", side_effect=["REPLY", "WAIT", "WAIT"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हेलो कैसे हो")
            await self.settle()
            self.start_reply.assert_called_once_with("हेलो कैसे हो", action="REPLY")
            self.assertFalse(self.session.input_committed)
            await self.asr("transcript.partial", "हेलो कैसे हो और सब ठीक")
            await self.settle()
            await self.asr("transcript.final", "हेलो कैसे हो और सब ठीक")
            await self.settle()
        self.assertEqual(decide.await_args_list[1].args[0]["current_turn"]["text"], "हेलो कैसे हो और सब ठीक")
        self.assertTrue(decide.await_args.args[0]["current_turn"]["asr_final"])

    async def test_late_asr_final_rechecks_pause_with_live_word_timing(self):
        with patch.object(main, "SILENCE_RECHECK_SECONDS", (0.02,)), patch.object(
            main.gemma, "decide", side_effect=["WAIT", "WAIT", "REPLY", "WAIT"],
        ) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "आज मौसम कैसा है")
            async with self.session.turn_lock:
                await self.session.commit_on_pause()
            await self.settle()
            self.start_reply.assert_not_called()
            await asyncio.sleep(0.04)
            await self.settle()
            await self.asr("transcript.final", "आज मौसम कैसा है")
            await self.settle()
        _, before, finalized = (call.args[0]["state"] for call in decide.await_args_list)
        after = next(call.args[0]["context"]["state"] for call in self.ws.send_json.await_args_list
                     if call.args[0]["type"] == "decision.context"
                     and call.args[0]["context"]["endpoint_reply"])
        self.assertFalse(finalized["asr_segment_open"])
        self.assertTrue(after["asr_segment_open"])
        self.assertTrue(after["endpoint_recheck"])
        self.assertEqual(after["last_word"], before["last_word"])
        self.assertEqual(after["last_word"]["word"], "है")
        self.assertGreater(after["ms_since_last_word_observed"], before["ms_since_last_word_observed"])
        self.start_reply.assert_called_once_with("आज मौसम कैसा है", action="REPLY")
        self.start_reply.assert_called_once()

    async def test_empty_finals_do_not_replay_text_or_prevent_silence_recheck(self):
        with patch.object(main, "SILENCE_RECHECK_SECONDS", (0.02, 0.06)), patch.object(
            main.gemma, "decide", side_effect=["WAIT", "WAIT", "REPLY"],
        ) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.final", "हेलो भाई कैसे हो")
            original = self.session.asr_ended_at
            for _ in range(5):
                await self.asr("speech.started")
                await self.asr("transcript.final")
                await asyncio.sleep(0.02)
            await self.settle()
        self.assertEqual(self.session.asr_ended_at, original)
        finals = [call.args[0] for call in self.ws.send_json.await_args_list if call.args[0]["type"] == "asr.final"]
        self.assertEqual(len(finals), 1)
        first = decide.await_args.args[0]
        decide.assert_awaited_once()
        last = next(call.args[0]["context"] for call in self.ws.send_json.await_args_list
                    if call.args[0]["type"] == "decision.context"
                    and call.args[0]["context"]["endpoint_reply"])
        self.assertGreater(last["current_time_ms"], first["current_time_ms"])
        self.assertGreater(last["state"]["user_silence_ms"], first["state"]["user_silence_ms"])
        self.start_reply.assert_called_once_with("हेलो भाई कैसे हो", action="REPLY")

    async def test_wait_is_not_overridden_and_ack_text_goes_to_tts(self):
        with patch.object(main, "SILENCE_RECHECK_SECONDS", (0.01, 0.02)), patch.object(
            main.gemma, "decide", return_value="WAIT",
        ):
            await self.asr("transcript.final", "अभी जवाब मत देना")
            await asyncio.sleep(0.04)
            await self.settle()
        self.start_reply.assert_not_called()

        spoken = []

        async def play(_):
            while (phrase := await self.session.tts_queue.get()) is not None:
                spoken.append(phrase)

        context = self.session.conversation_state()
        context["current_turn"].update(text="मेरी सैलरी देर से आ रही है", long_user_turn=True)
        with patch.object(self.session, "play_speech", side_effect=play), patch.object(
            main.gemma, "respond_stream", side_effect=["अच्छा, समझ गया।", "सैलरी किस दिन आएगी?"],
        ) as generate:
            for action in ("ACKNOWLEDGE", "INTERRUPT"):
                self.session.tts_offset = 0
                self.session.spoken_sentences.clear()
                await self.session.run_turn(action, context["current_turn"]["text"], action, context)
        self.assertEqual(spoken, ["अच्छा, समझ गया।", "सैलरी किस दिन आएगी?"])
        self.assertEqual(generate.await_count, 2)
        self.assertTrue(all(call.kwargs["context"] == context for call in generate.await_args_list))

    async def test_sustained_mic_cues_without_new_asr_revision(self):
        session = self.session
        session.state.language = "hi"
        session.asr_ws = AsyncMock()
        session.mic_active = True
        session.mic_voice_frames = 3
        session.mic_started_at = time.monotonic()
        session.last_voice_at = session.mic_started_at
        with patch.object(main.gemma, "decide", return_value="WAIT") as decide:
            await self.asr("transcript.partial", "मैं आपको अपनी बात बताता हूँ")
            await self.settle()
            revision = session.transcript_revision
            loud = (2400).to_bytes(2, "little", signed=True) * 320
            with patch.object(main, "ACK_AFTER_SECONDS", 0):
                await session.handle_audio(loud)
                await self.settle()
                await session.handle_audio(loud)
                await self.settle()
            with patch.object(main, "INTERRUPT_AFTER_SECONDS", 0):
                await session.handle_audio(loud)
                await self.settle()
            self.assertEqual(session.transcript_revision, revision)
            decide.assert_awaited_once()
        self.assertEqual([call.kwargs['action'] for call in self.start_reply.call_args_list],
                         ["ACKNOWLEDGE", "INTERRUPT"])
        self.assertFalse(session.input_committed)

    async def test_endpoint_bypasses_slow_controller_and_late_final_cannot_double_reply(self):
        started = asyncio.Event()
        replies = []

        async def slow_decision(*_):
            started.set()
            await asyncio.sleep(10)

        async def run_turn(_, text, action, context):
            replies.append((text, action))
            self.session.turn_task = None

        self.session.start_reply = main.Converse.start_reply.__get__(self.session)
        with patch.object(main, "SILENCE_RECHECK_SECONDS", (0.01,)), patch.object(
            main.gemma, "decide", side_effect=slow_decision,
        ) as decide, patch.object(self.session, "run_turn", side_effect=run_turn):
            await self.asr("transcript.partial", "आज मौसम कैसा है")
            await asyncio.wait_for(started.wait(), 1)
            await self.session.commit_on_pause()
            await asyncio.sleep(0.05)
            await self.asr("transcript.final", "आज मौसम कैसा है बताओ")
            await self.asr("transcript.final", "आज मौसम कैसा है बताओ")
            await self.settle()
        decide.assert_awaited_once()
        self.assertEqual(replies, [("आज मौसम कैसा है", "REPLY")])

    async def test_ack_and_interrupt_still_execute_when_asr_appends_words(self):
        for action in ("ACKNOWLEDGE", "INTERRUPT"):
            with self.subTest(action=action):
                self.session.transcript_id = action
                entered, release = asyncio.Event(), asyncio.Event()

                async def decide(*_):
                    entered.set()
                    await release.wait()
                    return action

                self.start_reply.reset_mock()
                with patch.object(main.gemma, "decide", side_effect=decide):
                    await self.asr("transcript.partial", "मैं बता रहा हूँ")
                    await asyncio.wait_for(entered.wait(), 1)
                    await self.asr("transcript.partial", "मैं बता रहा हूँ कि कल वहाँ क्या हुआ था")
                    release.set()
                    await self.settle()
                self.start_reply.assert_called_once_with("मैं बता रहा हूँ कि कल वहाँ क्या हुआ था", action=action)

    async def test_filler_only_does_not_call_gemma(self):
        with patch.object(main.gemma, "decide") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हम्म उम्म")
            await self.asr("transcript.final", "हम्म उम्म")
            self.session.on_endpoint_recheck()
            await self.settle()
        decide.assert_not_awaited()
        self.start_reply.assert_not_called()

    async def test_noise_after_early_reply_keeps_last_stage(self):
        with patch.object(main.gemma, "decide", side_effect=["REPLY", "WAIT"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मुझे दिल्ली जाना है")
            await self.settle()
            self.session.reply_action = "REPLY"
            self.session.reply_input = "मुझे दिल्ली जाना है"
            self.session.early_reply_text = "मुझे दिल्ली जाना है"
            self.session.reply_id = "reply-1"
            self.session.reply_transcript_id = self.session.transcript_id
            await self.asr("transcript.final", "मुझे दिल्ली जाना है हम्म")
            await self.settle()
        self.assertEqual(decide.await_count, 1)
        self.assertEqual(self.session.last_action, "REPLY")
        self.assertTrue(self.session.input_committed)

    async def test_meaningful_continuation_after_early_reply_still_decides(self):
        with patch.object(main.gemma, "decide", side_effect=["REPLY", "WAIT"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मुझे दिल्ली जाना है")
            await self.settle()
            self.session.reply_action = "REPLY"
            self.session.reply_input = "मुझे दिल्ली जाना है"
            self.session.early_reply_text = "मुझे दिल्ली जाना है"
            self.session.reply_id = "reply-1"
            self.session.reply_transcript_id = self.session.transcript_id
            await self.asr("transcript.final", "मुझे दिल्ली जाना है और वहाँ काम है")
            await self.settle()
        self.assertEqual(decide.await_count, 2)

    async def test_long_continuous_turn_triggers_interrupt(self):
        with patch.object(main, "INTERRUPT_AFTER_SECONDS", 0.0), patch.object(
            main.gemma, "decide", return_value="WAIT",
        ):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मैं बहुत देर से बोल रहा हूँ")
            await self.settle()
        self.start_reply.assert_called_once_with("मैं बहुत देर से बोल रहा हूँ", action="INTERRUPT")
        self.assertTrue(self.session.interjected)

    async def test_json_timeline_interleaves_playback_and_user_words(self):
        with patch.object(main.gemma, "decide", return_value="WAIT"):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हेलो")
            await asyncio.sleep(0.01)
            self.playing()
            self.session.tts_pieces = [(0, "जी"), (2, "queued but unheard")]
            self.session.reply_action = "ACKNOWLEDGE"
            self.session.piece_ends[0] = 0.005
            self.session.audio_sent = 3
            await self.session.handle_event({"type": "playback.progress", "reply_id": "old-reply",
                                             "position_seconds": 0, "playing": True})
            self.assertTrue(self.session.conversation_state()["state"]["overlap"])
            await asyncio.sleep(0.007)
            await self.session.handle_event({"type": "playback.progress", "reply_id": "old-reply",
                                             "position_seconds": 0.005, "playing": False, "age_seconds": 0})
            await asyncio.sleep(0.01)
            await self.asr("transcript.partial", "हेलो मेरा नाम गुलशन है")
            await self.settle()
        timeline = self.session.conversation_state()["timeline"]
        self.assertEqual([entry["text"] for entry in timeline], ["हेलो", "जी", "मेरा नाम गुलशन है"])
        ack = timeline[1]
        self.assertEqual((ack["speaker"], ack["action"]), ("ai", "ACKNOWLEDGE"))
        self.assertTrue(ack["audio_complete"])
        self.assertGreater(ack["end_ms"], ack["start_ms"])
        self.assertLess(ack["end_ms"], timeline[2]["start_ms"])
