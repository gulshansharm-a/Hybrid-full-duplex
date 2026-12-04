import asyncio
import time
import types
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

    async def asr(self, kind, text=""):
        async with self.session.turn_lock:
            await self.session.handle_asr_event({"type": kind, "text": text, "is_stable": True})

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
        self.assertTrue(decide.await_args_list[0].args[0]["observation_only"])
        self.assertIn("tts.cancelled", [c.args[0]["type"] for c in self.ws.send_json.await_args_list])
        self.assertFalse(self.session.input_committed)

    async def test_browser_playback_edges_refresh_decision_without_new_words(self):
        self.playing()
        self.session.audio_sent = 2.0
        with patch.object(main.gemma, "decide", return_value="WAIT") as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मेरी बात सुनो")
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
        self.session.audio_sent = 3
        self.session.tts_pieces = [(0, "First sentence."), (2, "Second sentence.")]
        await self.session.handle_event({"type": "playback.progress", "reply_id": "old-reply",
                                         "position_seconds": 2.3, "playing": True})
        with patch.object(main.gemma, "decide", side_effect=["STOP", "WAIT", "REPLY"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "रुको, मुझे")
            await self.settle()
            await self.asr("transcript.final", "रुको, मुझे दूसरी तारीख चाहिए")
            await self.settle()
        first, second, _ = [call.args[0]["state"] for call in decide.await_args_list]
        self.assertEqual(first["tts_current_piece"], "Second sentence.")
        self.assertEqual(first["tts_position_seconds"], 2.3)
        self.assertTrue(first["tts_playing"])
        self.assertFalse(second["assistant_active"])
        self.assertIn("tts.cancelled", [c.args[0]["type"] for c in self.ws.send_json.await_args_list])
        self.start_reply.assert_called_once_with("रुको, मुझे दूसरी तारीख चाहिए", action="REPLY")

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

    async def test_interrupt_can_start_on_partial_without_discarding_following_words(self):
        with patch.object(main.gemma, "decide", side_effect=["REPLY", "WAIT", "WAIT"]) as decide:
            await self.asr("speech.started")
            await self.asr("transcript.partial", "हेलो कैसे हो")
            await self.settle()
            self.start_reply.assert_called_once_with("हेलो कैसे हो", action="INTERRUPT")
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
        _, before, after, finalized = (call.args[0]["state"] for call in decide.await_args_list)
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
        first, _, last = [call.args[0] for call in decide.await_args_list]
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

        with patch.object(self.session, "play_speech", side_effect=play), patch.object(
            main.gemma, "respond_stream", return_value="अच्छा, समझ गया।",
        ) as generate:
            await self.session.run_turn("ack-id", "मेरी बात", "ACKNOWLEDGE", self.session.conversation_state())
        self.assertEqual(spoken, ["अच्छा, समझ गया।"])
        self.assertEqual(generate.await_args.kwargs["max_tokens"], 36)

    async def test_acknowledgment_audio_survives_following_wait(self):
        self.session.start_reply = types.MethodType(main.Converse.start_reply, self.session)
        spoken = []

        async def respond(*_args, **_kwargs):
            await _args[1]("हाँ जी।")
            return "हाँ जी।"

        async def play(_reply_id):
            while (piece := await self.session.tts_queue.get()) is not None:
                spoken.append(piece)
            self.session.reply_played = True

        with patch.object(main.gemma, "decide", side_effect=["ACKNOWLEDGE", "WAIT"]), patch.object(
            main.gemma, "respond_stream", side_effect=respond,
        ), patch.object(self.session, "play_speech", side_effect=play):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मैं बताता हूँ")
            await self.settle()
            await asyncio.sleep(0)
            await self.asr("transcript.partial", "मैं बताता हूँ पूरी बात")
            await self.settle()
            if self.session.turn_task:
                await self.session.turn_task
        self.assertEqual(spoken, ["हाँ जी।"])
        self.assertEqual(self.session.last_action, "ACKNOWLEDGE")

    async def test_empty_acknowledgment_generation_still_speaks(self):
        spoken = []

        async def play(_reply_id):
            while (piece := await self.session.tts_queue.get()) is not None:
                spoken.append(piece)

        with patch.object(main.gemma, "respond_stream", return_value=""), patch.object(
            self.session, "play_speech", side_effect=play,
        ):
            await self.session.run_turn("ack-id", "मेरी बात", "ACKNOWLEDGE", self.session.conversation_state())
        self.assertEqual(spoken, ["हाँ जी।"])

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
        self.assertEqual(self.session.last_action, "INTERRUPT")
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

    async def test_mic_pause_without_transcript_prompts_after_200ms(self):
        self.session.asr_ws = AsyncMock()
        self.session.mic_active = True
        self.session.mic_voice_frames = 3
        frame = b"\x00" * 640
        for _ in range(main.NO_TEXT_PROMPT_FRAMES):
            await self.session.handle_audio(frame)
        self.start_reply.assert_called_once()
        args, kwargs = self.start_reply.call_args
        self.assertEqual(args, ("",))
        self.assertEqual(kwargs["action"], "ACKNOWLEDGE")
        self.assertIn(kwargs["preset"], main.NO_TEXT_PROMPTS_HI)
        self.assertEqual(self.session.last_action, "ACKNOWLEDGE")

    async def test_no_transcript_prompt_is_rate_limited(self):
        self.session.maybe_prompt_no_text()
        self.start_reply.assert_called_once()
        self.session.maybe_prompt_no_text()
        self.start_reply.assert_called_once()

    async def test_preset_prompt_speaks_without_llm(self):
        self.session.start_reply = types.MethodType(main.Converse.start_reply, self.session)
        spoken = []

        async def play(_reply_id):
            while (piece := await self.session.tts_queue.get()) is not None:
                spoken.append(piece)

        with patch.object(main.gemma, "respond_stream") as respond, patch.object(
            self.session, "play_speech", side_effect=play,
        ):
            self.session.start_reply("", action="ACKNOWLEDGE", preset="हाँ जी, बोलिए?")
            await self.session.turn_task
        respond.assert_not_called()
        self.assertEqual(spoken, ["हाँ जी, बोलिए?"])

    async def test_wait_fallback_forces_reply_on_finalized_turn(self):
        with patch.object(main.gemma, "decide", return_value="WAIT"):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मुझे दिल्ली जाना है")
            await self.settle()
            await self.asr("transcript.final", "मुझे दिल्ली जाना है")
            await self.settle()
        self.assertEqual(self.session.last_action, "WAIT")
        self.assertIsNotNone(self.session.wait_fallback)
        await self.session.apply_wait_fallback()
        await self.settle()
        self.start_reply.assert_called_once_with("मुझे दिल्ली जाना है", action="REPLY")

    async def test_wait_fallback_forces_interrupt_while_user_keeps_speaking(self):
        with patch.object(main.gemma, "decide", return_value="WAIT"):
            await self.asr("speech.started")
            await self.asr("transcript.partial", "मैं आपको एक लंबी बात बताता हूँ")
            await self.settle()
        self.assertEqual(self.session.last_action, "WAIT")
        self.assertIsNotNone(self.session.wait_fallback)
        await self.session.apply_wait_fallback()
        await self.settle()
        self.start_reply.assert_called_once_with("मैं आपको एक लंबी बात बताता हूँ", action="INTERRUPT")
        self.assertTrue(self.session.interjected)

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
