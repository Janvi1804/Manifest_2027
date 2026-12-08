import asyncio
import time

import brain as brain_mod
from brain import HeroBrain, _record_provider_cooldown, _PROVIDER_COOLDOWN_UNTIL, _PROVIDER_LAST_ERROR
from config import CEREMONIAL_CLOSE_STATEMENT
import miro_service
from ceremony_priming import offer_tier


def test_roar_greeting_reflects_spoken_evidence_and_keeps_priming_answered():
    brain = HeroBrain({
        "user_name": "Avery",
        "pride2026": "I opened the neighborhood library.",
        "pride2027": "I want to build a design studio.",
        "priming": {
            "ritual": "A walk every morning.",
            "before_gratitude": "I am thankful to Mira.",
            "dream": "A design studio.",
        },
        "roar": "I want to build a design studio because creative independence matters to me.",
    })
    result = brain.process_turn()
    assert result["hero_response"].startswith("I heard you say, “I want to build a design studio.”")
    assert result["hero_response"].endswith("a builder who brings it to life.")
    assert "?" not in result["hero_response"]
    assert result["manifestation_board"]["grounding_story"] == ""
    assert not brain._filter_reply_questions("Who are you thankful to?", "I am still thinking.")
    assert not brain._filter_reply_questions("What do you want for 2027?", "I am still thinking.")
    assert brain._filter_reply_questions("Where are you in that scene?", "I can picture it.")
    prompt = brain._build_llm_prompt("Let’s keep going.", {}, {})
    assert "A walk every morning." in prompt
    assert "I am thankful to Mira." in prompt
    assert "an exact phrase" not in result["hero_response"]
    assert offer_tier(brain.context["roar"]) == "higher"
    assert offer_tier("More calm.") == "baseline"


def test_architect_transcript_keeps_the_confirmed_name_and_last_story_through_miro(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain({
        "user_name": "Janvi",
        "pride2026": "Leaving my toxic job without any backup plan.",
        "pride2027": "Creative freedom, clarity and believing that things will work out in my favor.",
    })
    scene = "on a random tuesday in 2027 i am sitting in my own cabin in my company and having a meeting with my employees"
    story = "i lead a team in my internship and we completed a project before deadline my team was the first one to complete the project"
    placement = "i was prepared but i had so low confidence that even if i was clearing all the rounds i got stuck during interview"
    writes = []

    async def post_miro(session, path, headers, payload):
        writes.append(payload)
        if path == "/boards":
            assert payload["policy"]["sharingPolicy"] == {"access": "view"}
            return {"id": "qa-board", "policy": {"sharingPolicy": {"access": "view"}}}
        return {"id": "qa-board"}

    monkeypatch.setattr(miro_service, "_miro_post", post_miro)

    async def run():
        async def say(message=""):
            return [event async for event in brain.stream_turn_async(message)]

        opening = (await say())[-1]["payload"]
        assert "You wrote," in opening["hero_response"]
        clarification = (await say("i am not able to understand the question you're asking"))[-1]["payload"]
        assert "what you wrote for 2026" in clarification["hero_response"]
        assert len(brain_mod._SPOKEN_SENTENCE_BREAK.split(clarification["hero_response"])) == 3
        assert clarification["hero_response"].count("?") == 1
        assert clarification["manifestation_board"]["user_name"] == "Janvi"
        await say("no my name is already mentioned janvi remember")
        brain._finalize_turn("Thanks for clearing that up, Janvi.", "fallback", False, {}, {})
        pictured = (await say(scene))[-1]["payload"]
        assert pictured["manifestation_board"]["movie_scene"] == scene
        proposed = (await say("i don't kno you suggest"))[-1]["payload"]
        assert '"The Architect"' in proposed["hero_response"]
        assert len(brain_mod._SPOKEN_SENTENCE_BREAK.split(proposed["hero_response"])) == 3
        assert proposed["hero_response"].count("?") == 1
        assert not proposed["manifestation_board"]["character_name"]
        accepted = (await say("yeah i like that"))[-1]["payload"]
        assert accepted["manifestation_board"]["character_name"] == "The Architect"
        await say("yes when i was preparing for placements during my college")
        await say(placement)
        await say("i didn't say that i have built my own company i said that ki 2027 mai mujhe apni company own krni h")
        recap = (await say("what i said give a summary what all i told you in this conversation"))[-1]["payload"]
        assert "low confidence" in recap["hero_response"]
        assert recap["manifestation_board"]["goals"]["mirror"] == "open"
        assert not recap["is_finished"]
        await say("yes continue with your manifestation questions")
        brain.context["elapsed_seconds"] = 540
        events = await say(story)
        reflected, closing, done = events
        assert "The Architect" in reflected["text"]
        assert "my internship" in reflected["text"]
        assert "first one to complete the project" in reflected["text"]
        assert closing["text"] == CEREMONIAL_CLOSE_STATEMENT
        assert closing["pause_before_ms"] >= 2000
        assert done["payload"]["is_finished"]
        board = done["payload"]["manifestation_board"]
        assert board["movie_scene"] == scene
        assert board["grounding_story"] == story
        assert board["blockers"] == placement
        assert "low confidence" in board["emotion_words"]
        assert "Suggest a name" in board["requests"]
        assert set(board["goals"].values()) == {"covered"}
        assert len(board["goals"]) == 7
        assert not board["partial"]

        exported = await miro_service.create_miro_manifestation_board(board, "qa-token")
        assert exported["items_created"] == exported["items_expected"]
        assert exported["public_view_only"] is True
        contents = [payload.get("data", {}).get("content", "") for payload in writes]
        assert any("The Architect" in content for content in contents)
        assert any("Grounding Proof" in content and story in content for content in contents)

    asyncio.run(run())


def test_correction_updates_only_the_original_board_fact(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain()
    first = brain.process_turn(
        "My name is Mira. In 2026 I taught 3 pottery workshops. "
        "In 2027 I want to open a pottery studio. I picture unlocking the door in the morning. "
        "Call this chapter The Quiet Maker. I saved for the kiln by teaching every weekend."
    )["manifestation_board"]

    async def run():
        events = [event async for event in brain.stream_turn_async(
            "Correction: I taught two pottery workshops, not three. No more questions, please."
        )]
        await brain.flush_pending_extractions()
        brain.reconcile_board_before_mirror()
        board = brain.manifestation_data
        assert board["pride_2026"] == "In 2026 I taught two pottery workshops."
        for field in ("pride_2027", "movie_scene", "character_name"):
            assert first[field]
            assert board[field] == first[field]
        assert "two pottery workshops" in board["grounding_story"]
        assert "?" not in events[-1]["payload"]["hero_response"]

    asyncio.run(run())

    inline = HeroBrain().process_turn(
        "In 2026 I taught three pottery workshops. In 2027 I want to open a pottery studio. "
        "Actually, I taught two pottery workshops, not three."
    )["manifestation_board"]
    assert inline["pride_2026"] == "In 2026 I taught two pottery workshops."
    assert inline["pride_2027"] == "In 2027 I want to open a pottery studio."


def test_repeated_questions_are_removed_from_streamed_and_final_text(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain()
    question = "What does a quiet morning at your studio look like?"
    brain.history.extend([
        {"speaker": "hero", "text": question},
        {"speaker": "hero", "text": "Teaching sounds like a big part of this for you."},
    ])

    async def stream(*args, **kwargs):
        yield "Making chai before class sounds like a lovely ritual. "
        yield "What would a quiet morning at your studio look like?"

    async def no_extraction(*args, **kwargs):
        pass

    monkeypatch.setattr(brain, "_stream_gemini_tokens", stream)
    monkeypatch.setattr(brain, "_run_llm_semantic_extraction_async", no_extraction)
    first_sentence = "Making chai before class sounds like a lovely ritual."

    async def run():
        events = [event async for event in brain.stream_turn_async("I would make chai before the first class.")]
        segments = [event["text"] for event in events if event["event"] == "segment"]
        assert segments[0] == first_sentence
        assert len(segments) == 3
        assert all("?" not in segment for segment in segments)
        assert events[-1]["payload"]["hero_response"] == " ".join(segments)

    direct = brain._post_process_reply(f"{first_sentence} {question}", "I would make chai before the first class.")
    assert len(brain_mod._SPOKEN_SENTENCE_BREAK.split(direct)) == 3
    assert "?" not in direct
    asyncio.run(run())


def test_normal_reply_limits_match_in_stream_and_text(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain()
    words = [
        "You made time to teach.",
        'Would you call it "The Sunday Studio?"',
        "What would your team call it?",
        "The classes mattered to you.",
        "We can keep that detail.",
        "This extra sentence should be cut.",
    ]
    expected = [words[index] for index in (0, 1, 3, 4)]

    async def stream(*args, **kwargs):
        for word in words:
            yield word + " "

    async def no_extraction(*args, **kwargs):
        pass

    monkeypatch.setattr(brain, "_stream_gemini_tokens", stream)
    monkeypatch.setattr(brain, "_run_llm_semantic_extraction_async", no_extraction)
    message = "I held pottery classes on Sundays."
    assert brain._post_process_reply(" ".join(words), message) == " ".join(expected)

    async def run():
        events = [event async for event in brain.stream_turn_async(message)]
        assert [event["text"] for event in events if event["event"] == "segment"] == expected
        assert events[-1]["payload"]["hero_response"] == " ".join(expected)

    asyncio.run(run())


def test_miro_export_prefers_the_latest_session_board(monkeypatch):
    import app as api

    brain = HeroBrain()
    brain._extract_insights_sync("In 2026 I taught three pottery workshops.", 1)
    brain._extract_insights_sync("I taught two pottery workshops, not three.", 2)
    monkeypatch.setitem(api.SESSION_STORE, "correction-test", brain)
    monkeypatch.setattr(api, "MIRO_ACCESS_TOKEN", "test-token")

    async def create_board(board, token):
        assert board["pride_2026"] == "In 2026 I taught two pottery workshops."
        assert board["personal_quote"] == "Keep making things."
        return {"board_id": "test-board"}

    monkeypatch.setattr(api, "create_miro_manifestation_board", create_board)
    response = asyncio.run(api.create_miro_board(api.MiroCreateRequest(
        session_id="correction-test",
        board_data={"pride_2026": "I taught three pottery workshops.", "personal_quote": "Keep making things."},
    )))
    assert response.status_code == 200


def test_direct_advice_request_keeps_the_board_facts(monkeypatch):
    brain = HeroBrain({"user_name": "Mira", "pride2027": "Open a ceramics studio."})
    request = "I already teach classes, and I'm asking whether I should try a shared studio or rent my own space."
    board_before = brain.manifestation_data
    assert "no advice" in brain._assess_conversation_leadership(request, board_before)["action_line"]
    reply = brain.process_turn(request)
    assert "board" in reply["hero_response"] and "full lease" not in reply["hero_response"]
    assert "?" not in reply["hero_response"]
    for field in ("pride_2026", "pride_2027", "movie_scene", "character_name", "grounding_story"):
        assert reply["manifestation_board"][field] == board_before[field]

    async def full_answer(*args):
        return "I'd try a shared studio first. It gives you a way to test demand before taking on a full lease.", "groq"

    monkeypatch.setattr(brain, "_query_llm_async", full_answer)

    async def streamed_response():
        events = [event async for event in brain.stream_turn_async("What is Manifest 2027 for?")]
        assert [event["event"] for event in events] == ["segment", "done"]
        assert events[-1]["payload"]["source"] == "groq"
        assert events[0]["text"] == events[-1]["payload"]["hero_response"]

    asyncio.run(streamed_response())


def test_explicit_miro_handoff_invites_grounding_then_respects_partial_close(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    context = {"pride2027": "Open a ceramics studio."}
    message = "Let's stop here and make my Miro board."

    async def run():
        brain = HeroBrain(context)
        events = [event async for event in brain.stream_turn_async(message)]
        assert [event["event"] for event in events] == ["segment", "done"]
        assert not events[-1]["payload"]["is_finished"]
        assert "already done" in events[0]["text"]
        events = [event async for event in brain.stream_turn_async("Please finish anyway.")]
        assert events[-1]["payload"]["is_finished"]
        assert events[1]["pause_before_ms"] == 2000
        assert events[-1]["payload"]["manifestation_board"]["partial"]
        assert events[-1]["payload"]["manifestation_board"]["pride_2027"] == context["pride2027"]
        assert (await HeroBrain(context).process_turn_async("How do I create a Miro board?"))["is_finished"] is False

    asyncio.run(run())
    assert not HeroBrain(context).process_turn(message)["is_finished"]
    assert not HeroBrain(context).process_turn("Don't make my Miro board yet.")["is_finished"]


def test_seven_goals_keep_the_future_scene_and_corrected_past_story_separate(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain({
        "user_name": "Asha", "pride2026": "I led the community library opening.",
        "pride2027": "Run a creative studio and be home for dinner.",
    })
    opening = brain.process_turn("")
    assert "I'm Hero." in opening["hero_response"]
    assert "library" in opening["hero_response"]
    assert "emotional spectrum" not in opening["hero_response"]
    assert "vision board" in HeroBrain().process_turn("What is Manifest 2027 for?")["hero_response"]
    scene = brain.process_turn(
        "The room is bright. I'm running a design meeting and everyone has a say. Call this chapter The Quiet Builder."
    )["manifestation_board"]
    assert "design meeting" in scene["movie_scene"]
    assert scene["character_name"] == "The Quiet Builder"
    assert scene["pride_2027"] == "Run a creative studio and be home for dinner."
    assert not scene["grounding_story"]
    brain.process_turn("I'm worried the studio will cost too much. What should I do about the rent?")
    assert brain.memory.open_threads
    assert "worried" in brain.manifestation_data["emotion_words"]
    general = brain.process_turn("I am very hardworking and care a lot about my team.")
    assert not general["manifestation_board"]["grounding_story"]
    mirror = brain.process_turn(
        "In 2026 I led four volunteers through the library opening. I called each one, split the jobs, and we opened Saturday."
    )
    assert mirror["stage_name"] == "MIRROR"
    assert "four volunteers" in mirror["hero_response"]
    corrected = brain.process_turn("Correction: I led three volunteers, not four.")
    saved = corrected["manifestation_board"]["grounding_story"]
    assert "three volunteers" in saved and "four volunteers" not in saved
    assert saved.rstrip(".") in corrected["hero_response"]
    final = brain.process_turn("Yes, please finish.")
    assert final["hero_response"] == CEREMONIAL_CLOSE_STATEMENT
    assert final["manifestation_board"]["grounding_story"] == saved
    assert final["manifestation_board"]["partial"] is False
    assert set(final["manifestation_board"]["goals"].values()) == {"covered"}


def test_deadline_offers_grounding_then_closes_as_partial(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")
    brain = HeroBrain({"pride2027": "More time to write."})
    brain.process_turn("")
    brain.context["elapsed_seconds"] = 480
    assert "already done" in brain.process_turn("")["hero_response"]
    brain.context["elapsed_seconds"] = 540
    done = brain.process_turn("")
    assert done["is_finished"] and done["hero_response"].endswith(CEREMONIAL_CLOSE_STATEMENT)
    assert done["manifestation_board"]["partial"]


def test_serverless_continuation_restores_corrected_snapshot_before_close_and_export(monkeypatch):
    import app as api

    monkeypatch.setattr(api, "MIRO_ACCESS_TOKEN", "test-token")
    old = "In 2026 I led four volunteers through the library opening. We opened on Saturday."
    corrected = old.replace("four", "three")
    stale = HeroBrain()
    stale.board_revision = 4
    stale.memory.set_manifestation_insight("grounding_story", old, 3, old)
    stale.phase = "MIRROR"
    stale.mirror_text_sent = True
    stale.mirror_snapshot = stale.memory.export_manifestation_dict()
    monkeypatch.setitem(api.SESSION_STORE, "worker-test", stale)
    submitted = {"revision": 5, "grounding_story": corrected}
    context = {
        "manifestation_board": submitted,
        "recent_history": [{"speaker": "hero", "text": f"Here's what I heard. {corrected}"}],
    }
    _, resumed = api._get_or_restore_brain("worker-test", context, 6)
    assert resumed is not stale
    final = resumed.process_turn("Yes, please finish.")
    assert final["manifestation_board"]["grounding_story"] == corrected

    async def create_board(board, token):
        assert board["grounding_story"] == corrected
        return {"board_id": "test-board"}

    # Export can reach a different worker still holding an older, finalized copy.
    stale.is_finished = True
    monkeypatch.setitem(api.SESSION_STORE, "worker-test", stale)
    monkeypatch.setattr(api, "create_miro_manifestation_board", create_board)
    request = api.MiroCreateRequest(session_id="worker-test", board_data=final["manifestation_board"])
    assert asyncio.run(api.create_miro_board(request)).status_code == 200


def test_seven_observed_live_extraction_defects():
    # 1, 2, 3, 6: Multi-turn Riya->Ri, sister's Canada aspiration, Boss Ri->Studio Ri, meta-check
    b = HeroBrain()
    b._extract_insights_sync("Hi, I'm Riya. Actually wait — call me Ri, not Riya.", 1)
    assert b.manifestation_data["user_name"] == "Ri"

    b._extract_insights_sync("Also my sister wants to move to Canada in 2027, not me.", 2)
    assert "canada" not in (b.manifestation_data.get("pride_2027") or "").lower()

    b._extract_insights_sync("Don't call me Boss Ri, that sounds corporate. Call me Quiet Kiln Ri.", 3)
    assert b.manifestation_data["character_name"] == "Quiet Kiln Ri"
    b._extract_insights_sync("Actually no, just Studio Ri.", 4)
    assert b.manifestation_data["character_name"] == "Studio Ri"

    b._extract_insights_sync("Make sure Pondicherry is there, not Delhi or Goa.", 5)
    assert "make sure" not in (b.manifestation_data.get("movie_scene") or "").lower()

    # 4: Inability to visualize should NOT save as movie_scene
    b2 = HeroBrain({"user_name": "Sana"})
    b2.history.append({"speaker": "hero", "text": "What does a normal Tuesday scene look like in 2027?"})
    b2._extract_insights_sync("I honestly can't picture a dream day in 2027, my mind just goes blank.", 1)
    assert b2.manifestation_data["movie_scene"] == ""

    # 5: $10k MRR corrected to $5k MRR
    b3 = HeroBrain({"user_name": "Aarav"})
    b3._extract_insights_sync("In 2027 I want to grow it to $10k MRR and quit my day job.", 1)
    assert "$10k" in b3.manifestation_data["pride_2027"]
    b3._extract_insights_sync("Actually wait — $5k MRR and staying part-time consulting is what I really want, not quitting cold turkey.", 2)
    assert "$5k" in b3.manifestation_data["pride_2027"]

    # 6: Closing confirmation should NOT overwrite movie_scene
    b3.history.append({"speaker": "hero", "text": "What does a normal Tuesday scene look like?"})
    b3._extract_insights_sync("Yes, that feels completely true. Please finish.", 3)
    assert b3.manifestation_data["movie_scene"] == ""

    # 7: Hinglish alter-ego naming "Mera naam Studio Zoya rakh do" preserves real user_name
    b4 = HeroBrain()
    b4._extract_insights_sync("Hi Hero, mera naam Zoya hai.", 1)
    assert b4.manifestation_data["user_name"] == "Zoya"
    b4._extract_insights_sync("Mera naam Studio Zoya rakh do.", 2)
    assert b4.manifestation_data["user_name"] == "Zoya"
    assert b4.manifestation_data["character_name"] == "Studio Zoya"


def test_streaming_and_non_streaming_completion_parity(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        # Streaming path: mirror summary -> correction blocks close -> confirmation closes
        b_stream = HeroBrain({"user_name": "Aarav"})
        events = [ev async for ev in b_stream.stream_turn_async("Can we look at the mirror summary?")]
        done1 = next(ev["payload"] for ev in events if ev["event"] == "done")
        assert done1["is_finished"] is False
        assert b_stream.phase == "MIRROR"

        # Correction prevents premature closure
        events_corr = [ev async for ev in b_stream.stream_turn_async("Not quite, change it to 5k MRR.")]
        done_corr = next(ev["payload"] for ev in events_corr if ev["event"] == "done")
        assert done_corr["is_finished"] is False

        # Confirmation closes cleanly once
        events_done = [ev async for ev in b_stream.stream_turn_async("Yes, that feels completely true. Please finish.")]
        done_final = next(ev["payload"] for ev in events_done if ev["event"] == "done")
        assert done_final["is_finished"] is True
        assert done_final["hero_response"] == CEREMONIAL_CLOSE_STATEMENT

        # Non-streaming parity
        b_sync = HeroBrain({"user_name": "Aarav"})
        r1 = await b_sync.process_turn_async("Can we look at the mirror summary?")
        assert r1["is_finished"] is False
        r2 = await b_sync.process_turn_async("Not quite, change it to 5k MRR.")
        assert r2["is_finished"] is False
        r3 = await b_sync.process_turn_async("Yes, that feels completely true. Please finish.")
        assert r3["is_finished"] is True
        assert r3["hero_response"] == CEREMONIAL_CLOSE_STATEMENT

    asyncio.run(_run())


def test_quota_retry_delay_and_error_classification():
    # Daily quota 7273s must NOT be clamped to 30s
    body = '{"error": {"code": 429, "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}, {"retryDelay": "7273s"}]}}'
    kind = _record_provider_cooldown("gemini", 429, body_text=body)
    assert kind == "daily_quota"
    assert _PROVIDER_LAST_ERROR["gemini"]["cooldown_sec"] == 7273.0
    assert _PROVIDER_COOLDOWN_UNTIL["gemini"] > time.time() + 7000

    # Short RPM limit
    kind_rpm = _record_provider_cooldown("groq", 429, retry_after="12")
    assert kind_rpm == "rpm_limit"
    assert _PROVIDER_LAST_ERROR["groq"]["cooldown_sec"] == 12.0

    # Auth error
    kind_auth = _record_provider_cooldown("groq", 401)
    assert kind_auth == "auth_error"

    # Reset cooldowns after test
    _PROVIDER_COOLDOWN_UNTIL["gemini"] = 0.0
    _PROVIDER_COOLDOWN_UNTIL["groq"] = 0.0
