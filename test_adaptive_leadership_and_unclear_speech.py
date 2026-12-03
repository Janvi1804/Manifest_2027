import asyncio

import brain as brain_mod
from brain import HeroBrain


def test_unclear_stt_speech_requests_clarification_without_polluting_board(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        b = HeroBrain({"user_name": "Rahul"})
        b._extract_insights_sync("In 2026 I left my toxic job.", 1)
        before_board = dict(b.manifestation_data)

        # Garbled STT must trigger clarification, not invent emotion or update board
        res = await b.process_turn_async("Ya, ten no rato eletro, ora per cae la munturinante, pari cae la munturinante.")
        assert res["source"] == "clarification"
        assert "didn't quite catch" in res["hero_response"].lower() or "say that again" in res["hero_response"].lower()
        assert res["manifestation_board"]["pride_2026"] == before_board["pride_2026"]
        assert res["manifestation_board"]["pride_2027"] == ""

        # Streaming parity for garbled STT
        events = [ev async for ev in b.stream_turn_async("Ya, ten no rato eletro, ora per cae la munturinante, pari cae la munturinante.")]
        done = next(ev["payload"] for ev in events if ev["event"] == "done")
        assert done["source"] == "clarification"

    asyncio.run(_run())


def test_valid_hindi_hinglish_and_names_not_flagged_as_unclear():
    valid_inputs = [
        "Hi, I'm Rahul.",
        "2026 mein maine apni toxic agency job chhodi aur freelance design shuru kiya.",
        "2027 mein main apna boutique design studio banana chahti hoon, sirf 3 chill clients ke saath.",
        "मैं ज़ोया हूँ और मुझे शांत जीवन चाहिए।",
        "I want to focus on myself and building my personality.",
    ]
    for msg in valid_inputs:
        assert HeroBrain._is_unclear_or_garbled_speech(msg) is False


def test_adaptive_leadership_actions_and_date_grounding():
    b = HeroBrain({"user_name": "Rahul"})
    board = b.manifestation_data

    # 1. Session explanation request
    exp = b._assess_conversation_leadership("What this manifest 2027 is about, can you tell me that?", board)
    assert "EXPLAIN & INITIATE" in exp["action_line"]

    # 2. Explicit progression request
    prog = b._assess_conversation_leadership("Yeah, what is next?", board)
    assert "TRANSITION & INVITE" in prog["action_line"]

    # 3. Broad aspiration deepening
    broad = b._assess_conversation_leadership("I want to focus on myself and building my personality.", board)
    assert "DEEPEN ASPIRATION" in broad["action_line"]

    # 4. Anti-stagnation after repeated reflection + short agreement
    b.history = [
        {"speaker": "user", "text": "I quit my toxic job without a backup plan."},
        {"speaker": "hero", "text": "Leaving a toxic job takes real clarity."},
        {"speaker": "user", "text": "I was sleeping 2 hours a day."},
        {"speaker": "hero", "text": "That kind of toxic stress wears you down."},
        {"speaker": "user", "text": "Yes, you're right."},
    ]
    stag = b._assess_conversation_leadership("Yes, you're right.", board)
    assert "ADVANCE PAST REPETITION" in stag["action_line"]

    # 5. Relative date grounding in prompt
    prompt = b._build_llm_prompt("What about 2027?", {"label": "Reflective", "is_uncertain": True}, {"preferred_depth": "medium"})
    assert "Today's date:" in prompt
    assert "TRANSITION & INVITE" in prompt


def test_phase_synchronization_and_john_v_extraction(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        b = HeroBrain()
        r0 = await b.process_turn_async("")
        assert r0["stage_name"] == "OPEN"

        r1 = await b.process_turn_async("My name is John V.")
        assert r1["stage_name"] == "CONVERSATION"

        r2 = await b.process_turn_async("Financially it was a good year, but personally it was exhausting.")
        assert r2["manifestation_board"]["pride_2026"] != ""
        assert r2["stage_name"] == "REFLECTION"

        r3 = await b.process_turn_async("In 2027 I want more confidence.")
        assert "confidence" in r3["manifestation_board"]["pride_2027"].lower()
        assert r3["stage_name"] == "VISION"

    asyncio.run(_run())

