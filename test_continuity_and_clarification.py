import asyncio

import brain as brain_mod
from brain import HeroBrain
from config import CEREMONIAL_CLOSE_STATEMENT


def test_clarification_flow_repeated_and_after_unclear_stt(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        b = HeroBrain({"user_name": "Janvi"})
        await b.process_turn_async("I spent 2026 building my business, financially good but personally exhausting.")
        await b.process_turn_async("In 2027 I want to play cricket and spend time with my cousins.")
        # Simulate Hero asking a visualization question
        b._finalize_turn("Where do you imagine yourself reading on a quiet afternoon?", "gemini", False, {"label": "Serene"}, {"wpm": 110})
        assert b._last_substantive_question == "Where do you imagine yourself reading on a quiet afternoon?"
        assert b._active_topic == "future_visualization"

        # 3. Intervening garbled STT must NOT overwrite _last_substantive_question or board
        r_unclear = await b.process_turn_async("I want to go with a veggie government is now.")
        assert r_unclear["source"] == "clarification"
        assert b._last_substantive_question == "Where do you imagine yourself reading on a quiet afternoon?"
        assert "veggie" not in (b.manifestation_data.get("pride_2027") or "").lower()

        # 1 & 4. Clarification during future visualization stays on topic and does not pollute board
        r_clar1 = await b.process_turn_async("What do you mean by this question? I cannot get it.")
        assert "home" in r_clar1["hero_response"].lower() or "where" in r_clar1["hero_response"].lower()
        assert "2026" not in r_clar1["hero_response"]
        assert "what do you mean" not in (b.manifestation_data.get("movie_scene") or "").lower()

        # 2. Repeated clarification request
        lead = b._assess_conversation_leadership("Could you ask that differently? I didn't get that.", b.manifestation_data)
        assert "CLARIFY PREVIOUS QUESTION" in lead["action_line"]
        assert "Where do you imagine yourself reading" in lead["action_line"]

    asyncio.run(_run())


def test_future_aspiration_not_grounding_and_phase_sync_parity(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        b_sync = HeroBrain({"user_name": "Janvi"})
        b_stream = HeroBrain({"user_name": "Janvi"})

        turns = [
            "I spent most of 2026 building my business. Financially it was good, but personally exhausting.",
            "I want to play cricket and spend time with my cousins in 2027.",
            "And afternoon is like reading at home in peace.",
        ]
        for msg in turns:
            rs = await b_sync.process_turn_async(msg)
            evs = [ev async for ev in b_stream.stream_turn_async(msg)]
            rd = next(ev["payload"] for ev in evs if ev["event"] == "done")
            assert rs["stage_name"] == rd["stage_name"]
            assert rs["manifestation_board"]["grounding_story"] == ""
            assert rs["stage_name"] != "GROUNDING"

    asyncio.run(_run())


def test_context_specific_visualization_fallback_and_complete_journey(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    async def _run():
        b = HeroBrain()
        await b.process_turn_async("Hey, I'm Janvi.")
        await b.process_turn_async("In 2026 I built my business and missed family time.")
        await b.process_turn_async("In 2027 I want calm evenings and cricket with cousins.")
        b._active_topic = "future_visualization"
        r_read = await b.process_turn_async("My ideal afternoon would involve reading.")
        assert "sitting on your mind" not in r_read["hero_response"].lower()
        assert "where" in r_read["hero_response"].lower() or "picture" in r_read["hero_response"].lower()

        await b.process_turn_async("Let's call that version Balanced Janvi.")
        await b.process_turn_async("Back in college I led our sports club while keeping top grades.")
        assert b.manifestation_data["grounding_story"] != ""
        await b.process_turn_async("Can we look at the mirror summary?")
        r_done = await b.process_turn_async("Yes, that feels true. Please finish.")
        assert r_done["is_finished"] is True
        assert r_done["hero_response"] == CEREMONIAL_CLOSE_STATEMENT

    asyncio.run(_run())
