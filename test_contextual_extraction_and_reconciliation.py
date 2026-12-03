import asyncio

import brain as brain_mod
from brain import HeroBrain


def test_contextual_answers_without_temporal_keywords(monkeypatch):
    monkeypatch.setattr(brain_mod, "GEMINI_API_KEY", "")
    monkeypatch.setattr(brain_mod, "GROQ_API_KEY", "")

    # 1. Janvi's cricket/cousins answer to 2027 question without repeating "2027"
    b = HeroBrain({"user_name": "Janvi"})
    b.history.append({
        "speaker": "hero",
        "text": "As you look toward 2027, how would you like to balance your business with cricket and family?",
    })
    b._extract_insights_sync("Playing cricket and having fun with my cousins.", 1)
    assert "cricket" in b.manifestation_data["pride_2027"].lower()

    # 2. Short answer "More confidence." to "What do you want in 2027?"
    b2 = HeroBrain({"user_name": "Asha"})
    b2.history.append({"speaker": "hero", "text": "What do you want in 2027?"})
    b2._extract_insights_sync("More confidence.", 1)
    assert "confidence" in b2.manifestation_data["pride_2027"].lower()

    # 3. Future visualization fragment ("Reading at home.")
    b2.history.append({"speaker": "hero", "text": "What would your ideal afternoon look like?"})
    b2._extract_insights_sync("Reading at home.", 2)
    assert "reading" in b2.manifestation_data["movie_scene"].lower()

    # 4. Character name without explicit "call me" phrase
    b2.history.append({"speaker": "hero", "text": "What would you call that version of yourself?"})
    b2._extract_insights_sync("Balanced Me.", 3)
    assert b2.manifestation_data["character_name"] == "Balanced Me"

    # 5. Topic change after a manifestation question must NOT save into pride_2027
    b3 = HeroBrain({"user_name": "Rohan"})
    b3.history.append({"speaker": "hero", "text": "What do you want in 2027?"})
    b3._extract_insights_sync("Actually let's talk about something else for a minute.", 1)
    assert b3.manifestation_data["pride_2027"] == ""


def test_interruption_clears_unheard_question_and_reconciliation_recovers_missing():
    b = HeroBrain({"user_name": "Janvi"})
    b._last_substantive_question = "Where do you imagine yourself reading on a quiet afternoon?"
    # User interrupted before Hero reached the question
    b._prepare_turn_context("Wait hold on", was_interrupted=True, audio_duration_sec=1.0, interrupted_heard_text="A quiet afternoon with")
    assert b._last_substantive_question == ""

    # Board reconciliation recovers missed 2027 answer from history before mirror
    b2 = HeroBrain({"user_name": "Kiran"})
    b2.history = [
        {"speaker": "hero", "text": "Looking ahead to 2027, what would you like to change?"},
        {"speaker": "user", "text": "Taking Fridays off for painting."},
    ]
    assert b2.manifestation_data["pride_2027"] == ""
    b2.reconcile_board_before_mirror()
    assert "painting" in b2.manifestation_data["pride_2027"].lower()
