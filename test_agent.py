"""
Hero V2 Verification & Behavioral Test Suite
Replaces legacy stage/bridge workflow assertions with conversation-first checks.
"""
from brain import HeroBrain
from emotion_engine import EmotionEngine
from prosody_engine import ProsodyEngine
from config import CEREMONIAL_CLOSE_STATEMENT


def test_emotion_context_and_uncertainty():
    ee = EmotionEngine()
    # Idiomatic "lost" about future is confusion, NOT grief/bereavement
    res_lost = ee.analyze("Honestly I feel totally lost about 2027 right now.")
    assert res_lost["primary_emotion"] == "confused_crossroads"

    # Real bereavement is grief
    res_grief = ee.analyze("I lost my father and cried for months, the grief hurts")
    assert res_grief["primary_emotion"] == "grief_loss_regret"

    # Empty/neutral carries uncertainty flag
    res_empty = ee.analyze("")
    assert res_empty["is_uncertain"] is True


def test_prosody_no_unsupported_assumptions():
    pe = ProsodyEngine()
    # Short answer must NOT be falsely flagged as high hesitation
    short_res = pe.analyze_utterance("Yes.", audio_duration_sec=0.0)
    assert short_res["disfluency_score"] == 0.0
    assert short_res["audio_measured"] is False
    assert short_res["wpm"] == 0.0

    # Devanagari Hindi words are counted properly
    hi_res = pe.analyze_utterance("मैं अभी थोड़ा सोच रहा हूँ", audio_duration_sec=2.0)
    assert hi_res["word_count"] >= 4
    assert hi_res["audio_measured"] is True


def test_conversation_first_no_forced_interview():
    brain = HeroBrain({"user_name": "Janvi"})
    # Turn 1: Opening
    r1 = brain.process_turn("")
    assert "Janvi" in r1["hero_response"]
    assert r1["is_finished"] is False

    # Turn 2: Uncertainty -> should NOT force a scripted "which area: work, health, peace?" interview
    r2 = brain.process_turn("I don't know what I want next year.")
    assert "which one feels closest" not in r2["hero_response"].lower()
    assert r2["hero_response"].strip()

    # Turn 3: Rejection -> respected immediately
    r3 = brain.process_turn("I don't want to talk about 2026.")
    assert "2026" in " ".join(brain.memory.rejected_topics).lower()
    assert r3["hero_response"].strip()

    # Turn 4: An early wrap-up invites one last real story and respects an explicit exit.
    r4 = brain.process_turn("Let's wrap up and create my board.")
    assert not r4["is_finished"] and "already done" in r4["hero_response"]
    r5 = brain.process_turn("Please finish anyway.")
    assert r5["hero_response"].endswith(CEREMONIAL_CLOSE_STATEMENT)
    assert r5["is_finished"] is True
    assert r5["manifestation_board"]["partial"] is True


def test_extraction_guards_negative_and_ordinary_events():
    brain = HeroBrain({"user_name": "Aarav"})
    brain._extract_insights_sync("I do not want to start a business in 2027.", 1)
    assert brain.manifestation_data["pride_2027"] == ""

    brain._extract_insights_sync("I had coffee this morning before going to work.", 2)
    assert brain.manifestation_data["movie_scene"] == ""

    brain._extract_insights_sync("I failed my project in 2026.", 3)
    assert brain.manifestation_data["pride_2026"] == ""

    brain._extract_insights_sync("I want to take a break today.", 4)
    assert brain.manifestation_data["pride_2027"] == ""


def test_readiness_and_confirmation_guards():
    for phrase in (
        "I am not ready for my manifestation board.",
        "I don't want to finish yet.",
        "Yes, but that is wrong.",
        "Please change it first.",
        "I'm not sure about that.",
    ):
        brain = HeroBrain({"user_name": "Sana"})
        brain.phase = "MIRROR"
        brain.mirror_text_sent = True
        res = brain.process_turn(phrase)
        assert res["is_finished"] is False, f"Premature close on: {phrase}"
