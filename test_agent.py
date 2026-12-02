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

    # Turn 4: Wrap up & confirm -> clean mirror + ceremonial close
    r4 = brain.process_turn("Let's wrap up and create my board.")
    assert r4["current_stage"] == 6
    r5 = brain.process_turn("Yes, ready.")
    assert r5["hero_response"] == CEREMONIAL_CLOSE_STATEMENT
    assert r5["is_finished"] is True
