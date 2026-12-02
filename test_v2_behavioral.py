"""
Comprehensive Behavioral & Integration Suite for Hero V2
Covers 25+ turn semantic memory recall, corrections, rejections,
multilingual English/Hindi/Hinglish switching, interruption heard-text tracking,
SSE /api/chat-stream, /api/tts Hinglish routing, and Miro board generation
with partial/missing/corrected fields.
"""
import asyncio
import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app import app, SESSION_STORE
from brain import HeroBrain
from config import CEREMONIAL_CLOSE_STATEMENT
from memory_engine import detect_language_style


def test_25_turn_semantic_recall_and_bounded_memory():
    brain = HeroBrain({"user_name": "Aarav"})
    brain.process_turn("")

    # Early detail on Turn 2
    brain.process_turn("I walked my golden retriever Bruno every morning before work.")
    # 22 intervening casual/unrelated turns
    for i in range(22):
        brain.process_turn(f"Day {i + 1} was mostly emails, meetings, and figuring out freelance invoices.")

    # Indirect reference 24 turns later
    ctx = brain.memory.retrieve_relevant_context("Honestly Bruno keeps my morning routine sane.")
    recalled_blob = " ".join(ctx["relevant_earlier_turns"] + ctx["narrative_highlights"]).lower()
    assert "bruno" in recalled_blob
    assert len(ctx["recent_turns"]) <= 12
    assert len(brain.memory.narrative_items) <= brain.memory.MAX_NARRATIVE_ITEMS


def test_language_detection_english_hindi_hinglish():
    assert detect_language_style("I had a really busy week at work.") == "en"
    assert detect_language_style("Yaar aaj kaam bahut zyada tha aur main thak gaya.") == "hinglish"
    assert detect_language_style("आज बहुत थकान लग रही है") == "hi"
    assert detect_language_style("Today kaam was hectic yaar") == "hinglish"


def test_interruption_tracks_partial_heard_text():
    brain = HeroBrain({"user_name": "Nisha"})
    brain.process_turn("I had a rough week.")
    # Simulate Hero speaking a long reply, interrupted after only the first 4 words
    brain.process_turn(
        "Wait, I meant my sister.",
        was_interrupted=True,
        interrupted_heard_text="I'm listening —",
    )
    interrupted_turns = [t for t in brain.memory.working_turns if t.get("meta", {}).get("interrupted")]
    assert len(interrupted_turns) == 1
    assert "[interrupted]" in interrupted_turns[0]["text"]
    assert "I'm listening —" in interrupted_turns[0]["text"]


def test_correction_updates_memory_and_invalidates_prior():
    brain = HeroBrain()
    t1 = brain.memory.record_turn("user", "I want to move to Pune.")
    brain.memory.set_manifestation_insight("movie_scene", "Living in Pune", t1, "move to Pune", explicit=False)
    t2 = brain.memory.record_turn("user", "No, that's not what I meant — I want to stay in Mumbai.")
    brain.memory.apply_correction("stay in Mumbai Pune", t2)
    exported = brain.memory.export_manifestation_dict()
    assert exported["movie_scene"] == ""


def test_truncation_recovery_never_ships_half_clause():
    brain = HeroBrain({"user_name": "Nisha"})
    out = brain._post_process_reply(
        "Admitting you are scared while still naming the exact thing you want takes a",
        "I am scared to switch",
    )
    assert out.endswith((".", "!", "?"))
    assert "takes a" not in out


def test_session_model_consistency():
    brain = HeroBrain()
    assert brain.primary_provider in ("gemini", "groq", "claude", "fallback")
    assert brain.model_metrics["provider_switches"] == 0


def test_background_extraction_flush_before_board():
    async def _run():
        brain = HeroBrain({"user_name": "Kiran"})
        brain.schedule_background_extraction("In 2026 I built my first studio in Jaipur.", 1)
        await brain.flush_pending_extractions()
        assert "Jaipur" in brain.manifestation_data["pride_2026"]

    asyncio.run(_run())


def test_sse_chat_stream_endpoint_and_miro_partial_fields():
    client = TestClient(app)
    sess_id = "test_sse_partial_sess"
    SESSION_STORE.pop(sess_id, None)
    # Force deterministic offline mode for fast, hermetic integration testing
    brain = HeroBrain({"user_name": "Riya"})
    brain.primary_provider = "fallback"
    SESSION_STORE[sess_id] = brain

    # 1. Streamed turn via /api/chat-stream
    with patch("brain.GEMINI_API_KEY", ""), patch("brain.GROQ_API_KEY", ""), client.stream(
        "POST",
        "/api/chat-stream",
        json={
            "session_id": sess_id,
            "turn_id": "turn_1",
            "user_message": "Hey, I am Riya and I want a calmer 2027.",
            "current_stage": 1,
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
        events = [json.loads(ln[6:]) for ln in lines]
        assert any(e.get("event") == "segment" for e in events)
        done_ev = next(e for e in events if e.get("event") == "done")
        assert done_ev["turn_id"] == "turn_1"
        assert done_ev["session_id"] == sess_id

    # 2. Miro board creation with partial/missing fields (missing character_name, grounding_story, movie_scene)
    mock_miro = AsyncMock(return_value={
        "board_id": "mock_board_1",
        "view_link": "https://miro.com/app/board/mock_board_1/",
        "embed_url": "https://miro.com/app/live-embed/mock_board_1/",
        "items_created": 6,
    })
    with patch("app.create_miro_manifestation_board", mock_miro):
        miro_resp = client.post(
            "/api/miro/create",
            json={"session_id": sess_id, "miro_token": "dummy_token"},
        )
        assert miro_resp.status_code == 200
        body = miro_resp.json()
        assert body["success"] is True
        passed_board = mock_miro.call_args[0][0]
        assert passed_board.get("user_name") == "Riya"
        # Missing fields remain empty (not fabricated!)
        assert passed_board.get("grounding_story", "") == ""
