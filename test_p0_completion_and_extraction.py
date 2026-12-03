import asyncio
import time

import brain as brain_mod
from brain import HeroBrain, _record_provider_cooldown, _PROVIDER_COOLDOWN_UNTIL, _PROVIDER_LAST_ERROR
from config import CEREMONIAL_CLOSE_STATEMENT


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
