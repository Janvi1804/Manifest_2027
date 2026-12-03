"""
42+ Unseen Semantic Extraction, Name, Correction, Indirect Recall & Concurrency Suite
"""
import asyncio
from brain import HeroBrain


def test_name_extraction_english_hindi_hinglish_and_guards():
    # Valid explicit introductions
    assert HeroBrain._extract_name("Hi, main Rohan hoon.") == "Rohan"
    assert HeroBrain._extract_name("Mera naam Ananya hai.") == "Ananya"
    assert HeroBrain._extract_name("मैं कबीर हूँ") == "कबीर"
    assert HeroBrain._extract_name("Am Sana.") == "Sana"
    assert HeroBrain._extract_name("Call me John V") == "John V"

    # Must NEVER treat arbitrary short statements or questions as names
    assert HeroBrain._extract_name("Where?") is None
    assert HeroBrain._extract_name("Where are you from?") is None
    assert HeroBrain._extract_name("Not much.", asked_for_name=False, is_first_turn=False) is None
    assert HeroBrain._extract_name("Just work.", asked_for_name=False, is_first_turn=False) is None

    # Bare name accepted ONLY when asked for name or turn 1
    assert HeroBrain._extract_name("Meera.", asked_for_name=True) == "Meera"
    assert HeroBrain._extract_name("Vikram", is_first_turn=True) == "Vikram"


def test_42_semantic_extraction_cases():
    # Each case: (utterance, prev_hero, expected_nonempty_fields, expected_empty_fields)
    cases = [
        # 1-6: Positive aspirations
        ("In 2027 I want to launch my design studio.", "", {"pride_2027"}, set()),
        ("Next year I hope to feel calmer at work.", "", {"pride_2027"}, set()),
        ("2027 mein mujhe ek peaceful routine chahiye.", "", {"pride_2027"}, set()),
        ("I want to build steady retainer clients next year.", "", {"pride_2027"}, set()),
        ("For 2027 I want to publish my first short story book.", "", {"pride_2027"}, set()),
        ("Next year I want to run a half marathon.", "", {"pride_2027"}, set()),

        # 7-12: Negative preferences (must NOT become pride_2027)
        ("I do not want to start a business in 2027.", "", set(), {"pride_2027"}),
        ("I don't want toxic overtime next year.", "", set(), {"pride_2027"}),
        ("I never want to work weekends again in 2027.", "", set(), {"pride_2027"}),
        ("Mujhe 2027 mein corporate job nahi chahiye.", "", set(), {"pride_2027"}),
        ("I don't want to move cities next year.", "", set(), {"pride_2027"}),
        ("I definitely do not want another burnout year.", "", set(), {"pride_2027"}),

        # 13-17: Third-person aspirations (must NOT become user's pride_2027)
        ("My sister wants to become a doctor in 2027.", "", set(), {"pride_2027"}),
        ("My brother hopes to move to Canada next year.", "", set(), {"pride_2027"}),
        ("My friend wants to open a bakery in 2027.", "", set(), {"pride_2027"}),
        ("My colleague plans to switch teams next year.", "", set(), {"pride_2027"}),
        ("My mom wants to travel more in 2027.", "", set(), {"pride_2027"}),

        # 18-20: Mixed third-person + first-person (explicit user goal counts)
        ("My sister wants to study abroad, and I want to launch my studio in 2027.", "", {"pride_2027"}, set()),
        ("My friend is switching jobs, and my goal for 2027 is peaceful mornings.", "", {"pride_2027"}, set()),
        ("My dad retired last year, and I hope to buy my own studio next year.", "", {"pride_2027"}, set()),

        # 21-25: Hypotheticals (must NOT become pride_2027 or movie_scene)
        ("If I had a billion dollars in 2027 I'd buy an island, haha.", "", set(), {"pride_2027", "movie_scene"}),
        ("Suppose I won the lottery next year, I would buy five sports cars.", "", set(), {"pride_2027"}),
        ("If I were a movie star I'd live in Malibu.", "", set(), {"pride_2027", "movie_scene"}),
        ("If only we had 48 hours a day, haha.", "", set(), {"pride_2027"}),
        ("I'd buy a yacht on Mars if I could, lol.", "", set(), {"pride_2027"}),

        # 26-29: Sarcasm & failure-only (must NOT become pride_2026)
        ("Yeah sure, failing my 2026 project was my greatest achievement.", "", set(), {"pride_2026"}),
        ("Best day ever when my laptop broke right before the 2026 demo.", "", set(), {"pride_2026"}),
        ("I failed my exam in 2026.", "", set(), {"pride_2026"}),
        ("I messed up my pitch last year.", "", set(), {"pride_2026"}),

        # 30-33: Questions (must NOT populate aspiration/scene/pride)
        ("What's your honest take on my 2027 plan?", "", set(), {"pride_2027"}),
        ("Should I switch jobs next year?", "", set(), {"pride_2027"}),
        ("What did I achieve in 2026?", "", set(), {"pride_2026"}),
        ("Where do you see me in 2027?", "", set(), {"pride_2027"}),

        # 34-37: Ordinary past events & immediate today wishes (must NOT become future scene/2027 goal)
        ("I had coffee this morning before going to work.", "", set(), {"movie_scene"}),
        ("Yesterday I ate pasta and went to sleep early.", "", set(), {"movie_scene"}),
        ("I want to take a quick nap today.", "", set(), {"pride_2027"}),
        ("Right now I just want some chai.", "", set(), {"pride_2027"}),

        # 38-42: Future scenes, nicknames & grounding stories
        ("In 2027 I imagine sipping coffee on a quiet balcony at 8 AM.", "What does a normal scene look like?", {"movie_scene"}, set()),
        ("Sitting in my sunlit studio sketching with music on.", "Picture a normal Tuesday in 2027.", {"movie_scene"}, set()),
        ("Let us call her Captain Sana.", "", {"character_name"}, set()),
        ("Back in college I ran our night canteen solo during exam week.", "", {"grounding_story"}, set()),
        ("In 2026 I launched my first small coffee cart and kept it going.", "", {"pride_2026"}, set()),
    ]

    passed = 0
    for idx, (text, prev_hero, must_fill, must_empty) in enumerate(cases, 1):
        b = HeroBrain({"user_name": "Tester"})
        if prev_hero:
            b.history.append({"speaker": "hero", "text": prev_hero})
        b._extract_insights_sync(text, 1)
        bd = b.manifestation_data
        ok = all(bool(bd.get(f)) for f in must_fill) and all(not bd.get(f) for f in must_empty)
        if ok:
            passed += 1
        else:
            print(f"CASE {idx} FAILED: {text!r} -> {bd}")

    accuracy = passed / len(cases)
    assert accuracy >= 0.95, f"Extraction accuracy {passed}/{len(cases)} ({accuracy:.1%}) < 95%"


def test_complete_correction_preserves_replacement_and_unrelated_fields():
    b = HeroBrain({"user_name": "Rohan"})
    b._extract_insights_sync("In 2026 I shipped our mobile app on time.", 1)
    b._extract_insights_sync("In 2027 I want to move to Pune.", 2)
    assert "Pune" in b.manifestation_data["pride_2027"]

    b._extract_insights_sync("No, that's not what I meant — I want to stay in Mumbai.", 3)
    assert "Pune" not in b.manifestation_data["pride_2027"]
    assert "Mumbai" in b.manifestation_data["pride_2027"]
    # Unrelated valid field preserved
    assert "mobile app" in b.manifestation_data["pride_2026"]


def test_indirect_concept_memory_recall_without_keyword_overlap():
    b = HeroBrain({"user_name": "Aarav"})
    b.memory.record_turn("user", "I walk my golden retriever Bruno every morning before work.")
    for i in range(16):
        b.memory.record_turn("user", f"Turn {i}: regular updates about client invoices.")
    # Indirect reference: "pet" + "animal" without saying "Bruno" or "retriever"
    ctx = b.memory.retrieve_relevant_context("Honestly taking care of my pet keeps me sane.")
    recalled = " ".join(ctx["relevant_earlier_turns"]).lower()
    assert "bruno" in recalled


def test_concurrent_session_isolation():
    async def _run():
        brains = [HeroBrain({"user_name": f"User{i}"}) for i in range(4)]
        results = await asyncio.gather(
            *[
                b.process_turn_async(f"In 2026 I built project_{i} and want peace_{i} in 2027.")
                for i, b in enumerate(brains)
            ]
        )
        for i, res in enumerate(results):
            bd = res["manifestation_board"]
            assert bd["user_name"] == f"User{i}"
            assert f"project_{i}" in bd["pride_2026"]
            for j in range(4):
                if j != i:
                    assert f"project_{j}" not in bd["pride_2026"]

    asyncio.run(_run())
