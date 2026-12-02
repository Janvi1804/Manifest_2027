"""
Live Conversation & Streaming Latency Evaluation Harness (Hero V2)

Usage:
  python eval_live_v2.py           # Offline deterministic smoke check (no external API)
  python eval_live_v2.py --live    # Live LLM + TTS latency & 20-turn conversation evals
"""
import argparse
import asyncio
import json
import statistics
import time
from typing import Any, Dict, List

from brain import HeroBrain
from config import GEMINI_API_KEY, GROQ_API_KEY


SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "1_casual_22_turns_no_manifestation_push",
        "turns": [
            "Hey Hero, just wanted to chat for a bit.",
            "Work has been super hectic this month.",
            "Yeah, mostly product launches and endless Slack pings.",
            "Haha true, my coffee intake is basically an IV drip.",
            "Do you ever feel like weekends vanish in 5 minutes?",
            "Anyway, I tried baking sourdough yesterday.",
            "It came out slightly flat like a frisbee.",
            "Haha yeah, still tasted okay with butter though.",
            "I'm thinking of taking next Friday off.",
            "Maybe just reading on the terrace.",
            "Do you think taking random days off helps burnout?",
            "Fair point, unplugging completely is the hard part.",
            "Also my friend Kabir is visiting from Bangalore.",
            "We haven't met since college!",
            "Yeah, 6 years goes by fast.",
            "I don't really want to talk about work goals today.",
            "Let's stick to fun stuff — any movie vibe you'd recommend?",
            "Nice, something light sounds good.",
            "Wait, remember earlier I mentioned Kabir?",
            "He's the one who got me into trekking.",
            "Alright, I think I'll head out and prep for dinner.",
            "Talk later!",
        ],
    },
    {
        "name": "2_hinglish_multilingual_switch_20_turns",
        "turns": [
            "Hey, I'm Rohan.",
            "Yaar iss saal kaafi ups and downs rahe.",
            "March mein maine apna pehla freelance project liya tha.",
            "Starting mein thoda dar lag raha tha ki manage hoga ya nahi.",
            "Lekin client ko kaam pasand aaya.",
            "Phir August mein thoda burnout feel hua.",
            "Tumhe kya lagta hai, freelance mein boundaries kaise rakhte hain?",
            "Haan sahi baat hai, weekends block karna zaroori hai.",
            "Kabhi kabhi lagta hai full-time job zyada safe thi.",
            "Pata nahi 2027 mein kya karunga.",
            "No, I don't want to visualize a dream day right now.",
            "Bas aaj thoda rant karne ka mann tha.",
            "Actually subah walk pe jaana helps a lot.",
            "Meri sister Meera bhi bolti hai routine rakho.",
            "Haha haan, woh meri unofficial manager hai.",
            "2027 mein bas steady clients chahiye, zyada drama nahi.",
            "Aur shaam ko 7 baje laptop band.",
            "Wait, maine pehle bataya tha na ki March mein kya hua tha?",
            "Haan wahi confidence wapas chahiye.",
            "Chalo wrap up karte hain, summarize kar do.",
        ],
    },
    {
        "name": "3_corrections_uncertainty_and_direct_questions_20_turns",
        "turns": [
            "Hi Hero, I'm Priya.",
            "I don't know what I want from 2027 honestly.",
            "Everyone keeps asking me about 5-year plans.",
            "What do you think — is it okay not to have a big goal?",
            "Okay, that actually takes some pressure off.",
            "Last year I moved from Delhi to Pune for a job.",
            "Wait no, that's not what I meant — I moved for family, the job came later.",
            "Yeah, people assume it was all career-driven.",
            "I'm kinda skeptical about manifestation stuff tbh.",
            "Does talking like this actually change anything?",
            "Fair, I appreciate you being honest about being an AI.",
            "Honestly, my proudest thing lately was just learning to cook.",
            "Nothing fancy, just dal chawal without burning it.",
            "Haha yeah, small wins.",
            "I don't want to talk about my old college days though.",
            "Anyway, next year I just want to feel less rushed.",
            "Maybe join a weekend pottery class in Pune.",
            "Remember why I said I originally moved to Pune?",
            "Right, family first.",
            "Let's wrap up and see the summary.",
        ],
    },
    {
        "name": "4_storytelling_and_emotional_nuance_20_turns",
        "turns": [
            "Hey, I'm Dev.",
            "This year I finally launched my small coffee cart.",
            "It took 8 months of permits and waiting.",
            "There was a week in July where it rained nonstop and zero customers came.",
            "I genuinely thought about packing it up.",
            "My dad came by with a thermos of chai and just sat with me.",
            "We didn't even talk much, just watched the rain.",
            "Next morning the sun came out and a whole office crowd lined up.",
            "It taught me patience I didn't know I had.",
            "Now I'm thinking of adding cold brew bottles next summer.",
            "Though scaling scares me a little.",
            "What would you watch out for if you were me?",
            "Good point on cash flow before equipment.",
            "Sometimes I miss the steady paycheck though.",
            "Haha yeah, corporate coffee was terrible compared to mine.",
            "In 2027 I'd love a tiny permanent corner shop.",
            "With warm wood tables and acoustic music.",
            "Wait, who did I say sat with me in the rain in July?",
            "Yeah, I want to make him proud too.",
            "Alright, let's summarize and close.",
        ],
    },
    {
        "name": "5_pure_hindi_and_hinglish_mixed_20_turns",
        "turns": [
            "नमस्ते Hero, मैं अनन्या हूँ।",
            "आज बहुत थकान लग रही है।",
            "ऑफिस में लगातार तीन मीटिंग्स थीं।",
            "Hinglish mein bolun toh dimaag bilkul fry ho gaya hai.",
            "Kya tumhe lagta hai roz itna kaam karna normal hai?",
            "Haan, mujhe bhi lagta hai break lena padega.",
            "Pichle mahine maine painting dobara shuru ki thi.",
            "Bahut sukoon mila usse.",
            "Par time hi nahi milta weekdays mein.",
            "Mujhe apni boss ke baare mein baat nahi karni.",
            "Bas apni creativity wapas chahiye.",
            "2027 mein shayad ek chhoti art exhibition rakhun.",
            "Thoda dar lagta hai ki log kya sochenge.",
            "Par try toh karna banta hai na?",
            "Haha bilkul, perfection wait karne se kuch nahi hota.",
            "Meri friend Rhea bhi art karti hai.",
            "Hum dono weekend pe sketch karte hain.",
            "Yaad hai maine pichle mahine kya shuru kiya tha?",
            "Haan wahi continue rakhna hai.",
            "Bas itna hi, wrap up karte hain.",
        ],
    },
]


async def run_eval(live: bool) -> None:
    print(f"=== HERO V2 CONVERSATION & LATENCY EVAL (live={live}) ===")
    if live and not (GEMINI_API_KEY or GROQ_API_KEY):
        print("BLOCKED: Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")
        return

    all_ttft: List[float] = []
    all_total: List[float] = []
    results = []

    for sc in SCENARIOS:
        brain = HeroBrain()
        q_count = 0
        turns_out = []
        for idx, u_msg in enumerate(sc["turns"], 1):
            t0 = time.perf_counter()
            ttft_ms = None
            if live:
                final_payload = None
                async for ev in brain.stream_turn_async(u_msg):
                    if ev.get("event") == "segment" and ttft_ms is None:
                        ttft_ms = ev.get("ttft_ms")
                    elif ev.get("event") == "done":
                        final_payload = ev["payload"]
                total_ms = round((time.perf_counter() - t0) * 1000, 1)
                reply = (final_payload or {}).get("hero_response", "")
                src = (final_payload or {}).get("source", "unknown")
            else:
                res = brain.process_turn(u_msg)
                total_ms = round((time.perf_counter() - t0) * 1000, 1)
                reply = res["hero_response"]
                src = res["source"]

            if ttft_ms is not None:
                all_ttft.append(ttft_ms)
            all_total.append(total_ms)
            if reply.strip().endswith("?"):
                q_count += 1
            turns_out.append({"turn": idx, "user": u_msg, "hero": reply, "src": src, "ttft_ms": ttft_ms, "total_ms": total_ms})

        q_rate = round(q_count / max(1, len(sc["turns"])), 2)
        results.append({"scenario": sc["name"], "turns": len(sc["turns"]), "question_rate": q_rate, "sample_tail": turns_out[-3:]})
        print(f"[{sc['name']}] turns={len(sc['turns'])} | question_rate={q_rate} | model_switches={brain.model_metrics['provider_switches']}")

    if all_total:
        p95 = sorted(all_total)[max(0, int(len(all_total) * 0.95) - 1)]
        print(f"TOTAL_MS median={statistics.median(all_total):.1f}ms | p95={p95:.1f}ms")
    if all_ttft:
        p95_ttft = sorted(all_ttft)[max(0, int(len(all_ttft) * 0.95) - 1)]
        print(f"TTFT_MS median={statistics.median(all_ttft):.1f}ms | p95={p95_ttft:.1f}ms")

    with open("eval_v2_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Saved eval_v2_report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run against configured live LLM APIs")
    args = parser.parse_args()
    asyncio.run(run_eval(live=args.live))
