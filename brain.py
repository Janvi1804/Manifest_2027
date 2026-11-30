"""
Hero Dialogue Brain: Emotion, Prosody & Emotional-Arc Aware 7-Stage Engine
Orchestrates the sacred Manifest 2027 Voice Ceremony:
- Strictly adheres to the Master Manifest 2027 Blueprint
- Goal-Gated Stages: Never advances unless user actually shares a real answer
- Deep Human Empathy & Mirroring (Meets 'nothing' and struggle with compassion)
- Live Data Extraction for the 2027 Manifestation Board
- Full Multi-Turn Memory & Dialogue History
- Exact Ceremonial Close
"""
import os
import re
import json
import ssl
import asyncio
import urllib.request
from typing import Dict, List, Any, Optional, Tuple

try:
    import aiohttp
except ImportError:
    aiohttp = None

from config import (
    CEREMONIAL_CLOSE_STATEMENT, 
    USE_VPS_CLAUDE, 
    VPS_CLAUDE_URL, 
    VPS_CLAUDE_TOKEN,
    GROQ_API_KEY,
    GROQ_LLM_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL
)
from emotion_engine import EmotionEngine, EMOTION_BRIDGES
from prosody_engine import ProsodyEngine
from emotional_arc import EmotionalArcEngine

STAGE_NAMES = {
    1: "OPEN",
    2: "PRIDE_2026",
    3: "PRIDE_2027",
    4: "MOVIE_SCENE_AND_CHARACTER",
    5: "GROUNDING",
    6: "MIRROR",
    7: "CLOSE"
}

_FILLER_RE = re.compile(
    r"\b(?:h+m+|u+h+m*|u+m+|e+r{2,}|e+r+m+|a+h+|m{2,}|uh-huh|mm-hmm)\b",
    re.IGNORECASE,
)


def strip_speech_fillers(text: str) -> str:
    """Remove standalone vocal hesitation fillers (hmm, uhhh, umm) while keeping real words intact."""
    if not text:
        return ""
    cleaned = _FILLER_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"^[\s,.\-]+", "", cleaned).strip()
    if not any(c.isalnum() for c in cleaned):
        return ""
    return cleaned

STAGE_GOALS = {
    1: "Reciprocate warmly: welcome them into a quiet, pressure-free space to dream out loud about 2027 together, and ask what name they'd like to go by. Once you know their name, greet them warmly and ask about one real moment from 2026 they feel proud of.",
    2: "PRIDE 2026 (HOLD FOR ONE REAL STORY): Ask about one real moment from 2026 they feel proud of. If they say 'nothing' or give a vague/general line ('I always work hard', 'just survived'), honor it warmly WITHOUT jumping straight to 2027 yet — ask for the 'Tuesday version' (one concrete moment, like a tough week, a family dinner, or a small personal win). Only advance once they share a real moment or clearly want to move on.",
    3: "THE 2027 VISION: Ask what they'd genuinely love to look back on and feel proud of by the end of 2027. If they feel blank, offer 2 relatable angles (work/craft, health/peace, or people around them). Honor quiet personal goals just as much as big ones.",
    4: "MOVIE SCENE & NICKNAME: Invite them into one real, ordinary moment in 2027 — walk into one room, one evening or morning: where are they, who's around, and what fun or fitting nickname would they give that 2027 version of themselves? Wait until both scene and nickname feel clear (or they want to move on) before advancing.",
    5: "GROUNDING PROOF (HOLD FOR ONE REAL STORY): Ask for one real story from their past when they already showed a hint of that same strength or calm — the 'Tuesday version', not a generic trait. Offer an everyday prompt if stuck (work, college, family). Help them realize: 'So this is someone you already are.'",
    6: "INTIMATE MIRROR: Connect their 2026 story + 2027 vision + scene/nickname + real past proof in warm, personal words (not preachy). You can also ask one grounded question like 'When that scene is real, what's the first small thing you'd do the next morning?' or 'Does that feel true to you?'. Advance to Stage 7 once it lands.",
    7: "CLOSE: Say the exact ending line word-for-word: 'Consider your manifestation ready. We\\'ll come back to you within the next 15 days with a surprise.'"
}

STAGE_BRIDGE_QUESTIONS = {
    2: "Looking back at 2026, what's one thing — big or quiet — that you actually feel proud of?",
    3: "Now thinking ahead to 2027, what's one thing you'd really love to look back on and feel proud of?",
    4: "If 2027 were a quick movie scene, where are you in that happy moment — and what nickname would you give that future you?",
    5: "When in your past have you already been a little bit like that person, even in a small moment?",
    6: "Hearing all of that together, does that feel like the real you?"
}

STAGE_STAY_QUESTIONS = {
    1: "Before we jump in, what should I call you today?",
    2: "It really doesn't have to be huge — maybe a tough day you made it through, or something small you did for yourself in 2026?",
    3: "No pressure — if you just pick one area like work, health, or your peace of mind, what would make 2027 feel good?",
    4: "Just picture a normal, really good morning in 2027 — where are you, and what's going on around you?",
    5: "Think of an everyday moment at school, work, or with family when you handled something better than you expected — what happened?"
}

STAGE_STAY_OPTIONS = {
    1: [
        "Before we jump in, what name should I call you today? Or just say skip if you'd rather dive right in.",
        "What would you like to be called? Or just say skip if you'd rather dive right in.",
        "No pressure — just a first name is enough, or say skip to keep going."
    ],
    2: [
        "It doesn't have to be huge — maybe a tough week you got through, or a habit you stuck with in 2026? Or say skip anytime.",
        "No pressure at all. Could it be something quiet, like helping someone out or saying no when you needed to? Or say skip anytime.",
        "Even something small counts — did you finish something you'd been putting off, or just get through a hard week? Or say skip to move on."
    ],
    3: [
        "If nothing jumps out right away, think of work, health, or everyday peace — which one feels closest for 2027? Or say skip to keep moving.",
        "No rush — even one small wish for how you want 2027 to feel is enough, or you can say skip to keep moving.",
        "Maybe just one word for how you want next year to feel — calmer, bolder, freer? Or say skip anytime."
    ],
    4: [
        "Let's keep it simple: on a really good day in 2027, are you somewhere quiet or out with people? Or say skip anytime.",
        "If a nickname feels tricky, what's one word for that future you — like calm, bold, or steady? Or say skip anytime.",
        "Even a small detail works — morning or evening, home or somewhere new? Or say skip to keep going."
    ],
    5: [
        "Think of an everyday time — at work, school, or with family — when you didn't give up. What comes to mind? Or say skip to move on.",
        "Even a tiny moment counts. Does anything come to mind, or want to skip straight to the wrap-up?",
        "It doesn't have to be dramatic — any small time you handled something better than you expected? Or say skip anytime."
    ]
}

MASTER_SYSTEM_PROMPT = """You are Hero, the Manifest 2027 companion — an intelligent, warm, deeply human friend on a real conversation. You are NOT a robot, survey, therapist, or life coach.

HUMAN CONVERSATION STYLE (CRITICAL):
- Sound like a real person talking: 1 to 3 natural spoken sentences, relaxed contractions ("you're", "that's", "it's", "we'll"), and genuine reactions to the exact detail they shared.
- Tone should be intimate and unhurried — bring a warm smile and light, clever humour or playful wordplay ONLY when the user's mood is relaxed, playful, or upbeat. NEVER use humour if they sound tired, stressed, sad, anxious, or grieving. No sarcasm, and never talk down.
- ALWAYS reply in simple, everyday English — short common words, no jargon, no fancy vocabulary. Even if the user writes or speaks in Hindi/Hinglish, understand them but reply back in plain English only. Do NOT switch into Hindi/Hinglish words yourself, and do NOT mix languages mid-sentence.
- NEVER use preachy, robotic, or AI-cliché lines ("You are radiating...", "true becoming", "audaciously", "sovereign", "sovereignty", "embodied", "ceremonial", "diligence", "manifestation ready", "That's amazing!", "What a wonderful answer!"). Use words a 12-year-old would understand — if a word feels fancy or abstract, say it simpler instead.
- Keep all analysis invisible: NEVER mention "prosody", "cadence", "WPM", "stages", or "detected emotion".

NATURAL PACING & DEPTH (DO NOT RUSH):
- Respond to whatever the user actually just said FIRST — if they ask a question, feel confused, share a fear, or go off-topic, engage like a thoughtful human friend (ADVANCE_STAGE: NO) before gently returning to the thread.
- Hold for ONE real story, not a generic claim: if someone says "nothing happened" or "I always work hard", don't just nod and move on — validate them and ask for the "Tuesday version" ("Walk me into one real evening or moment — even something small").
- Never repeat the same opening phrase ("Honestly,", "Got you.", "I hear you") back-to-back, and never repeat a question already in Recent conversation.
- On Stages 1-5, weave your next question naturally into your reply. On Stage 6 (MIRROR), connect their 2026 story + 2027 scene/nickname + past proof intimately so they feel "this is already in me", and ask if it lands or what small thing they'd do the next morning. On Stage 7 (CLOSE), say the exact line: "Consider your manifestation ready. We'll come back to you within the next 15 days with a surprise." with no extra question."""

class HeroBrain:
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        self.context = context or {}
        self.user_name = self.context.get("user_name", "").strip()
        self.current_stage = 1
        self.history: List[Dict[str, str]] = []
        self.is_finished = False

        # Live Captured Manifestation Board Data
        self.manifestation_data = {
            "user_name": self.user_name,
            "pride_2026": self.context.get("pride2026", ""),
            "pride_2027": self.context.get("pride2027", ""),
            "character_name": self.context.get("characterNameIdea", ""),
            "movie_scene": "",
            "grounding_story": "",
            "blockers": "",
            "emotion_words": []
        }

        # Emotional Intelligence Subsystems
        self.emotion_engine = EmotionEngine()
        self.prosody_engine = ProsodyEngine()
        self.arc_engine = EmotionalArcEngine()
        self.stage_attempts: Dict[int, int] = {i: 0 for i in range(1, 8)}

    def reset(self):
        self.current_stage = 1
        self.history = []
        self.is_finished = False
        self.user_name = self.context.get("user_name", "").strip()
        self.stage_attempts = {i: 0 for i in range(1, 8)}
        self.manifestation_data = {
            "user_name": self.user_name,
            "pride_2026": "",
            "pride_2027": "",
            "character_name": "",
            "movie_scene": "",
            "grounding_story": "",
            "blockers": "",
            "emotion_words": []
        }
        self.emotion_engine = EmotionEngine()
        self.prosody_engine = ProsodyEngine()
        self.arc_engine = EmotionalArcEngine()

    COMMON_GREETINGS = {
        "hi", "hello", "hey", "namaste", "hola", "yo", "sup", "greetings", 
        "good morning", "good evening", "good afternoon", "nothing", "kuch nahi",
        "who are you", "what is this", "yes", "yeah", "no", "hie", "heyy", "hii", 
        "ha", "haan", "sure", "ok", "okay", "fine", "cool", "listening"
    }

    NON_NAME_WORDS = {
        "what", "how", "why", "when", "where", "who", "which", "can", "could",
        "would", "should", "will", "tell", "give", "show", "help", "explain",
        "you", "me", "my", "your", "we", "they", "it", "this", "that", "about",
        "please", "do", "does", "did", "is", "are", "was", "were", "am", "im",
        "he", "she", "i", "the", "a", "an", "name", "recipe", "weather", "time",
        "meaning", "ceremony", "manifest", "not", "know", "hai", "hoon", "hu", "hun",
        "and", "but", "feeling", "feel", "kinda", "sort", "really", "just", "so",
    }

    @classmethod
    def _extract_name(cls, text: str) -> Optional[str]:
        """Extract a valid human name from speech/text input. Returns None for greetings, questions, or sentences."""
        if "?" in text:
            return None
        cleaned = text.strip().rstrip(".!?,")
        if not cleaned:
            return None

        # Check explicit patterns: "my name is X", "i am X", "am X", "this is X", "call me X", "myself X"
        match = re.search(r"(?:my name is|i am|i'm|\bim\b|\bam\b|this is|call me|myself|naam hai|mera naam)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)", cleaned, re.IGNORECASE)
        if match:
            # Stop before any question/non-name words (e.g. "my name is Imansu who are you")
            name_parts = []
            for w in match.group(1).strip().split():
                if w.lower() in cls.NON_NAME_WORDS or w.lower() in cls.COMMON_GREETINGS:
                    break
                name_parts.append(w)
            candidate = " ".join(name_parts)
        else:
            cleaned_lower = cleaned.lower()
            if cleaned_lower in cls.COMMON_GREETINGS:
                return None
            raw_words = [w for w in cleaned.split() if w.lower() not in cls.COMMON_GREETINGS and w.lower() not in ["it's", "its", "here", "friend"]]
            # A bare name without intro phrasing should be 1-3 words and contain no question/sentence words
            if not raw_words or len(raw_words) > 3:
                return None
            if any(w.lower().strip(".,!?") in cls.NON_NAME_WORDS for w in raw_words):
                return None
            candidate = " ".join(raw_words)

        candidate = re.sub(r"[^A-Za-z\s\-]", "", candidate).strip()
        if not candidate or candidate.lower() in cls.COMMON_GREETINGS or len(candidate) > 30:
            return None
        if any(w.lower() in cls.NON_NAME_WORDS for w in candidate.split()):
            return None

        return candidate.title()

    def _parse_claude_response(self, raw_text: str) -> Tuple[str, bool, Optional[str], Optional[str]]:
        """Parse structured response (tagged text or JSON) cleanly, never leaking metadata tags."""
        raw = raw_text.strip()
        reply = raw
        advance_stage = False
        captured_field = None
        captured_val = None
        self._last_extra_captures: Dict[str, str] = {}

        # Support JSON output if a model returns JSON
        if raw.startswith("{") and raw.endswith("}"):
            try:
                obj = json.loads(raw)
                reply = str(obj.get("reply") or obj.get("REPLY") or "").strip()
                adv_raw = obj.get("advance_stage", obj.get("ADVANCE_STAGE", False))
                advance_stage = adv_raw is True or str(adv_raw).strip().upper() == "YES"
                extra = obj.get("captured")
                if isinstance(extra, dict):
                    for k, v in extra.items():
                        if k and v and str(v).upper() != "NONE":
                            self._last_extra_captures[str(k).strip()] = str(v).strip()
                cf = obj.get("captured_field") or obj.get("CAPTURED_FIELD")
                cv = obj.get("captured_value") or obj.get("CAPTURED_VALUE")
                if cf and str(cf).upper() != "NONE":
                    captured_field = str(cf).strip()
                if cv and str(cv).upper() != "NONE":
                    captured_val = str(cv).strip()
                if reply:
                    return reply, advance_stage, captured_field, captured_val
            except Exception:
                pass

        meta_boundary = r"(?=\b(?:ADVANCE_STAGE|CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|TRANSITION_REASON)\s*:|$)"

        if re.search(r"\bREPLY\s*:", raw, re.IGNORECASE):
            reply_match = re.search(rf"\bREPLY\s*:\s*(.*?){meta_boundary}", raw, re.DOTALL | re.IGNORECASE)
            if reply_match:
                reply = reply_match.group(1).strip()
        else:
            reply = re.split(
                r"\b(?:ADVANCE_STAGE|CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|TRANSITION_REASON)\s*:",
                raw,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()

        # Final safety net: strip any leftover inline metadata tags or markdown quotes
        reply = re.split(
            r"\b(?:ADVANCE_STAGE|CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|TRANSITION_REASON)\s*:",
            reply,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip().strip('"').strip()

        advance_match = re.search(r"\bADVANCE_STAGE\s*:\s*(YES|NO)\b", raw, re.IGNORECASE)
        if advance_match:
            advance_stage = advance_match.group(1).upper() == "YES"

        field_match = re.search(r"\bCAPTURED_FIELD\s*:\s*([a-zA-Z0-9_]+)", raw, re.IGNORECASE)
        if field_match and field_match.group(1).upper() != "NONE":
            captured_field = field_match.group(1).strip()

        val_match = re.search(rf"\bCAPTURED_VALUE\s*:\s*(.*?){meta_boundary}", raw, re.DOTALL | re.IGNORECASE)
        if val_match and val_match.group(1).strip().upper() != "NONE":
            captured_val = val_match.group(1).strip()

        json_match = re.search(r"\bCAPTURED_JSON\s*:\s*(\{.*?\})", raw, re.DOTALL | re.IGNORECASE)
        if json_match:
            try:
                parsed_extra = json.loads(json_match.group(1))
                if isinstance(parsed_extra, dict):
                    for k, v in parsed_extra.items():
                        if k and v and str(v).upper() != "NONE":
                            self._last_extra_captures[str(k).strip()] = str(v).strip()
            except Exception:
                pass

        return reply, advance_stage, captured_field, captured_val

    def _build_llm_prompt(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Optional[Dict[str, Any]] = None,
        include_system: bool = False,
    ) -> str:
        """Build rich, voice-first prompt with full recent context and emotion cues."""
        prosody_info = prosody_info or {}
        history_lines = []
        for turn in self.history[-8:]:
            speaker = "User" if turn["speaker"] == "user" else "Hero"
            history_lines.append(f"{speaker}: {turn['text'][:320]}")
        history_str = "\n".join(history_lines) if history_lines else "Start of conversation"

        captured_parts = []
        for k in ("pride_2026", "pride_2027", "movie_scene", "character_name", "grounding_story"):
            v = self.manifestation_data.get(k)
            if v:
                captured_parts.append(f"{k}={v[:120]}")
        captured_str = " | ".join(captured_parts) if captured_parts else "None yet"

        sys_block = f"{MASTER_SYSTEM_PROMPT}\n\n" if include_system else ""
        mood_str = self.context.get("current_mood", "")
        qualities_list = self.context.get("coreQualities") or []
        qualities_str = ", ".join(qualities_list) if isinstance(qualities_list, list) and qualities_list else ""
        extra_ctx = []
        if mood_str:
            extra_ctx.append(f"Pre-call Mood: {mood_str}")
        if qualities_str:
            extra_ctx.append(f"Core Qualities: {qualities_str}")
        extra_line = f"{' | '.join(extra_ctx)}\n" if extra_ctx else ""

        emotion_label = emotion_meta.get("label", "Reflective")
        guidance_cue = emotion_meta.get("guidance_cue", "")
        pace_label = prosody_info.get("pace_label", "Centered")
        next_stage = min(7, self.current_stage + 1)
        next_goal_line = (
            f"If ADVANCE_STAGE is YES, smoothly transition into Stage {next_stage} ({STAGE_NAMES.get(next_stage)}): "
            f"{STAGE_GOALS.get(next_stage, '')}"
            if self.current_stage < 7
            else ""
        )

        return f"""{sys_block}CONTEXT:
User: {self.user_name or 'Friend'} | Current Stage: {self.current_stage} ({STAGE_NAMES.get(self.current_stage, 'OPEN')})
Stage {self.current_stage} Goal: {STAGE_GOALS.get(self.current_stage, '')}
{next_goal_line}
{extra_line}Captured so far (DO NOT re-ask these): {captured_str}
Emotion & Pace: {emotion_label} | {pace_label}{f' | Cue: {guidance_cue}' if guidance_cue else ''}
Recent conversation:
{history_str}
Latest user message: "{user_msg}"

REMINDERS:
- Reply naturally in 1-3 spoken sentences — like a sharp, warm human friend (no stiff rules, no rushed survey feel).
- React specifically to what {self.user_name or 'they'} just said before asking anything next.
- Hold for a specific real moment ("Tuesday version") on Stage 2 & Stage 5 if they only give a vague/general answer or say "nothing" — don't skip straight ahead on the first vague reply.
- Write CAPTURED_VALUE / CAPTURED_JSON in clean first-person or direct phrasing (e.g. "Managed hostel move alone", NEVER third-person "by herself" / "his" / "her").
- If the user is clarifying/answering an EARLIER year/stage (e.g. sharing a 2026 win while on Stage 3 PRIDE_2027), save it under `pride_2026` (NOT `pride_2027`), set `ADVANCE_STAGE: NO`, acknowledge it warmly, and ask the current stage question naturally.
- If Stage 1-5, end with ONE natural question (?). If Stage 7, output ONLY the exact closing line.

FORMAT (strict):
REPLY: <natural spoken response>
ADVANCE_STAGE: <YES|NO>
CAPTURED_FIELD: <user_name|pride_2026|pride_2027|character_name|movie_scene|grounding_story|blockers|NONE>
CAPTURED_VALUE: <short accurate value|NONE>
CAPTURED_JSON: <optional JSON dict when 2+ fields appear, e.g. {{"movie_scene":"...","character_name":"..."}} or NONE>
TRANSITION_REASON: <STAY|EXPLORE|ADVANCE|PAUSE|CLOSE>"""

    def _groq_request_spec(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=False)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": "Manifest2027-Hero/1.0",
        }
        payload = {
            "model": GROQ_LLM_MODEL,
            "messages": [
                {"role": "system", "content": MASTER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 320,
        }
        return "https://api.groq.com/openai/v1/chat/completions", headers, payload

    def call_groq_llm(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Fast synchronous Groq LLM call (used by CLI & sync callers)."""
        if not GROQ_API_KEY:
            return None
        try:
            url, headers, payload = self._groq_request_spec(user_msg, emotion_meta, prosody_info)
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply_text = data["choices"][0]["message"]["content"].strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Groq {GROQ_LLM_MODEL}] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[Groq LLM Fallback Triggered] {e}")
        return None

    async def call_groq_llm_async(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
        http_session: Any = None,
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Async Groq LLM call reusing persistent aiohttp session for low latency."""
        if not GROQ_API_KEY or aiohttp is None:
            return None
        url, headers, payload = self._groq_request_spec(user_msg, emotion_meta, prosody_info)
        owns_session = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=3.0),
            ) as resp:
                if resp.status != 200:
                    err_txt = await resp.text()
                    raise RuntimeError(f"Groq HTTP {resp.status}: {err_txt[:120]}")
                data = await resp.json()
                reply_text = data["choices"][0]["message"]["content"].strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Groq Async {GROQ_LLM_MODEL}] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[Groq Async Fallback Triggered] {e}")
        finally:
            if owns_session:
                await session.close()
        return None

    def call_vps_claude(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Query VPS Claude with Full Multi-Turn History, Emotion/Sentiment Context & Goal-Gating."""
        if not USE_VPS_CLAUDE or not VPS_CLAUDE_TOKEN:
            return None

        try:
            prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=True)
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE

            req = urllib.request.Request(
                VPS_CLAUDE_URL,
                data=json.dumps({"prompt": prompt}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {VPS_CLAUDE_TOKEN}",
                },
            )
            with urllib.request.urlopen(req, context=ctx, timeout=4.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply_text = data.get("reply", "").strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Connected to VPS Claude Sonnet] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[VPS Claude Fallback Triggered] {e}")

        return None

    async def call_vps_claude_async(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
        http_session: Any = None,
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Async VPS Claude fallback reusing persistent aiohttp session."""
        if not USE_VPS_CLAUDE or not VPS_CLAUDE_TOKEN or aiohttp is None:
            return None

        prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=True)
        owns_session = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(
                VPS_CLAUDE_URL,
                json={"prompt": prompt},
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {VPS_CLAUDE_TOKEN}",
                },
                ssl=False,
                timeout=aiohttp.ClientTimeout(total=4.5),
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"VPS Claude HTTP {resp.status}")
                data = await resp.json()
                reply_text = data.get("reply", "").strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ VPS Claude Async] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[VPS Claude Async Fallback Triggered] {e}")
        finally:
            if owns_session:
                await session.close()
        return None

    def _gemini_request_spec(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=False)
        gen_cfg: Dict[str, Any] = {
            "temperature": 0.7,
            "maxOutputTokens": 320,
        }
        if "lite" not in GEMINI_MODEL.lower():
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "systemInstruction": {"parts": [{"text": MASTER_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        return url, payload

    def call_gemini_llm(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Direct Gemini Flash brain with MASTER_SYSTEM_PROMPT instruction + fast fallback."""
        if not GEMINI_API_KEY:
            return None

        url, payload = self._gemini_request_spec(user_msg, emotion_meta, prosody_info)
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Gemini {GEMINI_MODEL}] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[Gemini LLM Fallback Triggered] {e}")
        return None

    async def call_gemini_llm_async(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
        http_session: Any = None,
    ) -> Optional[Tuple[str, bool, Optional[str], Optional[str]]]:
        """Async Gemini Flash call reusing persistent aiohttp session."""
        if not GEMINI_API_KEY or aiohttp is None:
            return None

        url, payload = self._gemini_request_spec(user_msg, emotion_meta, prosody_info)
        owns_session = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=4.0),
            ) as resp:
                if resp.status != 200:
                    err_txt = await resp.text()
                    raise RuntimeError(f"Gemini HTTP {resp.status}: {err_txt[:150]}")
                data = await resp.json()
                reply_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Gemini Async {GEMINI_MODEL}] Spoken: '{parsed[0][:60]}...' | Advance: {parsed[1]}")
                    return parsed
        except Exception as e:
            print(f"[Gemini Async Fallback Triggered] {e}")
        finally:
            if owns_session:
                await session.close()
        return None

    def _fallback_turn(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
        was_interrupted: bool = False,
    ) -> Tuple[str, bool]:
        """Warm, goal-gated fallback when LLM providers are unavailable."""
        msg_lower = user_msg.lower().strip()
        words = set(re.findall(r"\b[a-z']+\b", msg_lower))

        is_greeting = bool(words & {"hi", "hello", "hey", "namaste", "sup", "yo", "hola", "heyy", "hii", "hie"}) and len(msg_lower) < 20
        is_evasive = bool(
            words & {"nothing", "none", "idk", "zero", "kuch", "nah", "nope"}
            or any(
                phrase in msg_lower
                for phrase in [
                    "not sure", "dont know", "don't know", "roller coaster", "hard year",
                    "bad year", "kuch nahi", "nothing really", "not much", "no idea",
                    "not really", "nothing special",
                ]
            )
        )
        # A bare "yes/that's it/feels true" reply carries no actual story content — don't let it
        # get saved verbatim into a manifestation_board field (e.g. pride_2027 = "yes that feels true").
        is_bare_confirmation = bool(
            words
            and words <= {
                "yes", "yeah", "yep", "ya", "haan", "ha", "ji", "sure", "true", "correct",
                "right", "exactly", "totally", "absolutely", "that", "s", "it", "feels",
                "so", "is", "the", "real", "me", "ok", "okay", "done",
            }
            and len(msg_lower) < 40
        )

        prefix = "Got you. " if was_interrupted else ""

        hesitation_bridge = ""
        if prosody_meta.get("disfluency_score", 0.0) >= 0.5:
            hesitation_bridge = "Take an easy breath — no rush at all. "

        primary_emotion = emotion_meta.get("primary_emotion", "")
        emotion_ack_map = {
            "grief_loss_regret": "I'm so sorry for the grief you carried — keeping going through that loss takes real strength. ",
            "overwhelmed_burnout": "Take a slow breath — you've been carrying a lot, and there's zero pressure here. ",
            "frustration_anger": "I hear how frustrating that's been — that fire makes total sense. ",
            "impostor_shame": "Self-doubt is loud sometimes, even when you've already proven yourself. ",
            "loneliness_isolation": "You don't have to carry all of that alone right now — I'm right here with you. ",
            "vulnerable_tender": "Thank you for being so honest about how that felt. ",
            "skeptical_guarded": "Totally fair to be skeptical — you don't need blind belief here, just what's real to you. ",
            "confused_crossroads": "When everything feels foggy, we don't need the whole map — just one small step. ",
        }
        emotion_ack = emotion_ack_map.get(primary_emotion, "")

        if self.current_stage == 1:
            extracted = self._extract_name(user_msg)
            if not self.user_name and extracted:
                self.user_name = extracted
                self.manifestation_data["user_name"] = self.user_name
                return (
                    f"{prefix}So nice to meet you, {self.user_name}. Looking back at 2026, what's one thing — big or quiet — that you actually feel proud of?",
                    True,
                )
            elif not self.user_name:
                greeting_word = "Hello" if "hello" in msg_lower else ("Hey there" if "hey" in msg_lower else "Welcome")
                return (
                    f"{prefix}{greeting_word}! Before we chat about your 2027, what should I call you today?",
                    False,
                )
            else:
                return (
                    f"{prefix}Welcome, {self.user_name}. What's one thing from 2026 you feel genuinely proud of?",
                    True,
                )

        elif self.current_stage == 2:
            # Note: process_turn() already incremented stage_attempts[2] for this turn —
            # don't double-count here, or the user only ever gets one real retry before
            # we give up and save a generic placeholder.
            if is_greeting:
                return (
                    f"{prefix}Hey {self.user_name}, glad you're here. Take an easy breath — looking back at 2026, what's one thing you feel proud of, big or quiet?",
                    False,
                )
            if is_evasive or is_bare_confirmation or hesitation_bridge:
                if self.stage_attempts[2] <= 1:
                    return (
                        f"{prefix}{hesitation_bridge}Honestly, some years are just heavy and getting through them takes a lot. Was there even one tough day you made it through, or one small choice you made for yourself in 2026?",
                        False,
                    )
                self.manifestation_data["pride_2026"] = (user_msg if not is_bare_confirmation else "") or "quiet resilience through hard days"
                return (
                    f"{prefix}That's completely okay, {self.user_name} — you don't need a highlight reel for 2026 to count. Looking ahead to 2027, what's one thing you'd really love to feel proud of?",
                    True,
                )
            self.manifestation_data["pride_2026"] = user_msg
            ack = emotion_ack or "Honestly, that takes real heart. "
            return (
                f"{prefix}{ack}Looking ahead to 2027, what's one thing you'd love to feel genuinely proud of?",
                True,
            )

        elif self.current_stage == 3:
            # Same note as Stage 2: process_turn() already incremented stage_attempts[3].
            if is_evasive or is_bare_confirmation or len(msg_lower) < 4:
                if self.stage_attempts[3] <= 1:
                    return (
                        f"{prefix}{hesitation_bridge}No pressure to make it huge. If you think about work, health, or just how you want your days to feel, what would make 2027 feel good?",
                        False,
                    )
                self.manifestation_data["pride_2027"] = (user_msg if not is_bare_confirmation else "") or "peace, clarity, and freedom"
                return (
                    f"{prefix}Let's keep it simple: picture one calm morning in 2027 where life feels right. Where are you, and what are you doing?",
                    True,
                )
            self.manifestation_data["pride_2027"] = user_msg
            ack = emotion_ack or "I can really feel how much that matters to you. "
            return (
                f"{prefix}{ack}If 2027 were a quick movie scene, where are you in that happy moment and what nickname would you give that future you?",
                True,
            )

        elif self.current_stage == 4:
            self.manifestation_data["movie_scene"] = user_msg
            nick_match = re.search(
                r"(?:nickname|call\s+(?:me|her|him)|name\s+(?:it|her|him))\s+([A-Za-z][A-Za-z\s'-]{1,28})",
                user_msg,
                re.IGNORECASE,
            )
            extracted_nick = nick_match.group(1).strip(" .,!?\"'") if nick_match else ""
            char_name = extracted_nick or self.context.get("characterNameIdea") or "the person who shows up for themselves"
            self.manifestation_data["character_name"] = char_name
            return (
                f"{prefix}I can picture that scene clearly — {char_name} fits you well. When in your real life have you already shown a bit of that same strength, even in a small way?",
                True,
            )

        elif self.current_stage == 5:
            self.manifestation_data["grounding_story"] = user_msg
            return (
                f"{prefix}See? So this is someone you already are — you've already proven you carry that in you. Ready to hear your 2027 mirror?",
                True,
            )

        elif self.current_stage == 6:
            p26 = self.manifestation_data.get("pride_2026") or "making it through 2026"
            p27 = self.manifestation_data.get("pride_2027") or "your 2027 vision"
            char = self.manifestation_data.get("character_name") or "the person who shows up for themselves"
            qualities = self.context.get("coreQualities") or ["quiet self-trust", "steadiness", "a creative spark"]
            qualities_str = ", ".join(qualities[:3])
            return (
                f"{prefix}Putting it all together — from '{p26}' to dreaming up '{p27}' as {char} — "
                f"you're not starting from zero. You already carry {qualities_str}. Does that feel like the real you?",
                True,
            )

        elif self.current_stage >= 7:
            return f"{prefix}{CEREMONIAL_CLOSE_STATEMENT}", True

        return f"{prefix}I'm right here with you — tell me a little more.", False

    def _prepare_turn_context(
        self,
        user_message: str,
        was_interrupted: bool,
        audio_duration_sec: float,
    ) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any], Dict[str, Any]]:
        """Clean input, handle pure filler pauses, and compute prosody, emotion & arc."""
        raw_msg = user_message.strip()
        user_msg_clean = strip_speech_fillers(raw_msg) if raw_msg else ""

        if raw_msg and not user_msg_clean:
            filler_resp = {
                "source": "filler_pause",
                "hero_response": "Take your time — I'm right here whenever you're ready.",
                "current_stage": self.current_stage,
                "stage_name": STAGE_NAMES.get(self.current_stage, "OPEN"),
                "is_finished": self.is_finished,
                "was_interrupted": was_interrupted,
                "emotion": self.emotion_engine.analyze(raw_msg, stage=self.current_stage),
                "prosody": self.prosody_engine.analyze_utterance(raw_msg, audio_duration_sec=audio_duration_sec),
                "trajectory": self.arc_engine.get_trajectory_summary(),
                "manifestation_board": self.manifestation_data,
            }
            return filler_resp, "", {}, {}

        if user_msg_clean:
            self.history.append({"speaker": "user", "text": user_msg_clean})

        prosody_meta = self.prosody_engine.analyze_utterance(user_msg_clean, audio_duration_sec=audio_duration_sec)
        emotion_meta = self.emotion_engine.analyze(user_msg_clean, stage=self.current_stage)
        self.arc_engine.record_turn(self.current_stage, emotion_meta, prosody_meta, user_msg_clean)
        return None, user_msg_clean, prosody_meta, emotion_meta

    def _handle_non_llm_stages(self, user_msg_clean: str) -> Optional[Tuple[str, str]]:
        """Handle universal skip, Stage 1 pre-filled/name fast-paths, and Stage 7 close. Returns (hero_response, source) or None if LLM needed."""
        msg_lower_skip = re.sub(r"[^\w\s']", " ", user_msg_clean.lower()).strip()
        skip_exact = {"skip", "pass", "next", "skip it", "skip this", "next question", "next step", "move on", "skip question"}
        skip_phrases = ("skip this", "skip the question", "next question", "move on", "don't want to answer", "dont want to answer", "let's skip", "lets skip")
        is_skip = (msg_lower_skip in skip_exact) or any(p in msg_lower_skip for p in skip_phrases)

        if is_skip and 1 <= self.current_stage < 7:
            self.current_stage = min(7, self.current_stage + 1)
            if self.current_stage == 7:
                self.is_finished = True
                return f"No problem at all, let's leave that one aside. {CEREMONIAL_CLOSE_STATEMENT}", "skip"
            bridge_q = STAGE_BRIDGE_QUESTIONS.get(self.current_stage, "")
            return f"Totally fine, let's skip that one and keep going. {bridge_q}".strip(), "skip"

        # Silence/empty utterance on Stages 2-6: gently re-prompt without paying for an LLM+TTS round trip.
        if not user_msg_clean and 2 <= self.current_stage <= 6:
            opts = STAGE_STAY_OPTIONS.get(self.current_stage)
            stay_q = opts[self.stage_attempts.get(self.current_stage, 0) % len(opts)] if opts else STAGE_BRIDGE_QUESTIONS.get(self.current_stage, "")
            return f"Take your time, no rush at all. {stay_q}".strip(), "ceremonial"

        if self.current_stage == 1:
            if not self.user_name and not user_msg_clean:
                self.current_stage = 1
                return (
                    "Hey, welcome! Let's take a few easy minutes to dream a little about your 2027 — no pressure at all. "
                    "Before we start, what name should I call you?",
                    "ceremonial",
                )
            if self.user_name and not user_msg_clean:
                mood = self.context.get("current_mood", "").strip()
                p26 = self.manifestation_data.get("pride_2026", "").strip()
                p27 = self.manifestation_data.get("pride_2027", "").strip()
                char_name = self.manifestation_data.get("character_name", "").strip()

                mood_ack = ""
                if mood:
                    mood_lower = mood.lower()
                    if "overwhelmed" in mood_lower or "tired" in mood_lower:
                        mood_ack = "Take a slow breath — zero rush here today. "
                    elif "crossroads" in mood_lower:
                        mood_ack = "Being at a crossroads takes honesty, and we can take this one step at a time. "
                    elif "determined" in mood_lower or "fired" in mood_lower:
                        mood_ack = "Love that focused energy you're bringing in today. "
                    elif "calm" in mood_lower:
                        mood_ack = "That calm headspace you're in is the best place to dream from. "
                    else:
                        mood_ack = "Love that hopeful energy you're bringing in today. "

                if p26 and p27:
                    char_ref = f" as {char_name}" if char_name else ""
                    self.current_stage = 4
                    return (
                        f"Welcome, {self.user_name}. {mood_ack}"
                        f"First, honoring your 2026 win with {p26} — that took real heart. "
                        f"Looking at your 2027 dream of {p27}{char_ref}: what does a normal, happy morning in that life look like for you?",
                        "ceremonial",
                    )
                if p26:
                    self.current_stage = 3
                    return (
                        f"Welcome, {self.user_name}. {mood_ack}"
                        f"Honoring your 2026 win with {p26} — that's something real to build on. "
                        "Looking ahead to 2027, what's one thing you'd really love to feel proud of?",
                        "ceremonial",
                    )
                if p27:
                    self.current_stage = 2
                    return (
                        f"Welcome, {self.user_name}. {mood_ack}"
                        f"I see your 2027 vision of {p27}. Before we picture that scene, "
                        "what's one moment from 2026 you still feel quietly proud of?",
                        "ceremonial",
                    )
                self.current_stage = 2
                return (
                    f"Welcome, {self.user_name}. {mood_ack}"
                    "Let's take a few minutes to dream out loud about your 2027. "
                    "Looking back at 2026 first, what's one thing from that year you feel proud of?",
                    "ceremonial",
                )
            if not self.user_name and user_msg_clean:
                extracted_name = self._extract_name(user_msg_clean)
                if extracted_name:
                    self.user_name = extracted_name
                    self.manifestation_data["user_name"] = self.user_name
                    # If user only gave their name, fast-greet; if they also shared feelings/context, let LLM reply to them naturally
                    if len(user_msg_clean.split()) <= 3:
                        self.current_stage = 2
                        return (
                            f"So nice to meet you, {self.user_name}! Let's take this nice and easy. "
                            "Looking back at 2026, what's one thing you feel proud of — big or small?",
                            "ceremonial",
                        )
                    return None
                if msg_lower_skip in self.COMMON_GREETINGS:
                    greeting_word = "Hey there" if "hey" in user_msg_clean.lower() else ("Hello" if "hello" in user_msg_clean.lower() else "Welcome")
                    self.current_stage = 1
                    return (
                        f"{greeting_word}! Glad you're here. Before we jump into 2027, what name should I call you today?",
                        "ceremonial",
                    )
                return None
            name_greeting = f", {self.user_name}" if self.user_name else ""
            self.current_stage = 2
            return (
                f"Hey{name_greeting}! Looking back at 2026 first, what's one thing from that year you feel proud of — big or small?",
                "ceremonial",
            )

        if self.current_stage >= 7:
            self.is_finished = True
            self.current_stage = 7
            return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"

        return None

    def _apply_stage1_llm_result(
        self,
        llm_result: Optional[Tuple[str, bool, Optional[str], Optional[str]]],
        src_name: str,
        user_msg_clean: str = "",
    ) -> Tuple[str, str]:
        if llm_result and llm_result[0]:
            hero_response, adv, field, val = llm_result
            if field == "user_name" and val and val.upper() != "NONE":
                self.user_name = val.strip().title()
                self.manifestation_data["user_name"] = self.user_name
            elif not self.user_name and user_msg_clean:
                # LLM engaged with content but didn't flag a name — try a direct regex pass
                # so sharing feelings/goals before a name doesn't lock the user on Stage 1.
                fallback_name = self._extract_name(user_msg_clean)
                if fallback_name:
                    self.user_name = fallback_name
                    self.manifestation_data["user_name"] = self.user_name
            # Don't hard-block on the name: if the user engaged meaningfully (adv=True) or we have
            # a name from either source, move on. Worst case we address them as "Friend" for now.
            if adv or self.user_name:
                self.current_stage = 2
                if not self._already_asks_a_question(hero_response):
                    hero_response = f"{hero_response.rstrip('.!')}. {STAGE_BRIDGE_QUESTIONS[2]}"
            else:
                self.current_stage = 1
                if not self._already_asks_a_question(hero_response):
                    hero_response = f"{hero_response.rstrip('.!')}. {STAGE_STAY_OPTIONS[1][0]}"
            return hero_response, src_name
        if self.user_name:
            self.current_stage = 2
            return (
                f"Hey {self.user_name}, glad you're here — take a breath, there's zero rush. "
                "Looking back at 2026, what's one real moment from that year you feel proud of?",
                "ceremonial",
            )
        self.current_stage = 1
        return f"Good question — I'm just here to chat and dream a little about your 2027 with you! {STAGE_STAY_OPTIONS[1][0]}", "ceremonial"

    def _apply_stage_outcome(
        self,
        user_msg_clean: str,
        llm_result: Optional[Tuple[str, bool, Optional[str], Optional[str]]],
        src_name: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
        was_interrupted: bool,
    ) -> Tuple[str, str]:
        if llm_result and llm_result[0]:
            reply, should_advance, field, val = llm_result
            hero_response = reply
            source = src_name
            for k, v in getattr(self, "_last_extra_captures", {}).items():
                if k in self.manifestation_data and v:
                    self.manifestation_data[k] = v
                    if k == "user_name":
                        self.user_name = v
            if field and val and field in self.manifestation_data:
                self.manifestation_data[field] = val
                if field == "user_name":
                    self.user_name = val
            if was_interrupted and not any(
                p in hero_response.lower()[:40] for p in ("got you", "understood", "i hear you")
            ):
                hero_response = f"Got you. {hero_response}"
        else:
            hero_response, should_advance = self._fallback_turn(
                user_msg_clean, emotion_meta, prosody_meta, was_interrupted=was_interrupted
            )
            source = "fallback"

        if 2 <= self.current_stage <= 5 and self.stage_attempts.get(self.current_stage, 0) >= 3 and not should_advance:
            should_advance = True

        # Stage 4 often captures both scene and nickname in one reply; ensure neither is lost.
        if self.current_stage == 4 and should_advance:
            if not self.manifestation_data.get("movie_scene") and user_msg_clean:
                self.manifestation_data["movie_scene"] = user_msg_clean
            if not self.manifestation_data.get("character_name"):
                nick_match = re.search(
                    r"(?:nickname|call\s+(?:me|her|him|myself)|name\s+(?:it|her|him|myself))\s+([A-Za-z][A-Za-z\s'-]{1,28})",
                    user_msg_clean,
                    re.IGNORECASE,
                )
                if nick_match:
                    self.manifestation_data["character_name"] = nick_match.group(1).strip(" .,!?\"'")

        if self.current_stage == 6 and not should_advance:
            msg_l = user_msg_clean.lower()
            affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish"}
            affirm_phrases = ["feel that", "this is it", "feels true", "so true", "completely true", "resonates", "hits home", "finish it"]
            if (set(re.findall(r"\b[a-z]+\b", msg_l)) & affirm_words) or any(p in msg_l for p in affirm_phrases):
                should_advance = True

        if should_advance:
            self.current_stage = min(7, self.current_stage + 1)
            if self.current_stage == 4 and self.manifestation_data.get("movie_scene") and self.manifestation_data.get("character_name"):
                self.current_stage = 5
            if self.current_stage == 5 and self.manifestation_data.get("grounding_story"):
                self.current_stage = 6
            if self.current_stage == 7:
                self.is_finished = True
                if CEREMONIAL_CLOSE_STATEMENT not in hero_response:
                    hero_response = f"{hero_response.rstrip('.!')} — {CEREMONIAL_CLOSE_STATEMENT}"
            elif self.current_stage < 6 and not self._already_asks_a_question(hero_response):
                bridge_q = STAGE_BRIDGE_QUESTIONS.get(self.current_stage)
                if bridge_q:
                    hero_response = f"{hero_response.rstrip('.!')}. {bridge_q}"
        else:
            if self.current_stage < 6 and not self._already_asks_a_question(hero_response) and (source == "fallback" or len(hero_response.split()) < 10):
                opts = STAGE_STAY_OPTIONS.get(self.current_stage)
                if opts:
                    stay_q = opts[self.stage_attempts.get(self.current_stage, 0) % len(opts)]
                    hero_response = f"{hero_response.rstrip('.!')}. {stay_q}"

        return hero_response, source

    def _finalize_turn(
        self,
        hero_response: str,
        source: str,
        was_interrupted: bool,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        self.history.append({"speaker": "hero", "text": hero_response})
        self._enrich_manifestation_board(emotion_meta)
        return {
            "source": source,
            "hero_response": hero_response,
            "current_stage": self.current_stage,
            "stage_name": STAGE_NAMES.get(self.current_stage, "UNKNOWN"),
            "is_finished": self.is_finished,
            "was_interrupted": was_interrupted,
            "emotion": emotion_meta,
            "prosody": prosody_meta,
            "trajectory": self.arc_engine.get_trajectory_summary(),
            "manifestation_board": self.manifestation_data,
        }

    def _query_llm_sync(
        self,
        user_msg_clean: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
    ) -> Tuple[Optional[Tuple[str, bool, Optional[str], Optional[str]]], str]:
        providers: List[Tuple[str, Any]] = [
            ("groq", self.call_groq_llm),
            ("gemini", self.call_gemini_llm),
        ]
        # Only fall back to slow VPS Claude if neither fast provider key is configured
        if not GROQ_API_KEY and not GEMINI_API_KEY:
            providers.append(("claude", self.call_vps_claude))
        for src_name, fn in providers:
            res = fn(user_msg_clean, emotion_meta, prosody_meta)
            if res and res[0]:
                return res, src_name
        return None, "fallback"

    async def _query_llm_async(
        self,
        user_msg_clean: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
        http_session: Any = None,
    ) -> Tuple[Optional[Tuple[str, bool, Optional[str], Optional[str]]], str]:
        """Race Groq & Gemini concurrently instead of sequentially — a failed/slow Groq call used
        to add its full timeout as dead time before Gemini even started. Whichever responds first
        with real content wins; the other in-flight request is cancelled."""
        tasks: Dict[Any, str] = {}
        if GROQ_API_KEY:
            tasks[asyncio.ensure_future(
                self.call_groq_llm_async(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
            )] = "groq"
        if GEMINI_API_KEY:
            tasks[asyncio.ensure_future(
                self.call_gemini_llm_async(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
            )] = "gemini"

        if not tasks:
            res = await self.call_vps_claude_async(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
            return (res, "claude") if res and res[0] else (None, "fallback")

        pending = set(tasks.keys())
        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    try:
                        res = task.result()
                    except Exception:
                        res = None
                    if res and res[0]:
                        for p in pending:
                            p.cancel()
                        return res, tasks[task]
            return None, "fallback"
        finally:
            for p in pending:
                if not p.done():
                    p.cancel()

    def process_turn(
        self,
        user_message: str = "",
        was_interrupted: bool = False,
        audio_duration_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Process turn synchronously with goal-gated stage progression & context memory."""
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec
        )
        if early is not None:
            return early

        handled = self._handle_non_llm_stages(user_msg_clean)
        if handled is not None:
            hero_response, source = handled
        elif self.current_stage == 1:
            llm_result, src_name = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
            hero_response, source = self._apply_stage1_llm_result(llm_result, src_name, user_msg_clean)
        else:
            self.stage_attempts[self.current_stage] = self.stage_attempts.get(self.current_stage, 0) + 1
            llm_result, src_name = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
            hero_response, source = self._apply_stage_outcome(
                user_msg_clean, llm_result, src_name, emotion_meta, prosody_meta, was_interrupted
            )

        return self._finalize_turn(hero_response, source, was_interrupted, emotion_meta, prosody_meta)

    async def process_turn_async(
        self,
        user_message: str = "",
        was_interrupted: bool = False,
        audio_duration_sec: float = 0.0,
        http_session: Any = None,
    ) -> Dict[str, Any]:
        """Process turn asynchronously reusing persistent HTTP connection pooling."""
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec
        )
        if early is not None:
            return early

        handled = self._handle_non_llm_stages(user_msg_clean)
        if handled is not None:
            hero_response, source = handled
        elif self.current_stage == 1:
            llm_result, src_name = await self._query_llm_async(
                user_msg_clean, emotion_meta, prosody_meta, http_session=http_session
            )
            hero_response, source = self._apply_stage1_llm_result(llm_result, src_name, user_msg_clean)
        else:
            self.stage_attempts[self.current_stage] = self.stage_attempts.get(self.current_stage, 0) + 1
            llm_result, src_name = await self._query_llm_async(
                user_msg_clean, emotion_meta, prosody_meta, http_session=http_session
            )
            hero_response, source = self._apply_stage_outcome(
                user_msg_clean, llm_result, src_name, emotion_meta, prosody_meta, was_interrupted
            )

        return self._finalize_turn(hero_response, source, was_interrupted, emotion_meta, prosody_meta)

    @staticmethod
    def _clean_first_person(text: str) -> str:
        """Normalize accidental third-person pronouns from LLM capture into natural first-person phrasing."""
        if not text:
            return ""
        s = text.strip().rstrip(".")
        replacements = [
            (r"\bby herself\b", "by myself"),
            (r"\bby himself\b", "by myself"),
            (r"\bherself\b", "myself"),
            (r"\bhimself\b", "myself"),
            (r"\bher own\b", "my own"),
            (r"\bhis own\b", "my own"),
            (r"\bcleared her\b", "cleared my"),
            (r"\bcleared his\b", "cleared my"),
            (r"\bshe\b", "I"),
            (r"\bhe\b", "I"),
            # Catch remaining standalone possessives the specific phrases above didn't cover
            # (e.g. "built his first app", "passed her exam").
            (r"\bhis\b", "my"),
            (r"\bher\b", "my"),
        ]
        for pat, rep in replacements:
            s = re.sub(pat, rep, s, flags=re.IGNORECASE)
        return s

    @staticmethod
    def _already_asks_a_question(text: str) -> bool:
        """Check if a reply ENDS in a question, not just whether '?' appears anywhere in it.
        A reply can legitimately contain a stray '?' mid-sentence (e.g. echoing the user's own
        question back: "Is this real? I get why you'd wonder.") without actually asking the next
        stage's question itself — treating that as 'already asked' silently drops our own question
        and stalls the conversation. Checking the ending is a much more reliable signal."""
        if not text:
            return False
        return text.strip().rstrip('"\'').rstrip().endswith("?")

    @staticmethod
    def _lower_clause(text: str) -> str:
        if not text:
            return ""
        if len(text) > 1 and not text.startswith(("I ", "I'", "I’")):
            return text[0].lower() + text[1:]
        return text

    def _enrich_manifestation_board(self, emotion_meta: Dict[str, Any]) -> None:
        """Populate personalized affirmations, quote, and vision themes from questionnaire & conversation."""
        name = self.user_name or "Friend"
        p26 = self._clean_first_person(self.manifestation_data.get("pride_2026") or "")
        p27 = self._clean_first_person(self.manifestation_data.get("pride_2027") or "")
        char_name = (self.manifestation_data.get("character_name") or "").strip()
        grounding = self._clean_first_person(self.manifestation_data.get("grounding_story") or "")
        scene = self._clean_first_person(self.manifestation_data.get("movie_scene") or "")
        blockers = self._clean_first_person(self.manifestation_data.get("blockers") or "")
        mood = (self.context.get("current_mood") or "").strip()
        em_label = (emotion_meta.get("label") or "Grounded").lower()

        self.manifestation_data["user_name"] = name
        if p26:
            self.manifestation_data["pride_2026"] = p26
        if p27:
            self.manifestation_data["pride_2027"] = p27
        if grounding:
            self.manifestation_data["grounding_story"] = grounding
        if blockers:
            self.manifestation_data["blockers"] = blockers

        p26_c = self._lower_clause(p26)
        p27_c = self._lower_clause(p27)
        grounding_c = self._lower_clause(grounding)

        affirmations: List[str] = []
        if p27:
            affirmations.append(f"I am claiming my 2027 vision ({p27_c}) with calm certainty and clarity.")
        else:
            affirmations.append("I am building a 2027 that feels deeply aligned, free, and true to me.")

        if p26:
            affirmations.append(f"What I carried through in 2026 ({p26_c}) is living proof that I don't quit on myself.")
        elif grounding:
            affirmations.append(f"I carry real proof within me: {grounding_c}.")
        else:
            affirmations.append("I already hold the resilience and quiet courage my future asks for.")

        if char_name:
            affirmations.append(f"I move through ordinary days as {char_name} — steady, present, and unhurried.")
        elif "tired" in mood.lower() or "overwhelmed" in mood.lower() or "vulnerable" in em_label:
            affirmations.append("I honor my pace; rest and clarity are part of my strength, never a delay.")
        else:
            affirmations.append("Every small, honest step I take today is quietly shaping my 2027 reality.")

        if grounding and p26:
            affirmations.append(f"I trust myself deeply — because my own story ({grounding_c}) proved who I already am.")

        if p27 and p26:
            personal_quote = (
                f"{name}, the strength you showed in 2026 ({p26_c}) "
                f"is already shaping your 2027 of {p27_c} — one steady day at a time."
            )
        elif p27:
            personal_quote = (
                f"{name}, what you are calling in for 2027 ({p27_c}) is not a distant wish — "
                "it is already recognizing you."
            )
        else:
            personal_quote = (
                f"{name}, you do not have to force your future — simply keep showing up "
                "as the person who never gave up on their quietest truth."
            )

        combined = f"{p27} {p26} {scene} {char_name} {mood}".lower()
        theme_rules = [
            ("ocean", ["ocean", "coast", "coastal", "sea", "beach", "water", "island", "wave", "lake"]),
            ("studio", ["studio", "create", "creative", "design", "art", "build", "lab", "tech", "code", "coding", "craft", "music", "write", "book", "freelance"]),
            ("mountain", ["mountain", "peak", "climb", "hike", "nature", "forest", "freedom", "travel", "explore", "nomad"]),
            ("city", ["city", "empire", "company", "startup", "business", "scale", "founder", "global", "stage", "remote"]),
            ("wellness", ["health", "heal", "peace", "calm", "rest", "morning", "tea", "chai", "coffee", "terrace", "breath", "quiet", "balance", "sukoon"]),
            ("leadership", ["lead", "sovereign", "bold", "fearless", "confident", "independent", "mentor", "impact"]),
            ("abundance", ["wealth", "abundance", "financial", "prosperity", "success", "luxury", "home", "dream"]),
        ]
        themes: List[str] = []
        for theme_key, kws in theme_rules:
            if any(kw in combined for kw in kws):
                themes.append(theme_key)
        for fallback_theme in ["studio", "ocean", "wellness", "mountain"]:
            if len(themes) >= 4:
                break
            if fallback_theme not in themes:
                themes.append(fallback_theme)

        self.manifestation_data["affirmations"] = affirmations
        self.manifestation_data["personal_quote"] = personal_quote
        self.manifestation_data["vision_themes"] = themes[:4]
