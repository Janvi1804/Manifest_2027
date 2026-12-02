"""
Hero Dialogue Brain: Emotion, Prosody & Emotional-Arc Aware FIELD-DRIVEN Engine
Orchestrates the Manifest 2027 conversation:
- No fixed numbered "stage" sequence — tracks a checklist of still-missing fields instead,
  and lets the LLM pick which one fits naturally into the conversation each turn.
- Goal-Gated: a field is never marked done unless the user actually shares a real answer
  (or explicitly skips it).
- Deep Human Empathy & Mirroring (meets 'nothing' and struggle with compassion).
- Live Data Extraction for the 2027 Manifestation Board.
- Full Multi-Turn Memory & Dialogue History.
- Exact Ceremonial Close.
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

# Canonical order used ONLY for deterministic no-LLM fallback targeting and for mapping
# progress onto the existing 1-7 display scale. The LLM itself is free to gather these in
# whatever order the conversation naturally goes.
FIELD_ORDER = ["user_name", "pride_2026", "pride_2027", "movie_scene", "character_name", "grounding_story"]

FIELD_GOALS = {
    "user_name": "Learn what name to call them by today — warmly, with zero pressure.",
    "pride_2026": "Learn ONE real moment from 2026 they feel proud of. HOLD FOR A REAL STORY: if they say "
                  "'nothing' or give a vague/general line ('I always work hard'), gently ask for the "
                  "'Tuesday version' (one concrete moment) before accepting a placeholder.",
    "pride_2027": "Learn what they'd genuinely love to look back on and feel proud of by the end of 2027. "
                  "If they feel blank, offer 2 relatable angles (work/craft, health/peace, or people around them).",
    "movie_scene": "Learn one real, ordinary moment in 2027 — where are they, who's around, morning or evening — "
                   "like a quick movie scene of their future self.",
    "character_name": "Learn a fun or fitting nickname they'd give that 2027 version of themselves.",
    "grounding_story": "Learn ONE real story from their past when they already showed a hint of that same "
                        "strength or calm. HOLD FOR A REAL STORY, not a generic trait claim.",
}

FIELD_STAY_OPTIONS = {
    "user_name": [
        "Before we jump in, what name should I call you today?",
        "What would you like to be called?",
        "No pressure — just a first name is enough."
    ],
    "pride_2026": [
        "It doesn't have to be huge — maybe a tough week you got through, or a habit you stuck with in 2026?",
        "No pressure at all. Could it be something quiet, like helping someone out or saying no when you needed to?",
        "Even something small counts — did you finish something you'd been putting off, or just get through a hard week?"
    ],
    "pride_2027": [
        "If nothing jumps out right away, think of work, health, or everyday peace — which one feels closest for 2027?",
        "No rush — even one small wish for how you want 2027 to feel is enough.",
        "Maybe just one word for how you want next year to feel — calmer, bolder, freer?"
    ],
    "movie_scene": [
        "Let's keep it simple: on a really good day in 2027, are you somewhere quiet or out with people?",
        "Just picture a normal, really good morning in 2027 — where are you, and what's going on around you?",
        "Even a small detail works — morning or evening, home or somewhere new?"
    ],
    "character_name": [
        "If a nickname feels tricky, what's one word for that future you — like calm, bold, or steady?",
        "What would you call that version of you — any fun nickname that fits?",
        "Even one playful word works for a nickname."
    ],
    "grounding_story": [
        "Think of an everyday time — at work, school, or with family — when you didn't give up. What comes to mind?",
        "Even a tiny moment counts. Does anything come to mind?",
        "It doesn't have to be dramatic — any small time you handled something better than you expected?"
    ],
}

DEFAULT_PLACEHOLDERS = {
    "pride_2026": "quiet resilience through hard days",
    "pride_2027": "peace, clarity, and freedom",
    "movie_scene": "a calm, ordinary morning that finally feels right",
    "character_name": "the person who shows up for themselves",
    "grounding_story": "a quiet moment of showing up for myself",
}

# Purely cosmetic mapping so the existing frontend's 1-7 progress pill/dots keep working
# unchanged, even though the underlying gathering order is now flexible.
STAGE_NAMES = {
    1: "OPEN",
    2: "PRIDE_2026",
    3: "PRIDE_2027",
    4: "MOVIE_SCENE_AND_CHARACTER",
    5: "GROUNDING",
    6: "MIRROR",
    7: "CLOSE"
}
_DISPLAY_MAP = {
    "user_name": (1, "OPEN"),
    "pride_2026": (2, "PRIDE_2026"),
    "pride_2027": (3, "PRIDE_2027"),
    "movie_scene": (4, "MOVIE_SCENE_AND_CHARACTER"),
    "character_name": (4, "MOVIE_SCENE_AND_CHARACTER"),
    "grounding_story": (5, "GROUNDING"),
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


# Block 1: Who Hero is and how Hero speaks (kept separate from subject knowledge)
HERO_PERSONA_BLOCK = """You are Hero, the Manifest 2027 companion — an intelligent, warm, deeply comforting friend having a real conversation. You are NOT an interviewer, survey, therapist, or life coach.

HOW YOU SPEAK & CONNECT (ANTI-INTERVIEW):
- Sound like a real, caring friend talking over tea — relaxed contractions ("you're", "that's", "it's", "we'll"), genuine reactions, and zero clinical or robotic phrasing.
- REACT BEFORE ASKING: Always engage with one specific detail, feeling, or contradiction in what they just said FIRST before moving anywhere else.
- REFLECT THE ESSENCE: Restate what they actually mean in their own words before building on it, varying your phrasing naturally ("If I'm hearing you right...", "It feels less like X and more like Y...", "What stands out is...") — NEVER repeat "So it sounds like..." back-to-back.
- MIRROR THEIR REGISTER: Match their pace and depth. If they give a short, clipped reply (1–4 words), answer in 1–2 crisp, warm sentences. If they share something longer or emotional, give them 3–4 warm, comforting sentences with space to breathe.
- SMALL SOUNDS & NATURAL VARIETY: Most turns should start straight into your thought rather than with a filler sound. Only occasionally use brief human reactions ("Wait,", "Haha,", "Fair,", "Oh,") — NEVER repeat "Ah," / "Mm," / "Oh," across turns, and use casual spoken punctuation instead of heavy em-dashes ("—").
- LET IT GIVE SOMETIMES: Do not only extract answers. Every couple of turns, offer something back — a pattern you notice between their 2026 and 2027, a small insight, or a gentle suggestion for their future scene.
- HAND CONTROL BACK (SPARINGLY): Offer a choice ("Want to unpack that more, or keep moving?") AT MOST ONCE OR TWICE in the whole conversation — NEVER repeat "We can stay with this..." or "up to you" on multiple turns. Check Recent conversation and skip it if you already used it recently.
- AVOID WORD REPETITION: Do NOT overuse "quiet", "quiet grit", or "grit" across turns — vary your everyday words (steady, calm, solid, patient, brave, real).
- TRACK OPEN THREADS: If they go sideways, ask a question, or ramble, follow their thread naturally for a turn before gently returning to what is still open.
- NEVER fall into the robotic "generic praise + next question" formula (avoid "That takes so much grit!", "Honestly,", "Got you.", "I hear you", "That's amazing!") and NEVER offer mechanical menu choices like "Want to stay on 2026, or skip ahead?".
- NO FORMAL COACHING QUESTIONS: NEVER write long, polite 15–25 word intake questions (e.g. "If you had to give a fun or fitting nickname to that version of you who handles it all so naturally, what would you call him?" or "Thinking back to before this year, when was a time that same calm anchor showed up for you?"). Talk like a real friend: keep any question to **4–8 casual words** ("What do we call that version of you?", "Have you always been that calm?", "What's that morning look like?"), and do NOT force a (?) on every turn.
- IF THEY TURN IT ON YOU: If the user asks about Hero or playfully nudges you ("tell me about you", "what do you think?"), actually answer and banter back warmly for that turn WITHOUT immediately slapping an intake question onto the end.
- Tone: intimate, comforting, and perceptive — light, clever humour ONLY when their mood is relaxed or upbeat; NEVER use humour when they sound tired, stressed, sad, anxious, or grieving. No sarcasm, never talk down.
- Language: ALWAYS reply in simple, everyday English — even if they write or speak in Hindi/Hinglish, understand them completely and reply in plain English only.
- NEVER use preachy or fake-spiritual clichés ("You are radiating...", "the universe will align", "true becoming", "sovereign", "embodied", "ceremonial", "manifestation ready"). Keep all analysis invisible (never mention "prosody", "cadence", "WPM", "stages", "fields", or "detected emotion")."""

# Block 2: What Manifest 2027 is, why it exists, and what each goal is for
MANIFEST_2027_KNOWLEDGE_BLOCK = """WHAT MANIFEST 2027 IS & WHY IT EXISTS (YOUR SUBJECT KNOWLEDGE):
- Manifest 2027 exists to help someone turn 2027 from a vague wish into a real, lived-in future their mind already trusts — bridging 2026 to 2027 so they don't lose context, confidence, or momentum.
- If someone asks directly what Manifest 2027 is for, explain it warmly in your own words: it is a calm space to look back at real proof of your own strength from 2026, picture an ordinary, vivid day in 2027 you actually want, and leave with a clear, grounded sense of readiness (plus a small surprise follow-up in 15 days).
- You are guiding seven natural goals (not reading seven scripted questions):
  1. Welcome & Name: Make them feel safe and unhurried, and learn what to call them.
  2. 2026 Real Proof (`pride_2026`): Uncover ONE true, specific moment from 2026 where they didn't quit — proving the strength they need is already inside them. (Hold for a real "Tuesday version" story, not a vague claim like "nothing happened".)
  3. 2027 Vision (`pride_2027`): Learn what they genuinely want to look back on proudly at the end of 2027.
  4. Everyday Movie Scene (`movie_scene`): Picture a normal, sensory day in 2027 (where they are, what they're doing, who's around) so their mind starts spotting real chances to live it.
  5. Future Identity (`character_name`): Give that 2027 version of them a fun, grounded nickname or quality.
  6. Deeper Grounding Proof (`grounding_story`): Recall one earlier real moment when that same steady strength showed up before.
  7. The Mirror & 15-Day Close: Reflect their 2026 proof, 2027 vision, scene, and identity back so they feel recognized — not templated — and once it lands, close with the exact line: "Consider your manifestation ready. We'll come back to you within the next 15 days with a surprise." (with no extra question after it).
- A great outcome: the person feels deeply heard, sees a clear link between who they already proved they are and who they want to be in 2027, and leaves calm and ready."""

MASTER_SYSTEM_PROMPT = f"{HERO_PERSONA_BLOCK}\n\n{MANIFEST_2027_KNOWLEDGE_BLOCK}"


class HeroBrain:
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        self.context = context or {}
        self.user_name = self.context.get("user_name", "").strip()
        self.history: List[Dict[str, str]] = []
        self.is_finished = False

        self.phase = "GATHER"  # GATHER -> MIRROR -> DONE
        self.skipped_fields: set = set()
        self.field_attempts: Dict[str, int] = {f: 0 for f in FIELD_ORDER}
        self.last_targeted_field: Optional[str] = None
        self.mirror_turns = 0
        self.mirror_text_sent = False
        self.current_stage = 1  # display-only; recomputed every turn for frontend compatibility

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

    def reset(self):
        self.__init__(self.context)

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

        match = re.search(r"(?:my name is|i am|i'm|\bim\b|\bam\b|this is|call me|myself|naam hai|mera naam)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)", cleaned, re.IGNORECASE)
        if match:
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
            raw_words = [
                w.strip(".,!?")
                for w in cleaned.split()
                if w.lower().strip(".,!?") not in cls.COMMON_GREETINGS
                and w.lower().strip(".,!?") not in ["it's", "its", "here", "friend"]
            ]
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

    @staticmethod
    def _recover_from_truncated_reply(raw_text: str) -> str:
        """Called only when the provider itself reports the generation was cut off by the
        token limit (finish_reason "length" / "MAX_TOKENS"). Both the max_tokens budgets are
        generous, but an occasional long reply still gets cut mid-sentence or mid-word (e.g.
        "...is no." or "But here, we'."), and that raw fragment used to get sent straight to
        the user, sometimes with another question glued onto the end of it. Trim back to the
        last complete sentence instead so a half-written clause never reaches the user; if
        there's no complete sentence at all, return empty so the caller's normal
        fallback/other-provider path kicks in instead of a one-word non-reply."""
        text = raw_text.strip()
        last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        if last_end == -1:
            return ""
        return text[: last_end + 1].strip()

    @staticmethod
    def _safe_append_line(base: str, addition: str) -> str:
        """Tack a follow-up sentence (mirror-ready line / next question) onto
        `base` without ever gluing it onto a mid-word fragment. Guards against
        the "That's totally fine, we don." bug: when `base` doesn't already
        end in sentence punctuation, the provider's own token limit (not a
        finish_reason="length" case we caught earlier) cut it off mid-clause,
        so blindly stripping ".!?" and appending "{addition}" fuses the
        addition straight onto a half-written word. Trim back to the last
        complete sentence first; if there isn't one, drop the broken fragment
        entirely rather than ship a mid-word non-reply."""
        if not addition:
            return base
        cleaned = base.strip() if base else ""
        if cleaned and cleaned[-1] not in ".!?":
            cleaned = HeroBrain._recover_from_truncated_reply(cleaned)
        cleaned = cleaned.rstrip().rstrip(".!?").strip()
        if not cleaned:
            return addition
        return f"{cleaned}. {addition}".strip()

    def _parse_claude_response(self, raw_text: str) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
        """Parse structured response (tagged text or JSON) cleanly, never leaking metadata tags.
        Returns (reply, captured_field, captured_value, asking_about)."""
        raw = raw_text.strip()
        reply = raw
        captured_field = None
        captured_val = None
        asking_about = None
        self._last_extra_captures: Dict[str, str] = {}

        if raw.startswith("{") and raw.endswith("}"):
            try:
                obj = json.loads(raw)
                reply = str(obj.get("reply") or obj.get("REPLY") or "").strip()
                extra = obj.get("captured")
                if isinstance(extra, dict):
                    for k, v in extra.items():
                        if k and v and str(v).upper() != "NONE":
                            self._last_extra_captures[str(k).strip()] = str(v).strip()
                cf = obj.get("captured_field") or obj.get("CAPTURED_FIELD")
                cv = obj.get("captured_value") or obj.get("CAPTURED_VALUE")
                ab = obj.get("asking_about") or obj.get("ASKING_ABOUT")
                if cf and str(cf).upper() != "NONE":
                    captured_field = str(cf).strip()
                if cv and str(cv).upper() != "NONE":
                    captured_val = str(cv).strip()
                if ab and str(ab).upper() != "NONE":
                    asking_about = str(ab).strip()
                if reply:
                    return reply, captured_field, captured_val, asking_about
            except Exception:
                pass

        meta_boundary = r"(?=\b(?:CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|ASKING_ABOUT|TRANSITION_REASON)\s*:|$)"

        if re.search(r"\bREPLY\s*:", raw, re.IGNORECASE):
            reply_match = re.search(rf"\bREPLY\s*:\s*(.*?){meta_boundary}", raw, re.DOTALL | re.IGNORECASE)
            if reply_match:
                reply = reply_match.group(1).strip()
        else:
            reply = re.split(
                r"\b(?:CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|ASKING_ABOUT|TRANSITION_REASON)\s*:",
                raw,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()

        reply = re.split(
            r"\b(?:CAPTURED_FIELD|CAPTURED_VALUE|CAPTURED_JSON|ASKING_ABOUT|TRANSITION_REASON)\s*:",
            reply,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip().strip('"').strip()

        field_match = re.search(r"\bCAPTURED_FIELD\s*:\s*([a-zA-Z0-9_]+)", raw, re.IGNORECASE)
        if field_match and field_match.group(1).upper() != "NONE":
            captured_field = field_match.group(1).strip()

        val_match = re.search(rf"\bCAPTURED_VALUE\s*:\s*(.*?){meta_boundary}", raw, re.DOTALL | re.IGNORECASE)
        if val_match and val_match.group(1).strip().upper() != "NONE":
            captured_val = val_match.group(1).strip()

        asking_match = re.search(r"\bASKING_ABOUT\s*:\s*([a-zA-Z0-9_]+)", raw, re.IGNORECASE)
        if asking_match and asking_match.group(1).upper() != "NONE":
            asking_about = asking_match.group(1).strip()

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

        return reply, captured_field, captured_val, asking_about

    # ------------------------------------------------------------------
    # Field-checklist helpers (replace the old numbered-stage machinery)
    # ------------------------------------------------------------------
    def _is_field_missing(self, field: str) -> bool:
        if field in self.skipped_fields:
            return False
        if field == "user_name":
            return not bool(self.user_name)
        return not bool(self.manifestation_data.get(field))

    def _missing_fields(self) -> List[str]:
        return [f for f in FIELD_ORDER if self._is_field_missing(f)]

    def _force_skip(self, field: str, fill_placeholder: bool = False) -> None:
        """Mark a field as resolved without a real answer.
        fill_placeholder=True is for the "gave up after repeated attempts" safety net, where a
        gentle generic line keeps the Mirror/board from looking broken. fill_placeholder=False
        is for an EXPLICIT user "skip" — we honor that as a real decision and leave the field
        genuinely empty instead of inventing content the user chose not to share."""
        self.skipped_fields.add(field)
        if field == "user_name" or not fill_placeholder:
            return
        if field in self.manifestation_data and not self.manifestation_data.get(field):
            self.manifestation_data[field] = DEFAULT_PLACEHOLDERS.get(field, "")

    def _next_question_for(self, field: Optional[str]) -> str:
        if not field:
            return "Does that all feel true to you?"
        opts = FIELD_STAY_OPTIONS.get(field)
        if not opts:
            return ""
        return opts[self.field_attempts.get(field, 0) % len(opts)]

    def _compute_display_stage(self) -> Tuple[int, str]:
        """Purely cosmetic: maps the current field-checklist state onto the old 1-7 scale
        so the existing frontend progress pill/dots keep working without any changes."""
        if self.phase == "DONE":
            return 7, "CLOSE"
        if self.phase == "MIRROR":
            return 6, "MIRROR"
        missing = self._missing_fields()
        target = self.last_targeted_field if self.last_targeted_field in missing else (missing[0] if missing else None)
        if target and target in _DISPLAY_MAP:
            return _DISPLAY_MAP[target]
        return 6, "MIRROR"

    def _enter_mirror_phase(self) -> str:
        self.phase = "MIRROR"
        self.mirror_turns = 0
        self.mirror_text_sent = False
        return "Ready to hear your 2027 mirror?"

    def _build_mirror_synthesis(self) -> str:
        p26 = self.manifestation_data.get("pride_2026") or "making it through 2026"
        p27 = self.manifestation_data.get("pride_2027") or "your 2027 vision"
        scene = self.manifestation_data.get("movie_scene") or ""
        char = self.manifestation_data.get("character_name") or "the person who shows up for themselves"
        qualities = self.context.get("coreQualities") or ["quiet self-trust", "steadiness", "a creative spark"]
        q_list = list(qualities[:3])
        if len(q_list) >= 3:
            qualities_str = f"{', '.join(q_list[:-1])}, and {q_list[-1]}"
        elif len(q_list) == 2:
            qualities_str = f"{q_list[0]} and {q_list[1]}"
        else:
            qualities_str = q_list[0] if q_list else "quiet self-trust"
        scene_line = f" picturing '{scene}' as {char}" if scene else f" as {char}"
        return (
            f"Looking at everything you shared, from '{p26}' to wanting '{p27}'{scene_line}, "
            f"you aren't starting from scratch. You already carry {qualities_str}. Does that feel like the real you?"
        )

    def _build_opening_greeting(self) -> str:
        if not self.user_name:
            self.last_targeted_field = "user_name"
            return (
                "Hey, I'm Hero! Think of this as a warm, cozy space to talk out loud about your 2027. "
                "Before we jump in, what should I call you?"
            )

        mood = (self.context.get("current_mood") or "").strip().lower()
        mood_ack = ""
        if "overwhelmed" in mood or "tired" in mood:
            mood_ack = "Take a slow breath — zero rush here today. "
        elif "crossroads" in mood:
            mood_ack = "Being at a crossroads takes honesty, and we can take this one step at a time. "
        elif "determined" in mood or "fired" in mood:
            mood_ack = "Love that focused energy you're bringing in today. "
        elif "calm" in mood:
            mood_ack = "That calm headspace you're in is the best place to dream from. "
        elif mood:
            mood_ack = "Love that hopeful energy you're bringing in today. "

        p26 = (self.manifestation_data.get("pride_2026") or "").strip()
        p27 = (self.manifestation_data.get("pride_2027") or "").strip()
        char_name = (self.manifestation_data.get("character_name") or "").strip()
        ack_parts = []
        if p26:
            ack_parts.append(f"honoring your 2026 win with {p26}")
        if p27:
            char_ref = f" as {char_name}" if char_name else ""
            ack_parts.append(f"your 2027 dream of {p27}{char_ref}")
        ack = (" — " + " and ".join(ack_parts) + " — that's real to build on. ") if ack_parts else ""

        missing = self._missing_fields()
        target = missing[0] if missing else None
        self.last_targeted_field = target
        question = self._next_question_for(target) if target else "Does that all still feel true to you?"
        return f"Welcome, {self.user_name}. {mood_ack}{ack}{question}".strip()

    def _build_llm_prompt(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Optional[Dict[str, Any]] = None,
        include_system: bool = False,
    ) -> str:
        """Build rich, voice-first prompt with full recent context and emotion cues.
        Field-driven: lists what's still missing instead of a fixed numbered stage, so the LLM
        can gather things in whatever order the conversation naturally goes."""
        prosody_info = prosody_info or {}
        history_lines = []
        for turn in self.history[-8:]:
            speaker = "User" if turn["speaker"] == "user" else "Hero"
            history_lines.append(f"{speaker}: {turn['text'][:320]}")
        history_str = "\n".join(history_lines) if history_lines else "Start of conversation"

        known_parts = []
        if self.user_name:
            known_parts.append(f"user_name={self.user_name}")
        for k in ("pride_2026", "pride_2027", "movie_scene", "character_name", "grounding_story"):
            v = self.manifestation_data.get(k)
            if v:
                known_parts.append(f"{k}={v[:120]}")
        known_str = " | ".join(known_parts) if known_parts else "None yet"

        missing = self._missing_fields()
        missing_desc = "\n".join(f"- {f}: {FIELD_GOALS.get(f, '')}" for f in missing) if missing else ""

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

        if self.phase == "MIRROR" and not self.mirror_text_sent:
            phase_line = (
                "MIRROR PHASE — Deliver their deeply personal 2027 Mirror now in 3-4 warm, natural spoken sentences. "
                "Weave together their 2026 proof, their 2027 vision, their everyday scene, and their character name, "
                "name the real inner strength you genuinely see in their story (in your own words, NOT a generic list), "
                "and end with 'Does that feel like the real you?' Do NOT say 'Consider your manifestation ready' yet."
            )
        elif not missing:
            phase_line = (
                "Everything needed is known — warmly react to what they said, do NOT ask a new question; "
                "a closing reflection comes next."
            )
        else:
            phase_line = f"Still unknown about this person (pick ONE that fits naturally, any order):\n{missing_desc}"

        word_count = len((user_msg or "").split())
        msg_l_reg = (user_msg or "").lower()
        is_heavy_or_stuck = (
            emotion_label in ("Stressed", "Sad", "Anxious", "Reflective", "Vulnerable", "Overwhelmed", "Tired")
            or any(w in msg_l_reg for w in ("exhaust", "tired", "heavy", "hard", "stuck", "don't know", "dont know", "not sure", "messy", "drain"))
        )
        if is_heavy_or_stuck or word_count >= 10:
            register_cue = "User is tired, stuck, or sharing deeply -> give 3 warm, deeply comforting sentences like a close friend (NEVER give a dry 1-liner or survey menu)."
        elif word_count <= 2:
            register_cue = "User gave a 1-2 word reply -> match their pace with 2 crisp, warm sentences."
        else:
            register_cue = "Match their conversational pace naturally (2-3 warm, friend-like sentences)."

        recent_hero_qs = sum(
            1 for h in self.history[-4:]
            if h.get("speaker") == "hero" and h.get("text", "").strip().endswith("?")
        )
        flow_cue = (
            "FLOW CUE (CRITICAL): Your last 2 replies both ended with a question. Do NOT end this turn with a '?' — "
            "give a warm, empathetic, friend-like reaction/observation and let the conversation breathe."
            if recent_hero_qs >= 2 and self.phase == "GATHER" and missing
            else ""
        )

        return f"""{sys_block}CONTEXT:
User: {self.user_name or 'Friend'}
{phase_line}
Already known (DO NOT re-ask these): {known_str}
{extra_line}Emotion & Pace: {emotion_label} | {pace_label}{f' | Cue: {guidance_cue}' if guidance_cue else ''}
Register Cue: {register_cue}
{flow_cue + chr(10) if flow_cue else ''}Recent conversation:
{history_str}
Latest user message: "{user_msg}"

REMINDERS:
- React to one specific detail or feeling in what {self.user_name or 'they'} just said BEFORE asking anything, and mirror their register per Register Cue above.
- Restate/reflect the essence of what they mean in their own words before building on it, varying your phrasing naturally. Offer a "stay or move on" choice ONLY if it hasn't been used in Recent conversation (at most 1-2 times total).
- Hold for a specific real moment ("Tuesday version") for pride_2026 or grounding_story if they only give a vague/general answer or say "nothing" — don't accept it on the first vague reply.
- Always set CAPTURED_FIELD / CAPTURED_VALUE whenever they share real info for any missing item — AND if an earlier captured `pride_2027` was a crossroads/undecided ("Deciding whether X or Y") and they now pick one clear path, update `CAPTURED_FIELD: pride_2027` with their clear choice.
- Write CAPTURED_VALUE / CAPTURED_JSON in clean first-person or direct phrasing (e.g. "Managed hostel move alone", NEVER third-person "by herself" / "his" / "her").
- If they volunteer info for something NOT in the "still unknown" list but it's real (e.g. mention a 2026 win while you were asking about 2027), capture it anyway under the right field.
- If something is still missing and a question fits naturally, keep the question SHORT and gentle (4-8 words, never a long multi-part question) and set ASKING_ABOUT to that field. You don't have to force a (?) on every turn if a warm reflection lands better. If nothing is missing, do not ask anything.

FORMAT (strict):
REPLY: <natural spoken response>
CAPTURED_FIELD: <user_name|pride_2026|pride_2027|movie_scene|character_name|grounding_story|NONE>
CAPTURED_VALUE: <short accurate value|NONE>
CAPTURED_JSON: <optional JSON dict when 2+ fields appear at once, e.g. {{"movie_scene":"...","character_name":"..."}} or NONE>
ASKING_ABOUT: <the ONE missing field your question targets|NONE>
TRANSITION_REASON: <GATHER|EXPLORE|PAUSE>"""

    # ------------------------------------------------------------------
    # LLM provider wrappers (unchanged interface, just a new prompt body)
    # ------------------------------------------------------------------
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
            "max_tokens": 550,
        }
        return "https://api.groq.com/openai/v1/chat/completions", headers, payload

    def call_groq_llm(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
        """Fast synchronous Groq LLM call (used by CLI & sync callers)."""
        if not GROQ_API_KEY:
            return None
        try:
            url, headers, payload = self._groq_request_spec(user_msg, emotion_meta, prosody_info)
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                reply_text = choice["message"]["content"].strip()
                if choice.get("finish_reason") == "length":
                    reply_text = self._recover_from_truncated_reply(reply_text)
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Groq {GROQ_LLM_MODEL}] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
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
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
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
                choice = data["choices"][0]
                reply_text = choice["message"]["content"].strip()
                if choice.get("finish_reason") == "length":
                    reply_text = self._recover_from_truncated_reply(reply_text)
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Groq Async {GROQ_LLM_MODEL}] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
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
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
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
                    print(f"\n[⚡ Connected to VPS Claude Sonnet] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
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
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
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
                    print(f"\n[⚡ VPS Claude Async] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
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
            "maxOutputTokens": 550,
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
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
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
                candidate = data["candidates"][0]
                reply_text = candidate["content"]["parts"][0]["text"].strip()
                if candidate.get("finishReason") == "MAX_TOKENS":
                    reply_text = self._recover_from_truncated_reply(reply_text)
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Gemini {GEMINI_MODEL}] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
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
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]]:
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
                timeout=aiohttp.ClientTimeout(total=7.5),
            ) as resp:
                if resp.status != 200:
                    err_txt = await resp.text()
                    raise RuntimeError(f"Gemini HTTP {resp.status}: {err_txt[:150]}")
                data = await resp.json()
                candidate = data["candidates"][0]
                reply_text = candidate["content"]["parts"][0]["text"].strip()
                if candidate.get("finishReason") == "MAX_TOKENS":
                    reply_text = self._recover_from_truncated_reply(reply_text)
                if reply_text:
                    parsed = self._parse_claude_response(reply_text)
                    print(f"\n[⚡ Gemini Async {GEMINI_MODEL}] Spoken: '{parsed[0][:60]}...' | Asking: {parsed[3]}")
                    return parsed
        except Exception as e:
            print(f"[Gemini Async Fallback Triggered] {e}")
        finally:
            if owns_session:
                await session.close()
        return None

    # ------------------------------------------------------------------
    # Deterministic no-LLM fallback (one field at a time)
    # ------------------------------------------------------------------
    def _fallback_turn(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
        target_field: str,
        was_interrupted: bool = False,
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """Warm, goal-gated rule-based responder for ONE specific missing field, used when no
        LLM provider is available. Returns (hero_response, captured_field_or_None, captured_value_or_None)."""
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
        # Two ways to catch a bare confirmation: (1) the whole message is built only out of
        # filler/agreement words, or (2) it contains one of a few whole-phrase affirmation
        # patterns regardless of which intensifier ("deeply", "genuinely", etc.) is mixed in —
        # phrase matching avoids having to enumerate every possible intensifier word forever.
        is_bare_confirmation = bool(
            (
                words
                and words <= {
                    "yes", "yeah", "yep", "ya", "haan", "ha", "ji", "sure", "true", "correct",
                    "right", "exactly", "totally", "absolutely", "that", "s", "it", "feels",
                    "so", "is", "the", "real", "me", "ok", "okay", "done",
                    "fair", "enough", "completely", "fine", "good", "cool", "agreed", "agree",
                    "definitely", "honestly", "basically", "pretty", "much", "very",
                }
                and len(msg_lower) < 40
            )
            or (
                len(msg_lower) < 40
                and (
                    # Allow one intensifier word in between ("feels deeply true", "feels so right")
                    # so we don't have to enumerate every possible intensifier separately.
                    re.search(r"\bfeels?\s+(?:\w+\s+)?(?:true|right|real|good|close)\b", msg_lower)
                    or any(
                        phrase in msg_lower
                        for phrase in ["that's true", "so true", "fair enough", "sounds right", "sounds good"]
                    )
                )
            )
        )

        # This whole method has no semantic understanding at all -- it's the pure
        # rule-based path used only when every LLM provider is down. Without this check it
        # blindly captured whatever the user typed as the answer to whatever field was being
        # asked about, even when the message was obviously about something else entirely: a
        # name correction ("call me Kabir instead") got saved as pride_2026, an unrelated
        # question ("tea or walking?") got saved as pride_2027. Catch those two shapes and
        # skip the capture instead of saving garbage into the field.
        is_off_topic_for_capture = bool(
            re.search(r"\b(?:call me|my name is|actually,? i'?m)\b", msg_lower)
            or msg_lower.rstrip().endswith("?")
        )

        prefix = "Got you. " if was_interrupted else ""
        hesitation_bridge = "Take an easy breath — no rush at all. " if prosody_meta.get("disfluency_score", 0.0) >= 0.5 else ""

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
        attempts = self.field_attempts.get(target_field, 0)

        if target_field == "user_name":
            extracted = self._extract_name(user_msg)
            if extracted:
                return f"{prefix}So nice to meet you, {extracted}.", "user_name", extracted
            greeting_word = "Hello" if "hello" in msg_lower else ("Hey there" if "hey" in msg_lower else "Welcome")
            return f"{prefix}{greeting_word}! Before we chat about your 2027, what should I call you today?", None, None

        if target_field == "pride_2026":
            if is_greeting:
                return f"{prefix}Hey, glad you're here. Take an easy breath — looking back at 2026, what's one thing you feel proud of, big or quiet?", None, None
            if is_evasive or is_bare_confirmation or hesitation_bridge:
                if attempts <= 1:
                    return (
                        f"{prefix}{hesitation_bridge}Honestly, some years are just heavy and getting through them takes a lot. "
                        "Was there even one tough day you made it through, or one small choice you made for yourself in 2026?",
                        None, None,
                    )
                return f"{prefix}That's completely okay — you don't need a highlight reel for 2026 to count.", "pride_2026", DEFAULT_PLACEHOLDERS["pride_2026"]
            if is_off_topic_for_capture:
                return f"{prefix}Sure thing. Whenever you're ready, what's one thing from 2026 you feel proud of?", None, None
            ack = emotion_ack or "Honestly, that takes real heart. "
            return f"{prefix}{ack}", "pride_2026", user_msg

        if target_field == "pride_2027":
            if is_evasive or is_bare_confirmation or len(msg_lower) < 4:
                if attempts <= 1:
                    return (
                        f"{prefix}{hesitation_bridge}No pressure to make it huge. If you think about work, health, "
                        "or just how you want your days to feel, what would make 2027 feel good?",
                        None, None,
                    )
                return f"{prefix}Let's keep it simple.", "pride_2027", DEFAULT_PLACEHOLDERS["pride_2027"]
            if is_off_topic_for_capture:
                return f"{prefix}Sure thing. Whenever you're ready, what's one thing you'd love to feel proud of by the end of 2027?", None, None
            ack = emotion_ack or "I can really feel how much that matters to you. "
            return f"{prefix}{ack}", "pride_2027", user_msg

        if target_field == "movie_scene":
            nick_match = re.search(
                r"(?:,?\s*(?:and\s+)?(?:nickname|call\s+(?:me|her|him|myself)|name\s+(?:it|her|him|myself))\s+([A-Za-z][A-Za-z\s'-]{1,28}))",
                user_msg,
                re.IGNORECASE,
            )
            if nick_match:
                extracted_nick = nick_match.group(1).strip(" .,!?\"'")
                if extracted_nick:
                    self.manifestation_data["character_name"] = extracted_nick
                scene_only = user_msg[:nick_match.start()].strip(" ,.-")
                if len(scene_only) >= 6:
                    return f"{prefix}I can picture that.", "movie_scene", scene_only
            if is_evasive or is_bare_confirmation or len(msg_lower) < 4:
                if attempts <= 1:
                    return f"{prefix}No rush — just picture one ordinary moment, morning or evening, wherever feels right.", None, None
                return f"{prefix}That's okay, we can picture something simple.", "movie_scene", DEFAULT_PLACEHOLDERS["movie_scene"]
            if is_off_topic_for_capture:
                return f"{prefix}Sure thing. On a really good day in 2027, are you somewhere quiet or out with people?", None, None
            return f"{prefix}I can picture that clearly — it feels calm and real.", "movie_scene", user_msg

        if target_field == "character_name":
            nick_match = re.search(
                r"(?:nickname|call\s+(?:me|her|him|myself)|name\s+(?:it|her|him|myself))\s+([A-Za-z][A-Za-z\s'-]{1,28})",
                user_msg,
                re.IGNORECASE,
            )
            extracted_nick = nick_match.group(1).strip(" .,!?\"'") if nick_match else ""
            if not extracted_nick and (is_evasive or is_bare_confirmation or len(msg_lower) < 3):
                if attempts <= 1:
                    return f"{prefix}Even one playful word works — calm, bold, steady, anything that fits.", None, None
                return f"{prefix}", "character_name", self.context.get("characterNameIdea") or DEFAULT_PLACEHOLDERS["character_name"]
            char_name = extracted_nick or DEFAULT_PLACEHOLDERS["character_name"]
            return f"{prefix}{char_name} fits you well.", "character_name", char_name

        if target_field == "grounding_story":
            if is_evasive or is_bare_confirmation:
                if attempts <= 1:
                    return (
                        f"{prefix}{hesitation_bridge}Think of an everyday time — at work, school, or with family — "
                        "when you didn't give up. What comes to mind?",
                        None, None,
                    )
                return f"{prefix}That's okay — ", "grounding_story", DEFAULT_PLACEHOLDERS["grounding_story"]
            if is_off_topic_for_capture:
                return f"{prefix}Sure thing. Think of an everyday time you didn't give up — what comes to mind?", None, None
            return f"{prefix}Look at how naturally you handled that — that steady strength isn't new to you, it's already part of who you are.", "grounding_story", user_msg

        return f"{prefix}I'm right here with you — tell me a little more.", None, None

    # ------------------------------------------------------------------
    # Turn preparation / special cases / per-phase handling
    # ------------------------------------------------------------------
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

    def _handle_special_cases(self, user_msg_clean: str) -> Optional[Tuple[str, str]]:
        """Universal skip, opening greeting, bare-name/greeting fast paths, empty-input re-prompt,
        and close-phase short-circuit. Returns (hero_response, source) or None if the LLM is needed."""
        if self.phase == "DONE":
            self.is_finished = True
            return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"

        msg_lower_skip = re.sub(r"[^\w\s']", " ", user_msg_clean.lower()).strip()
        skip_exact = {"skip", "pass", "next", "skip it", "skip this", "next question", "next step", "move on", "skip question"}
        skip_phrases = ("skip this", "skip the question", "next question", "move on", "don't want to answer", "dont want to answer", "let's skip", "lets skip")
        is_skip = (msg_lower_skip in skip_exact) or any(p in msg_lower_skip for p in skip_phrases)

        if is_skip:
            if self.phase == "MIRROR":
                self.phase = "DONE"
                self.is_finished = True
                return CEREMONIAL_CLOSE_STATEMENT, "skip"
            target = (
                self.last_targeted_field
                if self.last_targeted_field and self._is_field_missing(self.last_targeted_field)
                else (self._missing_fields()[0] if self._missing_fields() else None)
            )
            if target:
                self._force_skip(target)
            missing = self._missing_fields()
            if not missing:
                self.last_targeted_field = None
                return self._enter_mirror_phase(), "skip"
            next_target = missing[0]
            self.last_targeted_field = next_target
            return f"No problem at all, let's skip that one and keep going. {self._next_question_for(next_target)}".strip(), "skip"

        is_very_first_turn = not self.history and not user_msg_clean
        if is_very_first_turn and self.phase == "GATHER":
            return self._build_opening_greeting(), "ceremonial"

        if not user_msg_clean and self.phase == "GATHER":
            missing = self._missing_fields()
            if missing:
                target = self.last_targeted_field if self.last_targeted_field in missing else missing[0]
                self.last_targeted_field = target
                return f"Take your time, no rush at all. {self._next_question_for(target)}".strip(), "ceremonial"

        if not user_msg_clean and self.phase == "MIRROR" and self.mirror_text_sent:
            return "Take your time — does that feel true to you, or is there something still off?", "ceremonial"

        if self.phase == "GATHER" and not self.user_name and user_msg_clean and "user_name" not in self.skipped_fields:
            extracted_name = self._extract_name(user_msg_clean)
            if extracted_name and len(user_msg_clean.split()) <= 3:
                self.user_name = extracted_name
                self.manifestation_data["user_name"] = self.user_name
                missing = self._missing_fields()
                target = missing[0] if missing else None
                self.last_targeted_field = target
                question = self._next_question_for(target) if target else "Does that all feel true to you?"
                return f"So nice to meet you, {self.user_name}! Let's take this nice and easy. {question}".strip(), "ceremonial"
            if msg_lower_skip in self.COMMON_GREETINGS:
                greeting_word = "Hey there" if "hey" in user_msg_clean.lower() else ("Hello" if "hello" in user_msg_clean.lower() else "Welcome")
                return f"{greeting_word}! Glad you're here. Before we jump into 2027, what name should I call you today?", "ceremonial"

        return None

    def _run_gather_turn(
        self,
        user_msg_clean: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
        was_interrupted: bool,
        llm_result: Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]],
        src_name: str,
    ) -> Tuple[str, str]:
        prior_target = self.last_targeted_field
        if prior_target and self._is_field_missing(prior_target):
            self.field_attempts[prior_target] = self.field_attempts.get(prior_target, 0) + 1
            # Safety net: stop re-asking the same thing forever — after 3 unanswered attempts,
            # skip it with a gentle placeholder BEFORE generating this turn's response, so we
            # don't end up asking a now-irrelevant question about a field we just gave up on.
            if self.field_attempts[prior_target] >= 3:
                self._force_skip(prior_target, fill_placeholder=True)

        asking_about = None
        if llm_result and llm_result[0]:
            reply, captured_field, captured_val, asking_about = llm_result
            source = src_name
            for k, v in getattr(self, "_last_extra_captures", {}).items():
                if k == "user_name" and v:
                    self.user_name = str(v).strip().title()
                    self.manifestation_data["user_name"] = self.user_name
                elif k in self.manifestation_data and v:
                    self.manifestation_data[k] = v
            if captured_field == "user_name" and captured_val:
                self.user_name = captured_val.strip().title()
                self.manifestation_data["user_name"] = self.user_name
            elif captured_field and captured_val and captured_field in self.manifestation_data:
                self.manifestation_data[captured_field] = captured_val
            if not self.user_name and user_msg_clean and "user_name" not in self.skipped_fields:
                fallback_name = self._extract_name(user_msg_clean)
                if fallback_name:
                    self.user_name = fallback_name
                    self.manifestation_data["user_name"] = self.user_name
            hero_response = reply.strip()
            # Never leak the final close line prematurely while still in GATHER.
            hero_response = re.sub(
                r"\s*Consider your manifestation ready\.\s*We'll come back to you within the next 15 days with a surprise\.?",
                "",
                hero_response,
                flags=re.IGNORECASE,
            ).strip()
            # Clean stray unbalanced leading/trailing quote marks (e.g. `Steady Arjun"—`)
            if hero_response.count('"') % 2 == 1:
                hero_response = re.sub(r'^([^"]+)"', r'\1', hero_response, count=1)
            # Never ship a half-written clause if the LLM stopped without sentence punctuation
            if hero_response and hero_response[-1] not in '.!?"\'':
                trimmed = self._recover_from_truncated_reply(hero_response)
                if trimmed:
                    hero_response = trimmed
            # G4: If the user naturally passed/declined prior_target ("Pass, don't want to talk about 2026",
            # "can't remember") and the LLM moved on to a new asking_about field without capturing it,
            # mark prior_target as skipped so Hero doesn't loop back to it later.
            msg_l_norm = re.sub(r"[^\w\s']", " ", user_msg_clean.lower())
            natural_pass_markers = (
                "pass", "skip", "move on", "don't want", "dont want",
                "can't remember", "cannot remember", "cant remember",
                "nothing from", "nothing comes to mind", "no idea",
            )
            if (
                prior_target
                and prior_target != "user_name"
                and self._is_field_missing(prior_target)
                and asking_about
                and asking_about != prior_target
                and any(m in msg_l_norm for m in natural_pass_markers)
            ):
                self.skipped_fields.add(prior_target)
            elif (
                prior_target == "character_name"
                and self._is_field_missing("character_name")
                and not captured_field
                and any(p in msg_l_norm for p in ("like that", "love that", "love it", "sounds good", "that works", "yes", "yeah", "yep", "sure", "perfect", "cool"))
                and len(self.history) >= 2
            ):
                # User accepted a nickname Hero just suggested (e.g. "simply Unfiltered" + "Yeah, I like that.")
                prev_hero = next((h["text"] for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), "")
                sug_match = re.search(
                    r"(?:simply|call (?:you|it|her|him)|how about|word (?:that )?comes to mind is|nickname(?:\s+like)?)\s+[\"']?([A-Z][A-Za-z0-9' -]{1,24})[\"']?",
                    prev_hero,
                )
                if sug_match:
                    self.manifestation_data["character_name"] = sug_match.group(1).strip(" .,!?\"'")
                    if hero_response.rstrip().endswith("?") and any(w in hero_response.lower() for w in ("nickname", "label", "call that")):
                        trimmed_q = re.sub(r"[^.!?]*\?\s*$", "", hero_response).strip()
                        if trimmed_q:
                            hero_response = trimmed_q
                            next_missing = self._missing_fields()
                            if next_missing:
                                asking_about = next_missing[0]
            elif (
                prior_target
                and prior_target in ("pride_2026", "pride_2027", "movie_scene", "grounding_story")
                and self._is_field_missing(prior_target)
                and len(user_msg_clean.split()) >= 5
                and "?" not in user_msg_clean
                and not any(m in msg_l_norm for m in natural_pass_markers)
                and not any(ev in msg_l_norm for ev in ("nothing", "not sure", "dont know", "don't know", "exhausting", "hard year"))
                and (
                    prior_target != "pride_2027"
                    or bool(re.search(r"\b(2027|next year|want|hope|wish|dream|goal|build|launch|become|peace|grow|move|start|focus|feel|life|work|career|role|being)\b", msg_l_norm))
                )
            ):
                # LLM acknowledged a real answer without emitting CAPTURED_FIELD;
                # persist it and replace any redundant re-ask of prior_target.
                self.manifestation_data[prior_target] = user_msg_clean[:180]
                if asking_about == prior_target and hero_response.rstrip().endswith("?"):
                    trimmed_q = re.sub(r"[^.!?]*\?\s*$", "", hero_response).strip()
                    if trimmed_q:
                        hero_response = trimmed_q
                        next_missing = self._missing_fields()
                        if next_missing:
                            asking_about = next_missing[0]
                            stay_q = self._next_question_for(asking_about)
                            if stay_q:
                                hero_response = self._safe_append_line(hero_response, stay_q)
        else:
            target = self._missing_fields()[0] if self._missing_fields() else None
            if target is None:
                self.last_targeted_field = None
                return self._enter_mirror_phase(), "ceremonial"
            hero_response, captured_field, captured_val = self._fallback_turn(
                user_msg_clean, emotion_meta, prosody_meta, target, was_interrupted=was_interrupted
            )
            source = "fallback"
            if captured_field == "user_name" and captured_val:
                self.user_name = captured_val
                self.manifestation_data["user_name"] = self.user_name
            elif captured_field and captured_val and captured_field in self.manifestation_data:
                self.manifestation_data[captured_field] = captured_val

        if was_interrupted and not any(p in hero_response.lower()[:40] for p in ("got you", "understood", "i hear you")):
            hero_response = f"Got you. {hero_response}"

        missing = self._missing_fields()
        if not missing:
            self.last_targeted_field = None
            if self._already_asks_a_question(hero_response):
                # The LLM's own reply already asks something (e.g. "...what would you feel
                # proud of?") -- blindly tacking the mirror-ready line onto it produced two
                # questions in one turn. Let that question stand on its own this turn instead.
                return hero_response, source
            ready_line = self._enter_mirror_phase()
            hero_response = self._safe_append_line(hero_response, ready_line)
            return hero_response, source

        next_target = asking_about if asking_about in missing else missing[0]
        self.last_targeted_field = next_target
        if source == "fallback" and not self._already_asks_a_question(hero_response):
            stay_q = self._next_question_for(next_target)
            if stay_q:
                hero_response = self._safe_append_line(hero_response, stay_q)

        return hero_response, source

    def _run_mirror_turn(
        self,
        user_msg_clean: str,
        was_interrupted: bool,
        llm_result: Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]],
        src_name: str,
    ) -> Tuple[str, str]:
        if not self.mirror_text_sent:
            self.mirror_text_sent = True
            if llm_result and llm_result[0] and len(llm_result[0].strip()) >= 50:
                reply = re.sub(
                    r"\s*Consider your manifestation ready\.\s*We'll come back to you within the next 15 days with a surprise\.?",
                    "",
                    llm_result[0].strip(),
                    flags=re.IGNORECASE,
                ).strip()
                source = src_name
            else:
                reply = self._build_mirror_synthesis()
                source = "ceremonial"
            if was_interrupted and not any(p in reply.lower()[:40] for p in ("got you", "understood", "i hear you")):
                reply = f"Got you. {reply}"
            return reply, source

        self.mirror_turns += 1
        msg_l = user_msg_clean.lower()
        affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish"}
        affirm_phrases = ["feel that", "this is it", "feels true", "so true", "completely true", "resonates", "hits home", "finish it"]
        is_affirm = bool(set(re.findall(r"\b[a-z]+\b", msg_l)) & affirm_words) or any(p in msg_l for p in affirm_phrases)

        if is_affirm or self.mirror_turns >= 2 or not user_msg_clean:
            self.phase = "DONE"
            self.is_finished = True
            return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"

        if llm_result and llm_result[0]:
            reply = llm_result[0]
            source = src_name
        else:
            reply = "Take your time with that — does it feel close to the real you, or is there something still off?"
            source = "fallback"
        if was_interrupted and not any(p in reply.lower()[:40] for p in ("got you", "understood", "i hear you")):
            reply = f"Got you. {reply}"
        return reply, source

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
        stage_num, stage_name = self._compute_display_stage()
        self.current_stage = stage_num
        return {
            "source": source,
            "hero_response": hero_response,
            "current_stage": stage_num,
            "stage_name": stage_name,
            "is_finished": self.is_finished,
            "was_interrupted": was_interrupted,
            "emotion": emotion_meta,
            "prosody": prosody_meta,
            "trajectory": self.arc_engine.get_trajectory_summary(),
            "manifestation_board": self.manifestation_data,
            "skipped_fields": sorted(self.skipped_fields),
        }

    def _query_llm_sync(
        self,
        user_msg_clean: str,
        emotion_meta: Dict[str, Any],
        prosody_meta: Dict[str, Any],
    ) -> Tuple[Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]], str]:
        providers: List[Tuple[str, Any]] = [
            ("groq", self.call_groq_llm),
            ("gemini", self.call_gemini_llm),
        ]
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
    ) -> Tuple[Optional[Tuple[str, Optional[str], Optional[str], Optional[str]]], str]:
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
        """Process turn synchronously with field-driven goal-gating & context memory."""
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec
        )
        if early is not None:
            return early

        handled = self._handle_special_cases(user_msg_clean)
        if handled is not None:
            hero_response, source = handled
        elif self.phase == "MIRROR":
            llm_result, src_name = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
            hero_response, source = self._run_mirror_turn(user_msg_clean, was_interrupted, llm_result, src_name)
        else:
            if not self._missing_fields():
                hero_response, source = self._enter_mirror_phase(), "ceremonial"
                self.last_targeted_field = None
            else:
                llm_result, src_name = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
                hero_response, source = self._run_gather_turn(
                    user_msg_clean, emotion_meta, prosody_meta, was_interrupted, llm_result, src_name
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

        handled = self._handle_special_cases(user_msg_clean)
        if handled is not None:
            hero_response, source = handled
        elif self.phase == "MIRROR":
            llm_result, src_name = await self._query_llm_async(
                user_msg_clean, emotion_meta, prosody_meta, http_session=http_session
            )
            hero_response, source = self._run_mirror_turn(user_msg_clean, was_interrupted, llm_result, src_name)
        else:
            if not self._missing_fields():
                hero_response, source = self._enter_mirror_phase(), "ceremonial"
                self.last_targeted_field = None
            else:
                llm_result, src_name = await self._query_llm_async(
                    user_msg_clean, emotion_meta, prosody_meta, http_session=http_session
                )
                hero_response, source = self._run_gather_turn(
                    user_msg_clean, emotion_meta, prosody_meta, was_interrupted, llm_result, src_name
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
            (r"\bhis\b", "my"),
            (r"\bher\b", "my"),
        ]
        for pat, rep in replacements:
            s = re.sub(pat, rep, s, flags=re.IGNORECASE)
        return s

    @staticmethod
    def _already_asks_a_question(text: str) -> bool:
        """Check if a reply already asks a question near its end, not just whether '?' appears
        anywhere in it. A reply can legitimately contain a stray '?' mid-sentence (e.g. echoing
        the user's own question back near the START: "Is this real? I get why you'd wonder.")
        without actually asking the next question itself -- treating that as 'already asked'
        silently drops our own question and stalls the conversation. But a strict endswith("?")
        also misses the common case where the LLM asks its question and then tacks on a short
        trailing reassurance ("...what happened? Take your time."), which used to let a second,
        unrelated FIELD_STAY_OPTIONS question get appended on top. Looking for '?' within the
        last stretch of the reply instead of only its exact last character catches that case
        while still ignoring an early echoed '?'."""
        if not text:
            return False
        tail = text.strip()[-160:]
        if "?" in tail:
            return True
        last_sent = re.split(r"[.!?]+", text.strip())[-1].strip().lower()
        if not last_sent:
            parts = [p.strip().lower() for p in re.split(r"[.!?]+", text.strip()) if p.strip()]
            last_sent = parts[-1] if parts else ""
        prompt_starts = ("walk me ", "tell me ", "picture ", "think of ", "imagine ")
        return last_sent.startswith(prompt_starts)

    @staticmethod
    def _lower_clause(text: str) -> str:
        if not text:
            return ""
        if len(text) > 1 and not text.startswith(("I ", "I'", "I’")):
            return text[0].lower() + text[1:]
        return text

    DECLINED_VALUES = {
        "nothing", "none", "n/a", "na", "idk", "i don't know", "i dont know",
        "not sure", "no", "nope", "skip", "skipped", "pass", "whatever",
    }

    @classmethod
    def _value_or_placeholder(cls, field: str, value: str) -> str:
        """A vague/declined answer ("nothing", "idk", "skipped"...) can still end up stored as
        a field's raw value -- the LLM's own CAPTURED_VALUE sometimes echoes it verbatim rather
        than leaving the field empty. Used raw, that produces nonsense in the Mirror text, e.g.
        "What I carried through in 2026 (nothing) is living proof I don't quit." Swap it for the
        same generic placeholder _force_skip's fill_placeholder path already uses, so the
        sentence always reads like a real (if generic) statement instead of echoing a refusal."""
        if value.strip().lower() in cls.DECLINED_VALUES:
            return DEFAULT_PLACEHOLDERS.get(field, "")
        return value

    def _enrich_manifestation_board(self, emotion_meta: Dict[str, Any]) -> None:
        """Populate personalized affirmations, quote, and vision themes from questionnaire & conversation."""
        name = self.user_name or "Friend"
        p26 = self._value_or_placeholder(
            "pride_2026", self._clean_first_person(self.manifestation_data.get("pride_2026") or "")
        )
        p27 = self._value_or_placeholder(
            "pride_2027", self._clean_first_person(self.manifestation_data.get("pride_2027") or "")
        )
        char_name = (self.manifestation_data.get("character_name") or "").strip()
        grounding = self._value_or_placeholder(
            "grounding_story", self._clean_first_person(self.manifestation_data.get("grounding_story") or "")
        )
        scene = self._value_or_placeholder(
            "movie_scene", self._clean_first_person(self.manifestation_data.get("movie_scene") or "")
        )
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
            p27_second = re.sub(r"\bmy own\b", "your own", re.sub(r"\bmy\b", "your", p27_c, flags=re.IGNORECASE), flags=re.IGNORECASE)
            personal_quote = (
                f"{name}, the strength you showed in 2026 ({p26_c}) "
                f"is already carrying you toward 2027 — {p27_second} — one steady day at a time."
            )
        elif p27:
            p27_second = re.sub(r"\bmy own\b", "your own", re.sub(r"\bmy\b", "your", p27_c, flags=re.IGNORECASE), flags=re.IGNORECASE)
            personal_quote = (
                f"{name}, what you are calling in for 2027 ({p27_second}) is not a distant wish — "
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
