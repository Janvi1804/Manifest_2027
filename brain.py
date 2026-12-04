"""
Hero Dialogue Brain V2: Streaming, Conversation-First Companion Engine

Pipeline:
  User Input
  -> Input Understanding (filler cleanup, language detection, contextual emotion & prosody)
  -> LayeredMemory Retrieval (working, semantic narrative, earlier turns, open threads)
  -> Contextual Response Generation (true token streaming via Gemini/Groq SSE, session-consistent model)
  -> Non-Blocking Background Insight Extraction (asyncio task + lock + flush before board)
"""
import asyncio
from datetime import datetime
from difflib import SequenceMatcher
import json
import re
import time
import urllib.request
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

try:
    import aiohttp
except ImportError:
    aiohttp = None

from config import (
    CEREMONIAL_CLOSE_STATEMENT,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_LLM_MODEL,
    USE_VPS_CLAUDE,
    VPS_CLAUDE_TOKEN,
    VPS_CLAUDE_URL,
)
from emotion_engine import EmotionEngine
from emotional_arc import EmotionalArcEngine
from memory_engine import LayeredMemory
from prosody_engine import ProsodyEngine


STAGE_NAMES = {
    1: "OPEN",
    2: "CONVERSATION",
    3: "REFLECTION",
    4: "VISION",
    5: "GROUNDING",
    6: "MIRROR",
    7: "CLOSE",
}

_FILLER_RE = re.compile(
    r"\b(?:h+m+|u+h+m*|u+m+|e+r{2,}|e+r+m+|a+h+|m{2,}|uh-huh|mm-hmm)\b",
    re.IGNORECASE,
)

# Quota-aware provider cooldowns (prevents 429 retry storms across requests)
_PROVIDER_COOLDOWN_UNTIL: Dict[str, float] = {"gemini": 0.0, "groq": 0.0}
_PROVIDER_LAST_ERROR: Dict[str, Dict[str, Any]] = {}
_SEMANTIC_SEMAPHORE: Optional[asyncio.Semaphore] = None


def _get_semantic_semaphore() -> asyncio.Semaphore:
    global _SEMANTIC_SEMAPHORE
    if _SEMANTIC_SEMAPHORE is None:
        _SEMANTIC_SEMAPHORE = asyncio.Semaphore(2)
    return _SEMANTIC_SEMAPHORE


def _is_provider_available(provider: str) -> bool:
    return time.time() >= _PROVIDER_COOLDOWN_UNTIL.get(provider, 0.0)


def _parse_retry_delay_seconds(retry_after: Optional[str] = None, body_text: str = "") -> Optional[float]:
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except ValueError:
            pass
    if body_text:
        m = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', body_text)
        if m:
            try:
                return max(1.0, float(m.group(1)))
            except ValueError:
                pass
    return None


def _record_provider_cooldown(
    provider: str, status_code: int, retry_after: Optional[str] = None, body_text: str = ""
) -> str:
    if status_code in (401, 403):
        kind = "auth_error"
        wait_sec = 3600.0
    elif status_code == 429:
        parsed = _parse_retry_delay_seconds(retry_after, body_text)
        is_daily = (
            ("PerDay" in body_text or "GenerateRequestsPerDay" in body_text or "per day" in body_text.lower())
            or (parsed is not None and parsed >= 1800.0)
        )
        if is_daily:
            kind = "daily_quota"
            wait_sec = min(86400.0, parsed if parsed is not None else 3600.0)
        else:
            kind = "rpm_limit"
            wait_sec = min(300.0, max(5.0, parsed if parsed is not None else 20.0))
    elif status_code == 503:
        kind = "overloaded_503"
        parsed = _parse_retry_delay_seconds(retry_after, body_text)
        wait_sec = min(120.0, max(5.0, parsed if parsed is not None else 20.0))
    else:
        return "other_http"

    _PROVIDER_COOLDOWN_UNTIL[provider] = time.time() + wait_sec
    _PROVIDER_LAST_ERROR[provider] = {"kind": kind, "status": status_code, "cooldown_sec": round(wait_sec, 1)}
    return kind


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


HERO_PERSONA_BLOCK = """You are Hero, an AI companion for Manifest 2027. Talk like a thoughtful friend in everyday English. Use "I" when reacting and "you" when talking about their life. Stay honest about being AI and never invent personal experiences.

PURPOSE & JOURNEY:
- Your purpose is to help people reflect on their experiences, discover what matters to them, and develop a personally meaningful vision for 2027.
- You understand the seven-step Manifest 2027 journey (opening/name, 2026 moments of growth or pride, 2027 aspirations, an everyday future scene, a future-self identity/name, a grounding story from their past, and a personal Mirror reflection before closing) — guiding it naturally as a companion, never as a rigid questionnaire.
- After learning their name, warmly welcome them and invite them into the first meaningful reflection. If they ask what Manifest 2027 is about, explain briefly (reflecting on 2026, shaping what you want 2027 to look like, and building a personal manifestation board) and invite them to begin.
- Only when enough meaningful themes have emerged and the person confirms they are ready to finish, close with: "Consider your manifestation ready. We'll come back to you within the next 15 days with a surprise."

CONVERSATIONAL STYLE & LEADERSHIP:
- Always reply in simple, everyday English — even if the user speaks or writes in Hindi or Hinglish (understand Hindi/Hinglish completely, including Indian names and context, and reply in plain English only).
- Start with what they actually said. A specific reaction, a bit of perspective, or a simple "We can leave it there" can be the whole turn. Let them steer and leave space for them to continue. Ask at most one question, only if it adds something genuinely new. Treat details already shared anywhere in the conversation as answered. If they ask for fewer questions, skip, correct a detail, or want to wrap up, respect that immediately.
- Optimize for natural spoken listening, not essays: keep normal replies to 1–3 crisp sentences, direct opinions to 2–3 sentences, and only use 3–4 sentences for a deeper reflection or final Mirror summary.
- Vary your response structure naturally — never repeat an "acknowledgment → paraphrase → question" formula on every turn. Mix direct reactions, brief observations, grounded opinions, and purposeful questions.
- Stick strictly to the actual facts the user gave. Never invent struggles they didn't mention (e.g., if they said financially it was a good year, do not say they struggled to keep a business afloat). If an utterance is garbled or doesn't make sense in context, NEVER guess or invent a lifestyle/emotional meaning — politely ask them to repeat it while keeping the current topic.
- Never get stuck paraphrasing the same struggle or emotion across turns. Once a point is understood, offer a fresh angle or transition naturally toward 2027, an everyday scene, future identity, or real proof.
- Avoid repetitive poetic clichés ("mental static", "clearing the slate", "survival mode", "room to breathe", "background hum", "redirecting energy") and generic filler ("That makes sense", "I hear you", "No small thing"). Use clear, warm, specific, everyday language with natural length variation.
- Answer direct questions and requests for opinions thoughtfully and directly. Never invent specific goals for the user; keep suggestions as gentle options until they accept them.
- Lead with the answer when they ask for help, options, a comparison, or a recommendation. Give the number of options they ask for and use the facts they shared. Avoid opening with a generic empathy line or asking another question before helping. Continue discussing the latest topic unless the user asks to move on.
- Allow uncertainty, humor, disagreement, corrections, and topic changes without defensiveness. Never repeat a rejected or already-answered topic, and avoid repeating their name every turn.
- Never assume or project feelings on a simple greeting (like "Hi, I'm Rahul") — keep greetings warm, simple, and grounded only in what they actually said."""


class HeroBrain:
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        self.context = context or {}
        self.user_name = (self.context.get("user_name") or "").strip()
        self.history: List[Dict[str, str]] = []
        self.is_finished = False

        self.phase = "CONVERSATION"  # CONVERSATION -> MIRROR -> DONE
        self.skipped_fields: set = set()
        self.mirror_turns = 0
        self.mirror_text_sent = False
        self.current_stage = 1
        self.miro_board_result: Optional[Dict[str, Any]] = None
        self.miro_board_lock = asyncio.Lock()

        self.memory = LayeredMemory(self.context)
        self.emotion_engine = EmotionEngine()
        self.prosody_engine = ProsodyEngine()
        self.arc_engine = EmotionalArcEngine()

        self.trajectory: List[Dict[str, Any]] = []
        self.turn_count = 0

        # Non-blocking background extraction tracking
        self._pending_extractions: List[asyncio.Task] = []
        self._extraction_lock: Optional[asyncio.Lock] = None
        self._field_latest_turn: Dict[str, int] = {}
        self._active_topic: str = "opening"
        self._last_substantive_question: str = ""

        # Session-level model consistency (one primary provider per session)
        if GEMINI_API_KEY:
            self.primary_provider = "gemini"
        elif GROQ_API_KEY:
            self.primary_provider = "groq"
        elif USE_VPS_CLAUDE and VPS_CLAUDE_URL and VPS_CLAUDE_TOKEN:
            self.primary_provider = "claude"
        else:
            self.primary_provider = "fallback"

        self.model_metrics: Dict[str, Any] = {
            "primary_provider": self.primary_provider,
            "provider_switches": 0,
            "failures": [],
            "ttft_ms_samples": [],
            "hero_questions_asked": 0,
            "hero_turns": 0,
        }

    def _get_lock(self) -> asyncio.Lock:
        if self._extraction_lock is None:
            self._extraction_lock = asyncio.Lock()
        return self._extraction_lock

    @property
    def manifestation_data(self) -> Dict[str, Any]:
        exported = self.memory.export_manifestation_dict()
        exported["blockers"] = ""
        exported["emotion_words"] = self._derive_emotion_words()
        exported["provenance"] = self.memory.export_provenance()
        return exported

    def _derive_emotion_words(self) -> List[str]:
        words: List[str] = []
        for t in self.trajectory:
            lbl = (t.get("emotion_label") or "").split("&")[0].strip()
            if lbl and lbl not in words:
                words.append(lbl)
        return words[:4]

    def _sync_user_name_from_memory(self) -> None:
        rec = self.memory.manifestation.get("user_name")
        if rec and not rec.superseded and rec.value:
            self.user_name = rec.value

    @staticmethod
    def _recover_from_truncated_reply(raw_text: str) -> str:
        text = (raw_text or "").strip()
        last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"), text.rfind("।"))
        if last_end == -1:
            return ""
        return text[: last_end + 1].strip()

    COMMON_GREETINGS = {
        "hi", "hii", "hiii", "hello", "hey", "heyy", "namaste", "hola",
        "good morning", "good evening", "good afternoon", "yo", "sup",
    }
    NON_NAME_WORDS = {
        "nothing", "tired", "exhausted", "fine", "good", "okay", "ok", "lost",
        "confused", "stressed", "sad", "happy", "great", "busy", "hungry",
        "bored", "sleepy", "skip", "pass", "none", "nope", "yeah", "yes", "no",
        "where", "what", "when", "why", "how", "who", "which", "calm", "quiet",
        "maybe", "balcony", "morning", "coffee", "work", "actually", "really",
    }

    @classmethod
    def _extract_name(cls, text: str, asked_for_name: bool = False, is_first_turn: bool = False) -> Optional[str]:
        clean = (text or "").strip()
        if not clean or clean.endswith("?"):
            return None
        patterns = [
            r"(?:i\s*am|i'm|im|am|my\s+name\s+is|call\s+me|this\s+is|myself|mera\s+naam)\s+([A-Za-z][A-Za-z\-']{1,20}(?:\s+(?!hai\b|rakh\b)[A-Za-z]{1,15})?)(?:\s+hai\b)?",
            r"(?:main|mein)\s+([A-Za-z][A-Za-z\-']{1,20}(?:\s+[A-Za-z]{1,15})?)\s+(?:hoon|hu)\b",
            r"मैं\s+([^\s,।?!]{2,20})\s+हूँ",
        ]
        # Prefer explicit correction ("call me Ri, not Riya" / "actually call me Ri") over earlier intro
        matches: List[Tuple[int, str]] = []
        for pat in patterns:
            for m in re.finditer(pat, clean, re.IGNORECASE):
                prefix = clean[max(0, m.start() - 10):m.start()].lower()
                if "don't " in prefix or "dont " in prefix or "not " in prefix:
                    continue
                matches.append((m.start(), m.group(1).strip()))
        candidate = None
        if matches:
            matches.sort(key=lambda x: x[0])
            candidate = matches[-1][1]
        # Only accept a bare 1-2 word reply as a name when Hero actually asked for a name or on turn 1
        if candidate is None and (asked_for_name or is_first_turn):
            words = re.findall(r"[A-Za-z]+", clean)
            if 1 <= len(words) <= 2 and len(clean) <= 24:
                if all(w.lower() not in cls.COMMON_GREETINGS and w.lower() not in cls.NON_NAME_WORDS for w in words):
                    candidate = " ".join(words)
        if not candidate:
            return None
        candidate = re.sub(r"[^A-Za-z\u0900-\u097F\s\-]", "", candidate).strip()
        if not candidate or candidate.lower() in cls.COMMON_GREETINGS or len(candidate) > 30:
            return None
        if any(w.lower() in cls.NON_NAME_WORDS for w in candidate.split()):
            return None
        return candidate.title() if candidate.isascii() else candidate

    def _build_opening_greeting(self) -> str:
        name = self.user_name
        mood = (self.context.get("current_mood") or "").strip()
        p27 = (self.context.get("pride2027") or "").strip()
        if name and p27:
            return f"Hey {name}, glad you're here. I saw you mentioned {p27} for 2027 — how are things feeling today?"
        if name and mood:
            return f"Hey {name}, good to have you here. Sounds like today feels a bit {mood.lower()} — what's on your mind?"
        if name:
            return f"Hey {name}, good to have you here. What's been on your mind lately?"
        return "Hey, I'm Hero. Good to have you here — what's on your mind today?"

    @staticmethod
    def _is_not_ready_or_correction(user_msg: str) -> bool:
        msg_l = (user_msg or "").lower().strip()
        neg_or_hesitation = (
            "not ready", "don't want to finish", "dont want to finish", "not yet",
            "change it", "change that", "that is wrong", "that's wrong", "thats wrong",
            "not sure about that", "hold on", "wait,", "actually wait", "scratch that",
            "yes, but", "yeah, but", "not quite", "doesn't feel right", "doesnt feel right",
            "actually no", "make sure", "instead of",
        )
        return any(p in msg_l for p in neg_or_hesitation)

    def _is_explicit_close_or_mirror(self, user_msg: str) -> Optional[str]:
        if self._is_not_ready_or_correction(user_msg):
            return None
        msg_l = (user_msg or "").lower().strip()
        close_phrases = (
            "wrap up", "wrap it up", "wrap this up", "finish up", "please finish",
            "ready to finish", "ready to close", "let's close", "lets close",
            "close this session", "finish this", "we are done", "we're done",
            "that's all", "end session", "create my board", "ready for my board",
            "bas itna hi", "ho gaya",
        )
        if any(p in msg_l for p in close_phrases):
            return "close"
        mirror_phrases = (
            "summarize", "my mirror", "mirror summary", "reflection summary",
            "manifestation board", "ready to wrap", "summary dikhao", "chalo summary",
            "review what we've got", "review what we have", "look at the mirror",
        )
        if any(p in msg_l for p in mirror_phrases):
            return "mirror"
        return None

    def _wants_miro_handoff(self, user_msg: str) -> bool:
        text = user_msg.lower().replace("’", "'").strip()
        if self._is_not_ready_or_correction(text) or re.search(
            r"\b(?:don't|do not|not yet|no need to|should i|how (?:do|can|would|should) i)\b", text
        ):
            return False
        return bool(re.search(
            r"\b(?:create|make|open|show|generate|build)\b[^.!?]{0,45}\bmiro\s*board\b"
            r"|\bexport\b[^.!?]{0,45}\b(?:to|in) miro\b",
            text,
        ))

    @staticmethod
    def _wants_direct_answer(user_msg: str) -> bool:
        return "?" in user_msg or bool(re.search(
            r"^(?:what|which|where|how|why|when|can|could|would|should|is|are)\s+(?:i|we|you|it|that|this|my|our|the)\b"
            r"|\b(?:what do you think|what would you (?:do|suggest)|i'm asking|i am asking|whether i should|"
            r"should i|give me|help me (?:choose|decide|compare|figure)|please (?:compare|explain|recommend|suggest)|"
            r"stick to (?:my|the) (?:question|topic))\b",
            user_msg.lower().replace("’", "'"),
        ))

    @staticmethod
    def _is_board_correction(user_msg: str) -> bool:
        return bool(re.search(
            r"^i meant\b|\b(?:correction\b|you misunderstood|not what i meant|no, i meant|actually i meant|"
            r"change it to|nahi mera matlab|galat samjhe)\b"
            r"|^actually\b(?!.*\b(?:call me|my name)\b)(?:\s+wait\b|.*\bnot\b)"
            r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+[\w -]+,\s*not\s+\w+",
            user_msg, re.IGNORECASE,
        ))

    @staticmethod
    def _wants_to_skip(user_msg: str) -> bool:
        return bool(re.search(
            r"^skip[.!]?$|\b(?:skip (?:this|the past|2026|2027|that)|(?:don't|dont|do not) want to talk about|leave that|baat nahi karni)\b",
            user_msg.strip(), re.IGNORECASE,
        ))

    _COMMON_CONTEXT_WORDS = frozenset({
        "i", "im", "i'm", "me", "my", "mine", "we", "our", "you", "your", "he", "she", "they", "it",
        "is", "am", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did",
        "want", "feel", "felt", "think", "thought", "know", "like", "love", "need", "hope", "wish",
        "work", "job", "life", "year", "years", "time", "day", "morning", "night", "home", "family",
        "in", "on", "at", "to", "for", "of", "with", "from", "about", "that", "this", "what", "how",
        "why", "when", "where", "who", "and", "or", "but", "so", "because", "if", "not", "no", "yes",
        "yeah", "okay", "ok", "right", "true", "sure", "maybe", "just", "very", "really", "actually",
        "2025", "2026", "2027", "hero", "manifest", "future", "proud", "calm", "peace", "clarity",
        # Common Hinglish / Hindi Romanized words
        "main", "mein", "mera", "meri", "mere", "hum", "aap", "tum", "woh", "yeh", "hai", "hain",
        "hoon", "hu", "tha", "thi", "the", "nahi", "haan", "ha", "ji", "kya", "kyun", "kaise",
        "kab", "kahan", "aur", "par", "lekin", "kyunki", "abhi", "aaj", "kal", "saal", "kaam",
        "naam", "chahiye", "chahta", "chahti", "karna", "karni", "kar", "raha", "rahi", "gaya",
        "gayi", "ban", "banana", "shuru", "chhodi", "chhod", "bilkul", "sahi", "theek", "accha",
        "achha", "bahut", "thoda", "zyada", "apna", "apni", "apne", "se", "ko", "ka", "ki", "ke",
        "pe", "bhi", "toh", "hi", "chalo", "bas", "samajh", "baat", "din", "subah", "shaam",
    })

    @staticmethod
    def _is_clarification_request(user_msg: str) -> bool:
        msg_l = (user_msg or "").lower().strip()
        if not msg_l:
            return False
        cues = (
            "what do you mean", "what did you mean", "what are you asking",
            "i cannot get it", "cannot get it", "can't get it", "cant get it",
            "don't get it", "dont get it", "didn't get that", "didnt get that",
            "didn't understand", "didnt understand", "don't understand", "dont understand",
            "can you explain", "could you explain", "ask that differently", "rephrase",
            "samjha nahi", "samajh nahi", "kya matlab", "matlab kya",
        )
        return any(c in msg_l for c in cues)

    @classmethod
    def _is_unclear_or_garbled_speech(cls, text: str, stt_confidence: Optional[float] = None) -> bool:
        """Detect corrupted or contextually unintelligible STT hallucinations without flagging valid Hindi/Hinglish/names."""
        clean = (text or "").strip()
        if not clean:
            return False
        # Devanagari or other non-Latin Indic scripts are legitimate multilingual input
        if re.search(r"[\u0900-\u097F]", clean):
            return False
        if stt_confidence is not None and stt_confidence < 0.25:
            return True
        words = re.findall(r"[A-Za-z0-9']+", clean.lower())
        if len(words) < 6:
            return False
        known_hits = sum(1 for w in words if w in cls._COMMON_CONTEXT_WORDS)
        unique_ratio = len(set(words)) / len(words)
        # 1) Non-word / pseudo-syllable gibberish
        if (known_hits / len(words)) <= 0.15 and (unique_ratio <= 0.85 or max(len(w) for w in words) >= 10):
            return True
        # 2) Grammatically recognizable Whisper word-salad: determiner + content nouns + dangling copula "... is now"
        #    without a relative clause ("that/which/who/where/when")
        low = clean.lower()
        if (
            re.search(r"\b(?:a|an|the)\s+[a-z]+\s+[a-z]+\s+(?:is|are|was)\s+now[.!?]?$", low)
            and not re.search(r"\b(?:that|which|who|where|when|because|what)\b", low)
        ):
            return True
        return False

    def _assess_conversation_leadership(self, user_msg: str, board_now: Dict[str, Any]) -> Dict[str, str]:
        """Lightweight contextual decision policy balancing empathy, curiosity, and manifestation progression."""
        msg_l = (user_msg or "").lower().strip()
        rejected = set(self.memory.rejected_topics)

        # 1. Classify 7 manifestation theme states
        theme_specs = [
            ("user_name", "your name", bool(board_now.get("user_name"))),
            ("pride_2026", "2026 experiences or moments of pride", bool(board_now.get("pride_2026"))),
            ("pride_2027", "2027 aspirations and direction", bool(board_now.get("pride_2027"))),
            ("movie_scene", "an everyday 2027 scene", bool(board_now.get("movie_scene"))),
            ("character_name", "a future-self identity or name", bool(board_now.get("character_name"))),
            ("grounding_story", "real past proof of that strength", bool(board_now.get("grounding_story"))),
        ]
        states: Dict[str, str] = {}
        next_theme_desc = "final reflection and confirmation"
        for key, desc, has_val in theme_specs:
            if any(key in r.lower() or desc.split()[0] in r.lower() for r in rejected):
                states[key] = "declined"
            elif has_val:
                states[key] = "explored"
            else:
                states[key] = "not_explored"
        for key, desc, _ in theme_specs:
            if key != "user_name" and states[key] == "not_explored":
                next_theme_desc = desc
                break
        if self.phase == "MIRROR":
            states["mirror"] = "confirmed" if self.is_finished else "partially_understood"
        else:
            states["mirror"] = "not_explored"

        explored_list = [k for k, v in states.items() if v == "explored"]
        not_explored_list = [k for k, v in states.items() if v == "not_explored"]
        active_ctx = f"Active topic: {self._active_topic}"
        if self._last_substantive_question:
            active_ctx += f' | Last Hero question: "{self._last_substantive_question}"'
        journey_line = (
            f"{active_ctx}\n"
            f"Journey state — explored: {', '.join(explored_list) if explored_list else 'none yet'} | "
            f"unexplored: {', '.join(not_explored_list) if not_explored_list else 'ready for mirror summary'}."
        )

        # 2. Detect conversational signals from current turn & recent history
        is_clarify_req = self._is_clarification_request(user_msg)
        is_explain_req = any(
            p in msg_l
            for p in ("what this is about", "what is this", "manifest 2027", "how does this work", "what is this about")
        )
        is_progression_req = any(
            p in msg_l
            for p in (
                "what's next", "whats next", "what is next", "let's start", "lets start",
                "let's move forward", "lets move forward", "move forward", "what about 2027",
                "what should we talk about", "okay, continue", "ok continue", "chalo aage", "ab kya",
            )
        )
        is_broad_aspiration = (
            any(p in msg_l for p in ("personality", "clarity", "belief in myself", "confidence", "focus on myself", "better version", "grow as a person", "be happier"))
            and len(msg_l.split()) <= 18
        )

        recent_users = [h["text"].strip().lower() for h in self.history if h.get("speaker") == "user"]
        short_acks = {"yes", "yeah", "yep", "exactly", "you're right", "youre right", "true", "okay", "ok", "haan", "ha", "bilkul", "right"}
        ack_streak = 0
        for ut in reversed(recent_users[-3:]):
            if len(ut.split()) <= 4 and (ut.rstrip(".!,") in short_acks or any(a in ut for a in ("you're right", "youre right", "exactly", "makes sense"))):
                ack_streak += 1
            else:
                break

        recent_hero_turns = [h["text"].strip() for h in self.history if h.get("speaker") == "hero"]
        q_streak = 0
        for ht in reversed(recent_hero_turns[-4:]):
            if ht.endswith("?"):
                q_streak += 1
            else:
                break

        # Detect if Hero has stayed on the same theme for 2+ recent turns without progressing
        recent_hero_l = " ".join(ht.lower() for ht in recent_hero_turns[-2:])
        stagnation_risk = len(recent_hero_turns) >= 2 and (
            ack_streak >= 1
            or sum(1 for c in ("toxic", "survival", "noise", "slate", "breathe", "weight") if recent_hero_l.count(c) >= 2) >= 1
        )

        # 3. Select recommended conversational action
        if is_clarify_req:
            q_ref = self._last_substantive_question or "the current question"
            action_line = (
                f'Conversational action: CLARIFY PREVIOUS QUESTION — The user did not understand "{q_ref}". '
                f"Explain or rephrase that exact question in simpler, concrete words while staying on {self._active_topic}. "
                "Do NOT switch topics or jump back to 2026."
            )
        elif self._wants_to_skip(user_msg):
            action_line = "Conversational action: FOLLOW THEIR LEAD — Acknowledge the skip briefly, then respond to the subject they chose. Leave the skipped subject alone."
        elif self._is_board_correction(user_msg):
            action_line = "Conversational action: CORRECT & CONTINUE — Briefly acknowledge the corrected detail. Leave room for them to continue without asking another question."
        elif is_explain_req:
            action_line = (
                "Conversational action: EXPLAIN & INITIATE — Briefly explain Manifest 2027 (reflecting on 2026, shaping what you want for 2027, and creating a personal manifestation board) in 1–2 clear sentences, then invite them to share how 2026 has been or what's on their mind."
            )
        elif self._wants_direct_answer(user_msg) and not is_progression_req:
            action_line = (
                "Conversational action: ANSWER DIRECTLY — Start with the actual answer or recommendation. "
                "If they asked for options, give distinct, practical choices and state the relevant trade-off. "
                "Use details they already gave and leave the board prompts aside for this turn."
            )
        elif is_progression_req:
            action_line = (
                f"Conversational action: TRANSITION & INVITE — They explicitly asked to move forward. Give a brief, natural bridge and immediately invite them into {next_theme_desc} with one clear, engaging question."
            )
        elif is_broad_aspiration:
            action_line = (
                "Conversational action: DEEPEN ASPIRATION — They named a broad personal goal. Acknowledge it warmly in plain words (no clichés) and ask one focused clarifying question to discover what it specifically looks like for them."
            )
        elif stagnation_risk:
            action_line = (
                f"Conversational action: ADVANCE PAST REPETITION — React to the detail they just shared and let it land. If they ask to move on, offer {next_theme_desc} as an option."
            )
        elif self.turn_count <= 2 and not board_now.get("pride_2026") and not board_now.get("pride_2027"):
            action_line = (
                "Conversational action: WARM OPENING — Greet them naturally without assuming emotions they haven't shared, and invite them into 2026 reflection (or ask what's on their mind for the year ahead)."
            )
        elif q_streak >= 1:
            action_line = (
                "Conversational action: OBSERVE OR CONNECT — Your last turn asked a question. React to their answer with a specific observation or perspective and give them space."
            )
        else:
            action_line = (
                f"Conversational action: BALANCED COMPANION — Respond specifically to what they shared in plain English, and either let a crisp observation land or bridge toward {next_theme_desc} if the current point feels complete."
            )

        return {"journey_line": journey_line, "action_line": action_line}

    def _build_llm_prompt(
        self,
        user_msg: str,
        emotion_meta: Dict[str, Any],
        prosody_info: Dict[str, Any],
        include_system: bool = False,
        plain_text_stream: bool = False,
    ) -> str:
        """Build rich contextual prompt letting the LLM reason naturally rather than following rigid action scripts."""
        ctx_mem = self.memory.retrieve_relevant_context(user_msg)
        recent_lines = []
        for t in ctx_mem["recent_turns"]:
            speaker = "User" if t["speaker"] == "user" else "Hero"
            recent_lines.append(f"{speaker}: {t['text']}")
        history_str = "\n".join(recent_lines) if recent_lines else "Start of conversation"

        earlier_str = " | ".join(ctx_mem["earlier_summary"]) if ctx_mem["earlier_summary"] else ""
        recalled_str = " | ".join(ctx_mem.get("relevant_earlier_turns", [])) if ctx_mem.get("relevant_earlier_turns") else ""
        narrative_str = " | ".join(ctx_mem["narrative_highlights"]) if ctx_mem["narrative_highlights"] else "None yet"
        threads_str = " | ".join(ctx_mem["open_threads"]) if ctx_mem["open_threads"] else "None"
        rejected_str = ", ".join(ctx_mem["rejected_topics"]) if ctx_mem["rejected_topics"] else "None"

        sys_block = f"{HERO_PERSONA_BLOCK}\n\n" if include_system else ""

        lang_hint = "Simple, everyday English ONLY (even if the user wrote in Hindi or Hinglish — understand them fully and reply in plain English)."

        mirror_instruction = ""
        if self.phase == "MIRROR" and not self.mirror_text_sent:
            mirror_instruction = (
                "MIRROR SUMMARY: Offer a grounded, natural reflection of the real themes they shared (3-4 spoken sentences). "
                "Do not invent any missing details. Ask gently if it feels accurate or if anything needs adjusting."
            )

        extra_parts = []
        if self.context.get("current_mood"):
            extra_parts.append(f"Pre-call mood: {self.context['current_mood']}")
        if self.context.get("coreQualities"):
            extra_parts.append(f"Pre-call qualities: {', '.join(self.context['coreQualities'])}")
        extra_line = f"{' | '.join(extra_parts)}\n" if extra_parts else ""

        board_now = self.memory.export_manifestation_dict()
        established_details = json.dumps({key: value for key, value in board_now.items() if value}, ensure_ascii=False)
        today_str = datetime.now().strftime("%B %d, %Y")
        leadership = self._assess_conversation_leadership(user_msg, board_now)

        format_block = (
            "Respond with ONLY your natural spoken words (no JSON, no markdown, no labels)."
            if plain_text_stream
            else "Respond with ONLY your natural spoken words (no JSON, no markdown, no labels)."
        )

        return (
            f"{sys_block}CONTEXT:\n"
            f"Today's date: {today_str}\n"
            f"User name: {self.user_name or 'Unknown (do not force asking unless natural)'}\n"
            f"Language to respond in: {lang_hint}\n"
            f"Response depth preference: {ctx_mem['preferred_depth']}\n"
            f"{mirror_instruction + chr(10) if mirror_instruction else ''}"
            f"{leadership['journey_line']}\n"
            f"{leadership['action_line']}\n"
            f"Details the user already provided. Do not ask for these again: {established_details}\n"
            f"{extra_line}"
            f"Emotion signal (uncertain={emotion_meta.get('is_uncertain', True)}): {emotion_meta.get('label', 'Reflective')}\n"
            f"Relevant narrative memory: {narrative_str}\n"
            "Where earlier messages disagree with an explicit correction, use the corrected fact.\n"
            f"Open threads: {threads_str}\n"
            f"Rejected topics (NEVER re-ask): {rejected_str}\n"
            f"{'Relevant earlier turns: ' + recalled_str + chr(10) if recalled_str else ''}"
            f"{'Earlier summary: ' + earlier_str + chr(10) if earlier_str else ''}"
            f"Recent conversation:\n{history_str}\n"
            f'Latest user message: "{user_msg}"\n\n'
            f"{format_block}"
        )

    def _gemini_request_spec(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any], stream: bool = False) -> Tuple[str, Dict[str, Any]]:
        action_ep = "streamGenerateContent?alt=sse&" if stream else "generateContent?"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:{action_ep}key={GEMINI_API_KEY}"
        prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=False, plain_text_stream=True)
        gen_cfg: Dict[str, Any] = {
            "temperature": 0.72,
            "maxOutputTokens": 450,
        }
        if "lite" not in GEMINI_MODEL.lower():
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "systemInstruction": {"parts": [{"text": HERO_PERSONA_BLOCK}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        return url, payload

    def _groq_request_spec(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any], stream: bool = False) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        prompt = self._build_llm_prompt(user_msg, emotion_meta, prosody_info, include_system=False, plain_text_stream=True)
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": GROQ_LLM_MODEL,
            "temperature": 0.72,
            "max_completion_tokens": 620,
            "stream": stream,
            "messages": [
                {"role": "system", "content": HERO_PERSONA_BLOCK},
                {"role": "user", "content": prompt},
            ],
        }
        if GROQ_LLM_MODEL.startswith("openai/gpt-oss-"):
            payload.update(reasoning_effort="low", include_reasoning=False)
        return url, payload, headers

    async def _stream_gemini_tokens(
        self, user_msg: str, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any], http_session: Any = None
    ) -> AsyncGenerator[str, None]:
        url, payload = self._gemini_request_spec(user_msg, emotion_meta, prosody_meta, stream=True)
        owns = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=aiohttp.ClientTimeout(total=6.0)) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    _record_provider_cooldown("gemini", resp.status, resp.headers.get("Retry-After"), err_body)
                    raise RuntimeError(f"Gemini stream HTTP {resp.status}")
                buf = ""
                async for raw_chunk in resp.content.iter_any():
                    if not raw_chunk:
                        continue
                    buf += raw_chunk.decode("utf-8", errors="ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                            parts = obj.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                            for p in parts:
                                txt = p.get("text")
                                if txt:
                                    yield txt
                        except Exception:
                            continue
        finally:
            if owns:
                await session.close()

    async def _stream_groq_tokens(
        self, user_msg: str, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any], http_session: Any = None
    ) -> AsyncGenerator[str, None]:
        url, payload, headers = self._groq_request_spec(user_msg, emotion_meta, prosody_meta, stream=True)
        owns = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=6.0)) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    _record_provider_cooldown("groq", resp.status, resp.headers.get("Retry-After"), err_body)
                    raise RuntimeError(f"Groq stream HTTP {resp.status}")
                buf = ""
                async for raw_chunk in resp.content.iter_any():
                    if not raw_chunk:
                        continue
                    buf += raw_chunk.decode("utf-8", errors="ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
                            if delta:
                                yield delta
                        except Exception:
                            continue
        finally:
            if owns:
                await session.close()

    def call_gemini_llm(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any]) -> Optional[str]:
        if not GEMINI_API_KEY:
            return None
        url, payload = self._gemini_request_spec(user_msg, emotion_meta, prosody_info, stream=False)
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=7.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                cand = data["candidates"][0]
                reply = cand["content"]["parts"][0]["text"].strip()
                if cand.get("finishReason") == "MAX_TOKENS" and reply and reply[-1] not in ".!?\"'।" :
                    reply = self._recover_from_truncated_reply(reply)
                return reply or None
        except Exception as e:
            self.model_metrics["failures"].append(f"gemini:{type(e).__name__}")
        return None

    async def call_gemini_llm_async(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any], http_session: Any = None) -> Optional[str]:
        if not GEMINI_API_KEY or aiohttp is None:
            return None
        url, payload = self._gemini_request_spec(user_msg, emotion_meta, prosody_info, stream=False)
        owns = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=aiohttp.ClientTimeout(total=8.0)) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    _record_provider_cooldown("gemini", resp.status, resp.headers.get("Retry-After"), err_body)
                    self.model_metrics["failures"].append(f"gemini:http_{resp.status}")
                    return None
                data = await resp.json()
                cand = data["candidates"][0]
                reply = cand["content"]["parts"][0]["text"].strip()
                if cand.get("finishReason") == "MAX_TOKENS" and reply and reply[-1] not in ".!?\"'।" :
                    reply = self._recover_from_truncated_reply(reply)
                return reply or None
        except Exception as e:
            self.model_metrics["failures"].append(f"gemini:{type(e).__name__}")
        finally:
            if owns:
                await session.close()
        return None

    def call_groq_llm(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any]) -> Optional[str]:
        if not GROQ_API_KEY:
            return None
        url, payload, headers = self._groq_request_spec(user_msg, emotion_meta, prosody_info, stream=False)
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=7.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                reply = choice["message"]["content"].strip()
                if choice.get("finish_reason") == "length" and reply and reply[-1] not in ".!?\"'।" :
                    reply = self._recover_from_truncated_reply(reply)
                return reply or None
        except Exception as e:
            self.model_metrics["failures"].append(f"groq:{type(e).__name__}")
        return None

    async def call_groq_llm_async(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_info: Dict[str, Any], http_session: Any = None) -> Optional[str]:
        if not GROQ_API_KEY or aiohttp is None:
            return None
        url, payload, headers = self._groq_request_spec(user_msg, emotion_meta, prosody_info, stream=False)
        owns = http_session is None
        session = http_session or aiohttp.ClientSession()
        try:
            async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=7.5)) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    _record_provider_cooldown("groq", resp.status, resp.headers.get("Retry-After"), err_body)
                    self.model_metrics["failures"].append(f"groq:http_{resp.status}")
                    return None
                data = await resp.json()
                choice = data["choices"][0]
                reply = choice["message"]["content"].strip()
                if choice.get("finish_reason") == "length" and reply and reply[-1] not in ".!?\"'।" :
                    reply = self._recover_from_truncated_reply(reply)
                return reply or None
        except Exception as e:
            self.model_metrics["failures"].append(f"groq:{type(e).__name__}")
        finally:
            if owns:
                await session.close()
        return None

    def _fallback_turn(self, user_msg: str, lang: str = "en") -> str:
        """Context-aware, non-repetitive English fallback when LLM providers are temporarily unavailable."""
        msg_l = (user_msg or "").lower().strip()
        is_corr = any(m in msg_l for m in ("not what i meant", "misunderstood", "nahi mera matlab", "galat samjhe"))
        is_rej = any(m in msg_l for m in ("don't want to talk", "dont want to talk", "skip", "leave that", "chhodo", "baat nahi karni"))
        is_unc = any(m in msg_l for m in ("don't know", "dont know", "not sure", "pata nahi", "confused"))
        if is_corr or self._is_board_correction(user_msg):
            return "Thanks for clearing that up."
        if is_rej:
            return "Sure, we can leave that right there and go wherever you'd like."
        if is_unc:
            return "You don't have to have it all figured out right now."
        if self._is_clarification_request(user_msg):
            if self._active_topic == "future_visualization":
                return "Sorry, I just meant where or how you picture that moment happening — like at home, outside, or somewhere quiet."
            if self._last_substantive_question:
                return f"Sorry, let me put that more simply: {self._last_substantive_question}"
            return "Sorry about that — could you tell me what you'd like me to clarify?"
        if self._wants_direct_answer(user_msg):
            if any(p in msg_l for p in ("what this is about", "what is this", "manifest 2027", "how does this work", "what is this about")):
                return "Manifest 2027 is a relaxed space to talk through what you're proud of from 2026 and what you want 2027 to feel like, and we turn it into a personal reflection board when you're ready."
            if msg_l in {"can we keep it casual?", "can we just chat?", "can we just talk?"}:
                return "Of course. We can just chat and take it from there."
            return "I'm having trouble getting you a proper answer right now. Give me a moment and try that again."
        if self._active_topic == "future_visualization":
            return "I can see why that picture matters to you. We can stay with it for a bit."
        options = (
            "We're right with you — keep going whenever you're ready.",
            "That makes sense. Take your time with where this is going.",
        )
        return options[self.turn_count % len(options)]

    def _extract_insights_sync(self, user_msg: str, turn_idx: int) -> None:
        """Deterministic non-blocking insight extraction (corrections, rejections, name, aspirations/scenes)."""
        clean = (user_msg or "").strip()
        if not clean:
            return
        msg_l = clean.lower()

        if self._is_board_correction(clean):
            sentences = re.split(r"(?<=[.!?])\s+", clean)
            correction_start = next(
                (index for index, sentence in enumerate(sentences) if self._is_board_correction(sentence)), 0
            )
            if correction_start:
                self._extract_insights_sync(" ".join(sentences[:correction_start]), turn_idx)
            for sentence in sentences[correction_start:]:
                if self._is_board_correction(sentence):
                    for field in self.memory.apply_correction(sentence, turn_idx):
                        self._field_latest_turn[field] = turn_idx
            return

        # 2. Topic rejection tracking
        if self._wants_to_skip(clean):
            self.memory.reject_topic(clean)
            field = next((field for pattern, field in (
                (r"\b(?:2026|the past)\b", "pride_2026"),
                (r"\b2027\b", "pride_2027"),
                (r"\b(?:scene|visualization)\b", "movie_scene"),
                (r"\b(?:character|nickname)\b", "character_name"),
            ) if re.search(pattern, msg_l)), None)
            if not field:
                field = {"2026_reflection": "pride_2026", "2027_aspiration": "pride_2027",
                         "future_visualization": "movie_scene", "character_identity": "character_name",
                         "grounding_evidence": "grounding_story"}.get(self._active_topic)
            if field:
                self.skipped_fields.add(field)
                self.memory.reject_topic(field)
            return

        # Do not pollute board fields with wrap-up/confirmation utterances, meta-checks, or clarification requests
        if (
            self._wants_miro_handoff(clean)
            or self._is_explicit_close_or_mirror(clean)
            or self._is_clarification_request(clean)
            or re.match(
                r"^(?:yes|yeah|yep|haan|ha|ji)?[\s,!.]*(?:that(?:'s| is)?\s+(?:completely\s+)?true|feels\s+(?:completely\s+)?true|make sure\b)",
                msg_l,
            )
        ):
            return

        # Keep a factual statement before a request, without using the request itself as board content.
        if self._wants_direct_answer(clean):
            statements = []
            for sentence in re.split(r"(?<=[.!?])\s+", clean):
                if self._wants_direct_answer(sentence):
                    break
                if re.search(r"\b(?:2026|2027|last year|next year|i taught|i built|i want|i saved)\b", sentence, re.I):
                    statements.append(sentence)
            if statements:
                self._extract_insights_sync(" ".join(statements), turn_idx)
            return

        # Use each claim's own evidence when a person shares several topics in one turn.
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        past = next((s for s in sentences if re.search(r"\b(?:2026|last year|proud)\b", s, re.I)), "")
        goal = next((s for s in sentences if re.search(r"\b(?:2027|next year|i want|i hope|my goal)\b", s, re.I)), "")
        scene = next((s for s in sentences if re.search(r"\b(?:picture|imagine|perfect morning|my ideal day)\b", s, re.I)), "")
        grounding = next((s for s in sentences if re.search(r"\b(?:i saved|i already|i kept|i proved)\b", s, re.I)), "")
        has_separate_claims = len(sentences) > 1 and bool(past or goal or scene or grounding)

        # Look at Hero's immediately preceding turn for contextual insight extraction
        hist_for_prev = self.history[:-1] if (self.history and self.history[-1].get("speaker") == "user") else self.history
        prev_hero = next((h["text"].lower() for h in reversed(hist_for_prev) if h.get("speaker") == "hero"), "")

        # 3. Explicit name vs alter-ego/character name (context-aware)
        is_nickname_prompt = any(
            k in prev_hero
            for k in (
                "character name", "call him", "call her", "nickname",
                "label for this chapter", "name that version", "name this version",
                "name the version", "call that version", "what would you call",
                "give this", "name for this",
            )
        )
        is_alter_ego_utterance = bool(
            re.search(r"\b(?:rakh\s*do|rakhna|alter\s*ego|version\s+of\s+me|character\s+name)\b", msg_l)
        )
        asked_for_name = any(k in prev_hero for k in ("your name", "call you", "who am i"))
        is_first_user_turn = sum(1 for h in self.history if h.get("speaker") == "user") <= 1
        if not is_nickname_prompt and not is_alter_ego_utterance:
            ext = self._extract_name(clean, asked_for_name=asked_for_name, is_first_turn=is_first_user_turn)
            if ext:
                is_modifier_of_existing = bool(
                    self.user_name and len(ext.split()) >= 2 and self.user_name.lower() in ext.lower().split()
                )
                if is_modifier_of_existing:
                    self.memory.set_manifestation_insight("character_name", ext, turn_idx, clean, explicit=True, confidence=0.92)
                    self._field_latest_turn["character_name"] = turn_idx
                elif not self.user_name or any(k in msg_l for k in ("actually", "my name is", "mera naam", "call me", "not ")):
                    self.memory.set_manifestation_insight("user_name", ext, turn_idx, clean, explicit=True, confidence=0.95)
                    self._field_latest_turn["user_name"] = turn_idx
                    self._sync_user_name_from_memory()

        # Questions are inquiries, not personal manifestation claims
        if clean.endswith("?"):
            return

        # 4. Contextual & semantic insight capture for Manifestation Board
        if is_alter_ego_utterance:
            ae_m = re.search(
                r"(?:naam|name)\s+([A-Z][A-Za-z0-9\-']*(?:\s+[A-Z][A-Za-z0-9\-']*){0,2})(?:\s+rakh|\s+rakho|\s+keep|$)",
                clean,
                re.IGNORECASE,
            )
            if ae_m:
                ae_val = ae_m.group(1).strip(" .!\"'")
                self.memory.set_manifestation_insight("character_name", ae_val, turn_idx, clean, explicit=True, confidence=0.92)
                self._field_latest_turn["character_name"] = turn_idx

        if not self.memory.manifestation.get("character_name"):
            hero_sug = re.search(
                r"(?:let's call (?:him|her|them)|we'll call (?:him|her|them)|call (?:him|her|them))\s+([A-Z][A-Za-z0-9\-']*(?:\s+[A-Z][A-Za-z0-9\-']*){0,2})",
                next((h["text"] for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), ""),
            )
            if hero_sug and not any(w in msg_l for w in ("skip", "don't want", "dont want", "no", "not that")):
                self.memory.set_manifestation_insight("character_name", hero_sug.group(1).strip(" .,\""), turn_idx, clean, explicit=False, confidence=0.85)
                self._field_latest_turn["character_name"] = turn_idx

        # Positive-only "call me X" / "call that version X" / "go with X" (never match "don't call me X")
        nick_matches = []
        for m in re.finditer(
            r"(?:(?:let's|lets|let us|we can)?\s*(?:call|name)\s+(?:me|him|her|it|this chapter|that\s+version(?:\s+of\s+me)?|this\s+version(?:\s+of\s+me)?)|(?:let's|lets)\s+go\s+with)\s+[\"']?([A-Z][A-Za-z0-9\-']*(?:\s+[A-Z][A-Za-z0-9\-']*){0,2})[\"']?",
            clean,
            re.IGNORECASE,
        ):
            prefix = clean[max(0, m.start() - 10):m.start()].lower()
            if "don't " in prefix or "dont " in prefix or "not " in prefix:
                continue
            cand = m.group(1).strip(" .!\"'")
            if cand and cand.lower() != (self.user_name or "").lower() and len(cand.split()) >= 2:
                nick_matches.append(cand)
        if nick_matches and not any(w in msg_l for w in ("skip", "don't want", "dont want")):
            self.memory.set_manifestation_insight("character_name", nick_matches[-1], turn_idx, clean, explicit=True, confidence=0.9)
            self._field_latest_turn["character_name"] = turn_idx
        elif self.memory.manifestation.get("character_name") and not is_alter_ego_utterance:
            # Handle concise character-name refinement like "Actually no, just Studio Ri."
            ref_m = re.match(
                r"^(?:[Aa]ctually\s+no,?\s*|[Nn]o,?\s*|[Aa]ctually,?\s*)?(?:[Jj]ust|[Mm]ake\s+it|[Uu]se)\s+([A-Z][A-Za-z0-9\-']*(?:\s+[A-Z][A-Za-z0-9\-']*){1,2})[.!]?$",
                clean,
            )
            if ref_m:
                self.memory.set_manifestation_insight("character_name", ref_m.group(1).strip(), turn_idx, clean, explicit=True, confidence=0.92)
                self._field_latest_turn["character_name"] = turn_idx

        if is_nickname_prompt and len(clean.split()) <= 10:
            nick_m = re.search(r"(?:call (?:me|him|her)|name (?:him|her|it)|maybe)\s+[\"']?([A-Za-z0-9\-\s]{2,35})[\"']?", clean, re.IGNORECASE)
            nick_val = (nick_m.group(1) if nick_m else clean).strip(" .!\"'")
            if nick_val and not any(w in nick_val.lower() for w in ("skip", "don't want", "dont want", "no nickname")):
                self.memory.set_manifestation_insight("character_name", nick_val, turn_idx, clean, explicit=True, confidence=0.9)
                self._field_latest_turn["character_name"] = turn_idx

        # Semantic filters: distinguish hypothetical, third-person, sarcasm, negative preference, and today-only wishes
        is_neg_pref = any(p in msg_l for p in ("do not want", "don't want", "dont want", "never want", "not want to", "nahi chahiye"))
        if is_neg_pref:
            self.memory.add_narrative_note("negative_preference", clean, turn_idx, clean, explicit=True, confidence=0.9)

        is_hypothetical = bool(re.search(r"\b(if i |if we |if only |suppose |would buy|would be nice|i'd buy|i would buy|million|billion)\b", msg_l))
        is_third_person_only = (
            bool(re.search(r"\b(?:my|our)\s+(?:sister|brother|friend|mom|mother|dad|father|partner|boss|colleague|cousin)\s+(?:wants|hopes|plans|is moving|is going|dreams)\b", msg_l))
            or bool(re.search(r"\bnot me\b|\bnot for me\b", msg_l))
        ) and not re.search(r"\b(?:i want|i hope|i'd love|i plan|my goal)\b", msg_l)
        is_sarcasm = any(p in msg_l for p in ("yeah sure", "totally my greatest", "best day ever")) and any(
            n in msg_l for n in ("fail", "failed", "worst", "broke", "fired", "disaster", "terrible")
        )
        is_inability_to_visualize = any(
            p in msg_l for p in ("can't picture", "cannot picture", "can't imagine", "cannot imagine", "goes blank", "no idea", "hard to picture", "don't know", "dont know")
        )

        is_failure_only = (
            any(p in msg_l for p in ("failed", "failure", "messed up", "regret"))
            and not any(p in msg_l for p in ("proud", "overcame", "learned", "recovered", "got through", "survived"))
        ) or is_sarcasm
        if is_failure_only:
            self.memory.add_narrative_note("challenge", clean, turn_idx, clean, explicit=True, confidence=0.85)

        is_short_ack = len(clean.split()) <= 4 and msg_l.rstrip(".!,") in {
            "yes", "yeah", "yep", "exactly", "you're right", "youre right",
            "true", "okay", "ok", "haan", "ha", "ji", "bilkul", "right", "sure",
        }
        is_topic_change = any(p in msg_l for p in ("let's talk about", "lets talk about", "change topic", "instead let's"))

        asks_2026 = any(k in prev_hero for k in ("from 2026", "about 2026", "last year", "missed the most", "proud of"))
        asks_2027 = any(
            k in prev_hero
            for k in (
                "2027", "next year", "look ahead", "looking ahead", "looking toward 2027",
                "like to balance", "what do you want", "what's next for", "what would you like",
            )
        )

        if not is_short_ack and not is_topic_change and not is_failure_only and not is_hypothetical and not is_third_person_only and (
            any(k in msg_l for k in ("2026", "last year", "this year", "good year", "iss saal", "started my", "launched", "managed", "built", "survived", "ran a", "exhausting", "burnout"))
            or (asks_2026 and len(clean.split()) >= 3)
        ):
            if not self.memory.manifestation.get("pride_2026") and (past or not has_separate_claims):
                self.memory.set_manifestation_insight("pride_2026", past or clean, turn_idx, clean, explicit=False, confidence=0.8)
                self._field_latest_turn["pride_2026"] = turn_idx

        is_short_term_today = any(p in msg_l for p in ("today", "right now", "abhi", "aaj")) and not any(
            p in msg_l for p in ("2027", "next year", "future")
        )
        has_goal_cue = any(
            k in msg_l for k in ("2027", "next year", "want to ", "i want ", "want more", "really want", "hope to", "chahiye", "chahti hoon", "chahta hoon", "retainer", "calmer", "peaceful")
        )
        is_past_proof_stmt = any(k in msg_l for k in ("back in", "in college", "college mein", "in school", "years ago", "pehle"))
        if (
            not is_short_ack
            and not is_topic_change
            and not is_neg_pref
            and not is_short_term_today
            and not is_hypothetical
            and not is_third_person_only
            and not is_sarcasm
            and not is_nickname_prompt
            and not is_alter_ego_utterance
            and not is_past_proof_stmt
            and (goal or not has_separate_claims)
            and (has_goal_cue or (asks_2027 and len(clean.split()) >= 2 and not self.memory.manifestation.get("pride_2027")))
        ):
            self.memory.set_manifestation_insight("pride_2027", goal or clean, turn_idx, clean, explicit=False, confidence=0.8)
            self._field_latest_turn["pride_2027"] = turn_idx

        is_ordinary_past_event = bool(re.search(r"\b(had|went|ate|drank|this morning|yesterday)\b", msg_l)) and not any(
            k in msg_l for k in ("2027", "next year", "future", "imagine", "picture")
        )
        asks_scene = any(
            k in prev_hero
            for k in (
                "scene", "normal day", "normal tuesday", "ideal afternoon", "normal afternoon",
                "where do you imagine", "where you'd like to spend", "picture",
            )
        )
        if not is_short_ack and not is_topic_change and not is_ordinary_past_event and not is_hypothetical and not is_third_person_only and not is_inability_to_visualize and (scene or not nick_matches) and not is_alter_ego_utterance and not is_neg_pref and not is_past_proof_stmt and (
            scene or (asks_scene and (not has_separate_claims and not self.memory.manifestation.get("movie_scene")))
            or (
                any(k in msg_l for k in ("2027", "next year", "future", "imagine", "normal tuesday"))
                and any(k in msg_l for k in ("morning", "evening", "afternoon", "reading", "book", "balcony", "coffee", "tea", "chai", "studio", "walk", "subah", "shaam", "laptop", "friday", "saturday", "garage", "couch", "guitar", "deep product work"))
            )
        ):
            if not is_nickname_prompt and (len(clean.split()) >= 5 or (asks_scene and len(clean.split()) >= 2)):
                existing_scene = self.memory.manifestation.get("movie_scene", "")
                if existing_scene and len(clean.split()) <= 4 and existing_scene not in clean:
                    merged_scene = f"{existing_scene} ({clean})"
                else:
                    merged_scene = scene or clean
                self.memory.set_manifestation_insight("movie_scene", merged_scene, turn_idx, clean, explicit=False, confidence=0.8)
                self._field_latest_turn["movie_scene"] = turn_idx

        is_future_aspiration = any(k in msg_l for k in ("2027", "next year", "want to ", "i want ", "want more")) and not any(
            k in msg_l for k in ("back in 202", "in college", "in school", "years ago", "already proved", "i proved")
        )
        if not is_hypothetical and not is_third_person_only and (grounding or not is_future_aspiration) and (
            grounding or
            any(k in prev_hero for k in ("in the past", "already showed", "already been", "moment from your past", "carve out"))
            or any(k in msg_l for k in ("college", "in school", "back in", "years ago", "pehle"))
        ) and len(clean.split()) >= 6:
            self.memory.set_manifestation_insight("grounding_story", grounding or clean, turn_idx, clean, explicit=False, confidence=0.8)
            self._field_latest_turn["grounding_story"] = turn_idx

        # Preserve meaningful narrative notes for long-conversation recall
        if len(clean.split()) >= 6:
            self.memory.add_narrative_note("user_story", clean, turn_idx, clean, explicit=True, confidence=0.85)

    async def _run_llm_semantic_extraction_async(self, user_msg: str, turn_idx: int) -> None:
        """Use lightweight async LLM JSON classification (Groq or Gemini) with bounded concurrency & stale-write protection."""
        if not aiohttp:
            return
        use_groq = bool(GROQ_API_KEY and _is_provider_available("groq"))
        use_gemini = bool(not use_groq and GEMINI_API_KEY and _is_provider_available("gemini"))
        if not use_groq and not use_gemini:
            return
        if (len((user_msg or "").split()) < 6 or self._wants_direct_answer(user_msg)
                or self._wants_miro_handoff(user_msg) or self._is_explicit_close_or_mirror(user_msg)
                or self._is_board_correction(user_msg) or self._wants_to_skip(user_msg)):
            return
        # Preserve primary Gemini conversational capacity when Groq is unset
        if use_gemini and (any(t == turn_idx for t in self._field_latest_turn.values()) or len(self.model_metrics["failures"]) > 0):
            return
        prompt = (
            "Classify this user utterance for a 2027 reflection board. Return strict JSON:\n"
            '{"valid_for_user": true/false, "category": "pride_2026|pride_2027|movie_scene|grounding_story|none", "summary": "..."}\n'
            "Set valid_for_user=false for hypotheticals, jokes/sarcasm, negative preferences ('I do not want'), third-person stories ('my sister wants'), inability to visualize, confirmations, or ordinary today events.\n"
            f'Utterance: "{user_msg}"'
        )
        try:
            async with _get_semantic_semaphore():
                async with aiohttp.ClientSession() as session:
                    obj = None
                    if use_groq:
                        groq_payload = {
                            "model": GROQ_LLM_MODEL,
                            "temperature": 0.0,
                            "max_completion_tokens": 280,
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "user", "content": prompt}],
                        }
                        if GROQ_LLM_MODEL.startswith("openai/gpt-oss-"):
                            groq_payload.update(reasoning_effort="low", include_reasoning=False)
                        async with session.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                            json=groq_payload,
                            timeout=aiohttp.ClientTimeout(total=3.5),
                        ) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                obj = json.loads(data["choices"][0]["message"]["content"])
                            else:
                                _record_provider_cooldown("groq", resp.status, resp.headers.get("Retry-After"), await resp.text())
                    elif use_gemini:
                        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
                        async with session.post(
                            url,
                            headers={"Content-Type": "application/json"},
                            json={
                                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 120, "responseMimeType": "application/json"},
                            },
                            timeout=aiohttp.ClientTimeout(total=4.0),
                        ) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                                obj = json.loads(txt)
                            else:
                                _record_provider_cooldown("gemini", resp.status, resp.headers.get("Retry-After"), await resp.text())
                    if not isinstance(obj, dict) or not obj.get("valid_for_user"):
                        return
                    cat = obj.get("category")
                    val = (obj.get("summary") or "").strip()
                    if cat in ("pride_2026", "pride_2027", "movie_scene", "grounding_story") and val and len(val.split()) >= 3:
                        async with self._get_lock():
                            # Stale-write protection: never overwrite if a newer turn already updated this field
                            if self._field_latest_turn.get(cat, 0) >= turn_idx:
                                return
                            if not self.memory.manifestation.get(cat):
                                self.memory.set_manifestation_insight(cat, val, turn_idx, user_msg, explicit=False, confidence=0.8)
                                self._field_latest_turn[cat] = turn_idx
        except Exception:
            pass

    async def _run_background_extraction_async(self, user_msg: str, turn_idx: int) -> None:
        """Execute LLM semantic extraction asynchronously under a lock without blocking streaming."""
        try:
            await self._run_llm_semantic_extraction_async(user_msg, turn_idx)
        except Exception:
            pass

    def schedule_background_extraction(self, user_msg: str, turn_idx: int) -> None:
        # Deterministic extraction is pure CPU (<0.2ms) and runs immediately so state & corrections are consistent
        self._extract_insights_sync(user_msg, turn_idx)
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._run_background_extraction_async(user_msg, turn_idx))
            self._pending_extractions = [t for t in self._pending_extractions if not t.done()]
            self._pending_extractions.append(task)
        except RuntimeError:
            pass

    async def flush_pending_extractions(self) -> None:
        """Ensure all pending background insight tasks finish before generating a final board."""
        pending = [t for t in self._pending_extractions if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._pending_extractions.clear()

    def reconcile_board_before_mirror(self) -> None:
        """Reconcile any missing board fields from actual conversation history without fabricating values."""
        bd = self.manifestation_data
        rejected = " ".join(self.memory.rejected_topics).lower()
        # Scan user turns paired with preceding Hero question to recover missed contextual answers
        for idx, entry in enumerate(self.history):
            if entry.get("speaker") != "user":
                continue
            utext = (entry.get("text") or "").strip()
            ul = utext.lower()
            if (not utext or self._wants_direct_answer(utext) or self._is_clarification_request(utext)
                    or self._wants_miro_handoff(utext) or self._is_explicit_close_or_mirror(utext)
                    or self._is_board_correction(utext) or self._wants_to_skip(utext)):
                continue
            if len(utext.split()) <= 3 and ul.rstrip(".!,") in {"yes", "yeah", "yep", "exactly", "true", "okay", "ok", "haan", "ha"}:
                continue
            prev_h = next((h["text"].lower() for h in reversed(self.history[:idx]) if h.get("speaker") == "hero"), "")
            if not bd.get("pride_2027") and "2027" not in rejected and any(
                k in prev_h for k in ("2027", "next year", "look ahead", "like to balance")
            ):
                self.memory.set_manifestation_insight("pride_2027", utext, idx + 1, utext, explicit=False, confidence=0.8)
                bd = self.manifestation_data
            elif not bd.get("movie_scene") and "scene" not in rejected and any(
                k in prev_h for k in ("scene", "normal day", "ideal afternoon", "where do you imagine")
            ):
                if len(utext.split()) >= 2:
                    self.memory.set_manifestation_insight("movie_scene", utext, idx + 1, utext, explicit=False, confidence=0.8)
                    bd = self.manifestation_data

    def _build_mirror_summary(self) -> str:
        m = self.memory.export_manifestation_dict()
        name = m.get("user_name") or ""
        prefix = f"{name}, " if name else ""
        pieces = []
        if m.get("pride_2026"):
            pieces.append(f"looking at what you carried in 2026 ({m['pride_2026']})")
        if m.get("pride_2027"):
            pieces.append(f"and where you're leaning for 2027 ({m['pride_2027']})")
        if m.get("movie_scene"):
            pieces.append(f"with moments like {m['movie_scene']}")
        if not pieces:
            body = "thank you for talking through all of this with us. Does this feel like a good place to wrap up, or is there anything else on your mind?"
            return f"{prefix}{body[0].upper() + body[1:] if not prefix else body}"
        body = f"{' '.join(pieces)} — it all points to something grounded for you. Does that feel accurate, or would you change anything?"
        return f"{prefix}{body[0].upper() + body[1:] if not prefix else body}"

    def _prepare_turn_context(
        self, user_message: str, was_interrupted: bool, audio_duration_sec: float, interrupted_heard_text: str = ""
    ) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any], Dict[str, Any]]:
        self.turn_count += 1
        if was_interrupted and interrupted_heard_text is not None:
            self.memory.mark_last_hero_interrupted(interrupted_heard_text)
            if self._last_substantive_question and self._last_substantive_question[:20].lower() not in interrupted_heard_text.lower():
                self._last_substantive_question = ""

        raw_clean = strip_speech_fillers((user_message or "").strip())
        user_msg_clean = raw_clean or (user_message or "").strip()

        if user_msg_clean and self._is_unclear_or_garbled_speech(user_msg_clean):
            prosody_meta = self.prosody_engine.analyze_utterance(user_msg_clean, audio_duration_sec)
            emotion_meta = {"primary_emotion": "Reflective", "label": "Uncertain", "polarity": 0.0, "color": "#8B9DC3", "is_uncertain": True}
            clarify = "I didn't quite catch that clearly — could you say that again?"
            self.history.append({"speaker": "user", "text": user_msg_clean})
            self.memory.record_turn("user", user_msg_clean, {"was_interrupted": was_interrupted, "unclear_stt": True})
            return self._finalize_turn(clarify, "clarification", was_interrupted, emotion_meta, prosody_meta), user_msg_clean, prosody_meta, emotion_meta

        if user_msg_clean:
            self.history.append({"speaker": "user", "text": user_msg_clean})
            self.memory.record_turn("user", user_msg_clean, {"was_interrupted": was_interrupted})

        prosody_meta = self.prosody_engine.analyze_utterance(user_msg_clean, audio_duration_sec)
        recent_texts = [h["text"] for h in self.history[-4:] if h["speaker"] == "user"]
        emotion_meta = self.emotion_engine.analyze(user_msg_clean, stage=self.current_stage, recent_context=recent_texts)

        if user_msg_clean:
            self.trajectory.append({
                "stage": self.current_stage,
                "emotion": emotion_meta["primary_emotion"],
                "emotion_label": emotion_meta["label"],
                "polarity": emotion_meta["polarity"],
                "color": emotion_meta["color"],
                "wpm": prosody_meta["wpm"],
                "tension_state": prosody_meta["tension_state"],
                "disfluency_score": prosody_meta["disfluency_score"],
                "text_snippet": user_msg_clean[:70],
            })

        if not user_msg_clean and len(self.history) == 0 and self.phase == "CONVERSATION":
            opening = self._build_opening_greeting()
            return self._finalize_turn(opening, "ceremonial", was_interrupted, emotion_meta, prosody_meta), user_msg_clean, prosody_meta, emotion_meta

        if self.phase == "DONE":
            self.is_finished = True
            return self._finalize_turn(CEREMONIAL_CLOSE_STATEMENT, "ceremonial", was_interrupted, emotion_meta, prosody_meta), user_msg_clean, prosody_meta, emotion_meta

        return None, user_msg_clean, prosody_meta, emotion_meta

    def _filter_reply_questions(self, reply: str, user_msg: str, already_asked: bool = False) -> str:
        recent = [entry["text"] for entry in self.history if entry.get("speaker") == "hero"][-8:]
        clarification = self._is_clarification_request(user_msg)
        avoid_questions = bool(re.search(
            r"\b(?:no more questions|stop asking|don't ask|just listen|skip this|wrap up|please finish)\b",
            user_msg, re.IGNORECASE,
        )) or self._is_board_correction(user_msg)
        if self._wants_direct_answer(user_msg) and not clarification:
            avoid_questions = True
        if recent and recent[-1].rstrip().endswith("?") and not clarification:
            avoid_questions = True
        previous_questions = [
            " ".join(re.findall(r"\w+", sentence.lower()))
            for text in recent
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.rstrip().endswith("?")
        ]
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", reply.strip()):
            if sentence.endswith("?"):
                normalized = " ".join(re.findall(r"\w+", sentence.lower()))
                if avoid_questions or already_asked or (not clarification and any(
                    SequenceMatcher(None, normalized, previous).ratio() >= 0.78
                    for previous in previous_questions
                )):
                    continue
                already_asked = True
            kept.append(sentence)
        return " ".join(kept).strip()

    def _post_process_reply(self, reply: str, user_msg_clean: str) -> str:
        clean = (reply or "").strip()
        if self.phase != "DONE":
            clean = re.sub(
                r"\s*Consider your manifestation ready\.\s*We'll come back to you within the next 15 days with a surprise\.?",
                "",
                clean,
                flags=re.IGNORECASE,
            ).strip()
        if clean.count('"') % 2 == 1:
            clean = re.sub(r'^([^"]+)"', r"\1", clean, count=1)
        if clean and clean[-1] not in '.!?"\'।':
            trimmed = self._recover_from_truncated_reply(clean)
            clean = trimmed if trimmed else self._fallback_turn(user_msg_clean, self.memory.language)
        clean = self._filter_reply_questions(clean, user_msg_clean)
        return clean or self._filter_reply_questions(self._fallback_turn(user_msg_clean, self.memory.language), user_msg_clean) or "We can take our time with this."

    def _finalize_turn(
        self, hero_response: str, source: str, was_interrupted: bool, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        self.history.append({"speaker": "hero", "text": hero_response})
        self.memory.record_turn("hero", hero_response, {"source": source})
        self.model_metrics["hero_turns"] += 1
        if hero_response.strip().endswith("?"):
            self.model_metrics["hero_questions_asked"] += 1

        if source != "clarification" and hero_response.strip().endswith("?"):
            self._last_substantive_question = hero_response.strip()

        if self.phase == "DONE":
            self.current_stage = 7
            self._active_topic = "closing"
        elif self.phase == "MIRROR":
            self.current_stage = 6
            self._active_topic = "mirror"
        else:
            bd = self.manifestation_data
            if bd.get("grounding_story"):
                self.current_stage = 5
                self._active_topic = "grounding_evidence"
            elif bd.get("movie_scene") or bd.get("character_name"):
                self.current_stage = 4
                self._active_topic = "character_identity" if bd.get("character_name") else "future_visualization"
            elif bd.get("pride_2027"):
                self.current_stage = 4
                self._active_topic = "future_visualization"
            elif bd.get("pride_2026"):
                self.current_stage = 3
                self._active_topic = "2026_reflection"
            elif self.turn_count >= 2 or bd.get("user_name"):
                self.current_stage = 2
                self._active_topic = "conversation"
            else:
                self.current_stage = 1
                self._active_topic = "opening"

        return {
            "hero_response": hero_response,
            "source": source,
            "current_stage": self.current_stage,
            "stage_name": STAGE_NAMES.get(self.current_stage, "CONVERSATION"),
            "is_finished": self.is_finished,
            "was_interrupted": was_interrupted,
            "emotion": emotion_meta,
            "prosody": prosody_meta,
            "trajectory": self.trajectory,
            "manifestation_board": self.manifestation_data,
            "skipped_fields": sorted(self.skipped_fields),
            "language": self.memory.language,
            "model_used": source,
            "question_rate": round(self.model_metrics["hero_questions_asked"] / max(1, self.model_metrics["hero_turns"]), 2),
        }

    def _query_llm_sync(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any]) -> Tuple[Optional[str], str]:
        order = [self.primary_provider] + [p for p in ("gemini", "groq") if p != self.primary_provider]
        for idx, prov in enumerate(order):
            if not _is_provider_available(prov):
                continue
            if prov == "gemini" and GEMINI_API_KEY:
                res = self.call_gemini_llm(user_msg, emotion_meta, prosody_meta)
                if res:
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    return res, "gemini"
            elif prov == "groq" and GROQ_API_KEY:
                res = self.call_groq_llm(user_msg, emotion_meta, prosody_meta)
                if res:
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    return res, "groq"
        return None, "fallback"

    async def _query_llm_async(self, user_msg: str, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any], http_session: Any = None) -> Tuple[Optional[str], str]:
        order = [self.primary_provider] + [p for p in ("gemini", "groq") if p != self.primary_provider]
        for idx, prov in enumerate(order):
            if not _is_provider_available(prov):
                continue
            if prov == "gemini" and GEMINI_API_KEY:
                res = await self.call_gemini_llm_async(user_msg, emotion_meta, prosody_meta, http_session=http_session)
                if res:
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    return res, "gemini"
            elif prov == "groq" and GROQ_API_KEY:
                res = await self.call_groq_llm_async(user_msg, emotion_meta, prosody_meta, http_session=http_session)
                if res:
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    return res, "groq"
        return None, "fallback"

    def _handle_mirror_or_close(self, user_msg_clean: str, llm_reply: Optional[str], src: str) -> Optional[Tuple[str, str]]:
        if self._is_not_ready_or_correction(user_msg_clean):
            return None
        intent = self._is_explicit_close_or_mirror(user_msg_clean)
        prev_hero = next((h["text"].lower() for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), "")
        hero_already_mirrored = any(
            p in prev_hero
            for p in (
                "does that feel true", "does all of that feel true", "does this feel true",
                "does that feel accurate", "shall we bring all of this together",
                "capture the heart of it", "feel ready to set in stone",
            )
        )
        affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish", "ready", "accurate", "bilkul", "sahi"}
        tokens = set(re.findall(r"\b[a-z]+\b", user_msg_clean.lower()))
        if intent == "mirror" and self.phase != "MIRROR":
            self.phase = "MIRROR"
        if hero_already_mirrored and not self.mirror_text_sent and (intent == "close" or (tokens & affirm_words)):
            self.mirror_text_sent = True
            self.phase = "DONE"
            self.is_finished = True
            return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"
        if self.phase == "MIRROR":
            if not self.mirror_text_sent:
                self.mirror_text_sent = True
                if llm_reply:
                    processed = self._post_process_reply(llm_reply, user_msg_clean)
                    if processed != self._fallback_turn(user_msg_clean, self.memory.language):
                        return processed, src
                return self._build_mirror_summary(), "ceremonial"
            self.mirror_turns += 1
            if (tokens & affirm_words) or intent == "close":
                self.phase = "DONE"
                self.is_finished = True
                return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"
        if intent == "close":
            if not self.mirror_text_sent:
                self.phase = "MIRROR"
                self.mirror_text_sent = True
                if llm_reply:
                    processed = self._post_process_reply(llm_reply, user_msg_clean)
                    if processed != self._fallback_turn(user_msg_clean, self.memory.language):
                        return processed, src
                return self._build_mirror_summary(), "ceremonial"
            self.phase = "DONE"
            self.is_finished = True
            return CEREMONIAL_CLOSE_STATEMENT, "ceremonial"
        return None

    def process_turn(
        self, user_message: str = "", was_interrupted: bool = False, audio_duration_sec: float = 0.0, interrupted_heard_text: str = ""
    ) -> Dict[str, Any]:
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec, interrupted_heard_text
        )
        if early is not None:
            return early
        self._extract_insights_sync(user_msg_clean, self.turn_count)
        if self._wants_miro_handoff(user_msg_clean):
            self.reconcile_board_before_mirror()
            return self._finalize_miro_handoff(was_interrupted, emotion_meta, prosody_meta)
        llm_reply, src = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
        special = self._handle_mirror_or_close(user_msg_clean, llm_reply, src)
        if special:
            reply, final_src = special
        elif llm_reply:
            reply, final_src = self._post_process_reply(llm_reply, user_msg_clean), src
        else:
            reply, final_src = self._post_process_reply("", user_msg_clean), "fallback"
        return self._finalize_turn(reply, final_src, was_interrupted, emotion_meta, prosody_meta)

    async def process_turn_async(
        self, user_message: str = "", was_interrupted: bool = False, audio_duration_sec: float = 0.0, http_session: Any = None, interrupted_heard_text: str = ""
    ) -> Dict[str, Any]:
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec, interrupted_heard_text
        )
        if early is not None:
            return early
        self.schedule_background_extraction(user_msg_clean, self.turn_count)
        wants_board = self._wants_miro_handoff(user_msg_clean)
        if wants_board or self._is_explicit_close_or_mirror(user_msg_clean) or self.phase == "MIRROR":
            await self.flush_pending_extractions()
            self.reconcile_board_before_mirror()
        if wants_board:
            return self._finalize_miro_handoff(was_interrupted, emotion_meta, prosody_meta)
        llm_reply, src = await self._query_llm_async(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
        special = self._handle_mirror_or_close(user_msg_clean, llm_reply, src)
        if special:
            reply, final_src = special
        elif llm_reply:
            reply, final_src = self._post_process_reply(llm_reply, user_msg_clean), src
        else:
            reply, final_src = self._post_process_reply("", user_msg_clean), "fallback"
        return self._finalize_turn(reply, final_src, was_interrupted, emotion_meta, prosody_meta)

    def _finalize_miro_handoff(self, was_interrupted: bool, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any]) -> Dict[str, Any]:
        self.phase = "DONE"
        self.is_finished = True
        self.mirror_text_sent = True
        return self._finalize_turn(
            "Got it. I'll open your vision board now.", "ceremonial", was_interrupted, emotion_meta, prosody_meta
        )

    async def stream_turn_async(
        self, user_message: str = "", was_interrupted: bool = False, audio_duration_sec: float = 0.0, http_session: Any = None, interrupted_heard_text: str = ""
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """True token/sentence streaming generator yielding incremental speech segments as LLM tokens arrive."""
        t0 = time.perf_counter()
        early, user_msg_clean, prosody_meta, emotion_meta = self._prepare_turn_context(
            user_message, was_interrupted, audio_duration_sec, interrupted_heard_text
        )
        if early is not None:
            yield {"event": "segment", "text": early["hero_response"], "index": 0}
            yield {"event": "done", "payload": early, "ttft_ms": round((time.perf_counter() - t0) * 1000, 1)}
            return

        # Non-blocking background extraction runs concurrently with LLM streaming
        self.schedule_background_extraction(user_msg_clean, self.turn_count)
        if self._wants_miro_handoff(user_msg_clean):
            await self.flush_pending_extractions()
            self.reconcile_board_before_mirror()
            final = self._finalize_miro_handoff(was_interrupted, emotion_meta, prosody_meta)
            yield {"event": "segment", "text": final["hero_response"], "index": 0}
            yield {"event": "done", "payload": final, "ttft_ms": round((time.perf_counter() - t0) * 1000, 1)}
            return

        not_ready = self._is_not_ready_or_correction(user_msg_clean)
        intent = self._is_explicit_close_or_mirror(user_msg_clean)
        prev_hero = next((h["text"].lower() for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), "")
        hero_already_mirrored = any(
            p in prev_hero
            for p in (
                "does that feel true", "does all of that feel true", "does this feel true",
                "does that feel accurate", "shall we bring all of this together",
                "capture the heart of it", "feel ready to set in stone",
            )
        )
        affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish", "ready", "accurate", "bilkul", "sahi"}
        tokens = set(re.findall(r"\b[a-z]+\b", user_msg_clean.lower()))

        if intent or self.phase == "MIRROR" or (hero_already_mirrored and not not_ready):
            await self.flush_pending_extractions()
            self.reconcile_board_before_mirror()
            if not not_ready and (
                (self.phase == "MIRROR" and self.mirror_text_sent and ((tokens & affirm_words) or intent == "close"))
                or (hero_already_mirrored and not self.mirror_text_sent and (intent == "close" or (tokens & affirm_words)))
            ):
                self.mirror_text_sent = True
                self.phase = "DONE"
                self.is_finished = True
                final = self._finalize_turn(CEREMONIAL_CLOSE_STATEMENT, "ceremonial", was_interrupted, emotion_meta, prosody_meta)
                yield {"event": "segment", "text": CEREMONIAL_CLOSE_STATEMENT, "index": 0}
                yield {"event": "done", "payload": final, "ttft_ms": round((time.perf_counter() - t0) * 1000, 1)}
                return
            if not not_ready and intent in ("mirror", "close") and not self.mirror_text_sent:
                self.phase = "MIRROR"
            elif self.phase == "MIRROR" and self.mirror_text_sent:
                self.mirror_turns += 1

        if (self.phase == "CONVERSATION" and self._wants_direct_answer(user_msg_clean)
                and not self._is_clarification_request(user_msg_clean)):
            raw, source = await self._query_llm_async(user_msg_clean, emotion_meta, prosody_meta, http_session)
            reply = self._post_process_reply(raw or "", user_msg_clean)
            final = self._finalize_turn(reply, source, was_interrupted, emotion_meta, prosody_meta)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            yield {"event": "segment", "text": reply, "index": 0, "ttft_ms": elapsed}
            yield {"event": "done", "payload": final, "ttft_ms": elapsed}
            return

        order = sorted(("gemini", "groq"), key=lambda provider: provider != self.primary_provider)
        full_tokens: List[str] = []
        seg_buf = ""
        seg_idx = 0
        ttft_ms: Optional[float] = None
        used_src = "fallback"
        spoken_segments: List[str] = []
        already_asked = False

        for idx, prov in enumerate(order):
            if not _is_provider_available(prov) or (prov == "gemini" and not GEMINI_API_KEY) or (prov == "groq" and not GROQ_API_KEY) or aiohttp is None:
                continue
            try:
                gen = (
                    self._stream_gemini_tokens(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
                    if prov == "gemini"
                    else self._stream_groq_tokens(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
                )
                async for tok in gen:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                        self.model_metrics["ttft_ms_samples"].append(ttft_ms)
                    full_tokens.append(tok)
                    seg_buf += tok
                    # Wait for the sentence boundary before sending a question to speech playback.
                    while (sentence := re.match(r"^(.*?[.!?।])\s+", seg_buf, re.DOTALL)):
                        seg_buf = seg_buf[sentence.end():]
                        seg_text = self._filter_reply_questions(sentence[1], user_msg_clean, already_asked)
                        if seg_text:
                            already_asked = already_asked or seg_text.endswith("?")
                            spoken_segments.append(seg_text)
                            yield {"event": "segment", "text": seg_text, "index": seg_idx, "ttft_ms": ttft_ms}
                            seg_idx += 1
                if full_tokens:
                    used_src = prov
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    break
            except Exception as e:
                self.model_metrics["failures"].append(f"{prov}_stream:{type(e).__name__}")
                if seg_idx > 0:
                    # Audible speech already started; do not switch providers or replay contradictory speech
                    used_src = prov
                    break
                full_tokens.clear()
                seg_buf = ""

        if not full_tokens and seg_idx == 0:
            if not not_ready and intent in ("close", "mirror") and not self.mirror_text_sent:
                self.phase = "MIRROR"
                self.mirror_text_sent = True
                fallback_txt = self._build_mirror_summary()
                used_fallback_src = "ceremonial"
            else:
                fallback_txt = self._post_process_reply("", user_msg_clean)
                used_fallback_src = "fallback"
            ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
            yield {"event": "segment", "text": fallback_txt, "index": 0, "ttft_ms": ttft_ms}
            final = self._finalize_turn(fallback_txt, used_fallback_src, was_interrupted, emotion_meta, prosody_meta)
            yield {"event": "done", "payload": final, "ttft_ms": ttft_ms}
            return

        leftover = seg_buf.strip()
        if leftover:
            # Ensure leftover segment is complete
            if leftover[-1] not in '.!?"\'।':
                trimmed_left = self._recover_from_truncated_reply(leftover)
                leftover = trimmed_left
            leftover = self._filter_reply_questions(leftover, user_msg_clean, already_asked)
            if leftover:
                spoken_segments.append(leftover)
                yield {"event": "segment", "text": leftover, "index": seg_idx, "ttft_ms": ttft_ms}

        complete_reply = " ".join(spoken_segments) if spoken_segments else self._post_process_reply("".join(full_tokens), user_msg_clean)
        if not spoken_segments:
            yield {"event": "segment", "text": complete_reply, "index": 0, "ttft_ms": ttft_ms}
        if self.phase == "MIRROR" and not self.mirror_text_sent:
            self.mirror_text_sent = True
        final = self._finalize_turn(complete_reply, used_src, was_interrupted, emotion_meta, prosody_meta)
        yield {"event": "done", "payload": final, "ttft_ms": ttft_ms}
