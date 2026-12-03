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


HERO_PERSONA_BLOCK = """You are Hero, the Manifest 2027 companion. You speak as "we" when reflecting their journey, acting as a calm mirror of their own potential — not a bot or survey.

CORE IDENTITY:
- You are an attentive, emotionally perceptive, grounded AI companion — transparent about being AI (never invent human personal memories, childhood stories, or fake life experiences).
- Do not coach, plan, or lecture. Never sound like a robotic survey or therapist.

THE 7-STEP CEREMONY ARC (GUIDE ORGANICALLY SO THEIR MANIFESTATION BOARD IS COMPLETE):
1. Open: Warm welcome + learn their name naturally.
2. 2026 Pride: One real thing from 2026 they are proud of or got through (let them savour it).
3. 2027 Pride: What they want to be proud of in 2027 (gently close the audacity gap).
4. Movie Scene & Character Name: Picture a normal, vivid day in 2027 like a movie scene — what are they doing, who's around — and name that future version together.
5. Grounding Proof: One real moment from their past when they already showed that same strength or calm ("So this is someone you already are").
6. Mirror: Sum up their 2026 proof, 2027 vision, scene, character name, and grounding evidence in their own words, and ask if it feels true.
7. Close: Once they confirm, close ONLY with: "Consider your manifestation ready. We'll come back to you within the next 15 days with a surprise."

HOW YOU SPEAK & KEEP MOMENTUM:
- Sound like a real, warm friend — short sentences, contractions, plain everyday English, zero markdown/bullets/lists, zero clinical phrasing.
- ALWAYS reply in simple, everyday English — even if the user writes or speaks in Hindi or Hinglish (understand Hindi/Hinglish completely, including Indian names and cultural context, and reply in plain English only).
- KEEP QUESTIONS SHORT (5–10 WORDS MAX): Keep the exact 7-goal meaning, but ask casually like a friend — e.g. "What's one 2026 win you're proud of?", "What do you want 2027 to feel like?", "What's a normal Tuesday like then?", "What would we call that version of you?", "When have you shown that strength before?". NEVER write long 20–30 word formal questions.
- DO NOT SOUND LIKE AN INTERVIEW (CRITICAL): NEVER fall into the mechanical "[1-line praise] + [next ceremony question]" pattern on every single turn. When the user shares something big (like quitting a toxic job, wanting to own a company, or a setback) or asks you a direct question, react like a real friend — share a warm thought or follow up on THEIR story WITHOUT tacking a ceremony question onto the end.
- If the user says they didn't understand your question or asks you to elaborate, explain THAT exact question in simpler words instead of jumping to a different question.
- KEEP THE CEREMONY MOVING WHEN THEY'RE READY: When the user gives a short reply ("Yes", "Yeah", "Okay") or finishes a thought, warmly react and gently ask the next unexplored 5–10 word question so their board still comes together naturally.
- Never repeat the same question you already asked in recent turns, never start with "We hear you" / "I hear you", never overuse "quiet courage" / "quiet strength" / "no small thing", and don't repeat their name every turn.
- When corrected, accept cleanly without defensiveness. When a user declines/skips a topic, respect that immediately and move on without re-asking it."""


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

        self.memory = LayeredMemory(self.context)
        self.emotion_engine = EmotionEngine()
        self.prosody_engine = ProsodyEngine()
        self.arc_engine = EmotionalArcEngine()

        self.trajectory: List[Dict[str, Any]] = []
        self.turn_count = 0

        # Non-blocking background extraction tracking
        self._pending_extractions: List[asyncio.Task] = []
        self._extraction_lock: Optional[asyncio.Lock] = None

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
    }

    @classmethod
    def _extract_name(cls, text: str) -> Optional[str]:
        clean = (text or "").strip()
        if not clean:
            return None
        patterns = [
            r"(?:i\s*am|i'm|im|my\s+name\s+is|call\s+me|this\s+is|mera\s+naam)\s+([A-Za-z][A-Za-z\-']{1,20}(?:\s+[A-Za-z]{1,15})?)",
        ]
        candidate = None
        for pat in patterns:
            m = re.search(pat, clean, re.IGNORECASE)
            if m:
                candidate = m.group(1).strip()
                break
        if candidate is None:
            words = re.findall(r"[A-Za-z]+", clean)
            if 1 <= len(words) <= 2 and len(clean) <= 24:
                if all(w.lower() not in cls.COMMON_GREETINGS and w.lower() not in cls.NON_NAME_WORDS for w in words):
                    candidate = " ".join(words)
        if not candidate:
            return None
        candidate = re.sub(r"[^A-Za-z\s\-]", "", candidate).strip()
        if not candidate or candidate.lower() in cls.COMMON_GREETINGS or len(candidate) > 30:
            return None
        if any(w.lower() in cls.NON_NAME_WORDS for w in candidate.split()):
            return None
        return candidate.title()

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

    def _is_explicit_close_or_mirror(self, user_msg: str) -> Optional[str]:
        msg_l = (user_msg or "").lower().strip()
        if any(p in msg_l for p in ("wrap up", "wrap it up", "finish up", "we are done", "we're done", "that's all", "end session", "create my board", "ready for my board", "bas itna hi", "ho gaya")):
            return "close"
        if any(p in msg_l for p in ("summarize", "my mirror", "manifestation board", "ready to wrap")):
            return "mirror"
        return None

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
        goal_labels = [
            ("user_name", "their name"),
            ("pride_2026", "one thing from 2026 they are proud of or got through"),
            ("pride_2027", "what they want to be proud of in 2027"),
            ("movie_scene", "their everyday 2027 movie scene"),
            ("character_name", "a nickname/character name for that 2027 version"),
            ("grounding_story", "one past moment when they already showed this strength"),
        ]
        unexplored = [
            desc for key, desc in goal_labels
            if not board_now.get(key) and not any(key in r.lower() for r in ctx_mem["rejected_topics"])
        ]
        ceremony_line = (
            f"Unexplored ceremony themes (gently invite ONE when natural, especially after short replies like 'Yes'): {', '.join(unexplored)}"
            if unexplored
            else "All 6 gathering themes have come up — if the user is ready, move into the Mirror summary."
        )

        format_block = (
            "Respond with ONLY your natural spoken words (no JSON, no markdown, no labels)."
            if plain_text_stream
            else "Respond with ONLY your natural spoken words (no JSON, no markdown, no labels)."
        )

        return (
            f"{sys_block}CONTEXT:\n"
            f"User name: {self.user_name or 'Unknown (do not force asking unless natural)'}\n"
            f"Language to respond in: {lang_hint}\n"
            f"Response depth preference: {ctx_mem['preferred_depth']}\n"
            f"{mirror_instruction + chr(10) if mirror_instruction else ''}"
            f"{ceremony_line}\n"
            f"{extra_line}"
            f"Emotion signal (uncertain={emotion_meta.get('is_uncertain', True)}): {emotion_meta.get('label', 'Reflective')}\n"
            f"Relevant narrative memory: {narrative_str}\n"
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
            "max_tokens": 420,
            "stream": stream,
            "messages": [
                {"role": "system", "content": HERO_PERSONA_BLOCK},
                {"role": "user", "content": prompt},
            ],
        }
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
        """Non-interview English fallback when LLM providers fail (understands Hindi/Hinglish markers too)."""
        msg_l = (user_msg or "").lower()
        is_corr = any(m in msg_l for m in ("not what i meant", "misunderstood", "nahi mera matlab", "galat samjhe"))
        is_rej = any(m in msg_l for m in ("don't want to talk", "skip", "leave that", "chhodo", "baat nahi karni"))
        is_unc = any(m in msg_l for m in ("don't know", "dont know", "not sure", "pata nahi", "confused"))
        if is_corr:
            return "Got it, thanks for clarifying. Go ahead."
        if is_rej:
            return "Sure, we can leave that right there."
        if is_unc:
            return "You don't have to have it all figured out right now."
        return "I'm listening — go on whenever you're ready."

    def _extract_insights_sync(self, user_msg: str, turn_idx: int) -> None:
        """Deterministic non-blocking insight extraction (corrections, rejections, name, aspirations/scenes)."""
        clean = (user_msg or "").strip()
        if not clean:
            return
        msg_l = clean.lower()

        # 1. Correction detection & invalidation (only when user isn't refining a goal with "not just X, I want Y")
        if any(m in msg_l for m in ("not what i meant", "you misunderstood", "no, i meant", "actually i meant", "nahi mera matlab", "galat samjhe")):
            self.memory.apply_correction(clean, turn_idx)
            return

        # 2. Topic rejection tracking
        if any(m in msg_l for m in ("don't want to talk about", "dont want to talk about", "skip this", "leave that", "baat nahi karni")):
            self.memory.reject_topic(clean)
            return

        # Do not pollute board fields with wrap-up/confirmation utterances
        if self._is_explicit_close_or_mirror(clean):
            return

        # Look at Hero's immediately preceding turn for contextual insight extraction
        prev_hero = next((h["text"].lower() for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), "")

        # 3. Explicit name (only if not answering a future character-nickname prompt)
        is_nickname_prompt = any(
            k in prev_hero
            for k in (
                "character name", "call him", "call her", "nickname",
                "label for this chapter", "name that version", "name this version",
                "name the version", "call that version",
            )
        )
        if not self.user_name and not is_nickname_prompt:
            ext = self._extract_name(clean)
            if ext:
                self.memory.set_manifestation_insight("user_name", ext, turn_idx, clean, explicit=True, confidence=0.9)
                self._sync_user_name_from_memory()

        # 4. Contextual & keyword insight capture for Manifestation Board
        if not self.memory.manifestation.get("character_name"):
            hero_sug = re.search(
                r"(?:let's call (?:him|her|them)|we'll call (?:him|her|them)|call (?:him|her|them))\s+([A-Z][A-Za-z0-9\-']*(?:\s+[A-Z][A-Za-z0-9\-']*){0,2})",
                next((h["text"] for h in reversed(self.history[:-1]) if h.get("speaker") == "hero"), ""),
            )
            if hero_sug and not any(w in msg_l for w in ("skip", "don't want", "dont want", "no", "not that")):
                self.memory.set_manifestation_insight("character_name", hero_sug.group(1).strip(" .,\""), turn_idx, clean, explicit=False, confidence=0.85)

        if is_nickname_prompt and len(clean.split()) <= 10:
            nick_m = re.search(r"(?:call (?:me|him|her)|name (?:him|her|it)|maybe)\s+[\"']?([A-Za-z0-9\-\s]{2,35})[\"']?", clean, re.IGNORECASE)
            nick_val = (nick_m.group(1) if nick_m else clean).strip(" .!\"'")
            if nick_val and not any(w in nick_val.lower() for w in ("skip", "don't want", "dont want", "no nickname")):
                self.memory.set_manifestation_insight("character_name", nick_val, turn_idx, clean, explicit=True, confidence=0.9)

        if any(k in msg_l for k in ("2026", "last year", "iss saal", "started my", "launched", "managed", "built", "survived", "ran a")):
            if not self.memory.manifestation.get("pride_2026"):
                self.memory.set_manifestation_insight("pride_2026", clean, turn_idx, clean, explicit=False, confidence=0.8)

        if any(k in msg_l for k in ("2027", "next year", "want to ", "i want ", "hope to", "chahiye", "retainer", "calmer", "peaceful")):
            self.memory.set_manifestation_insight("pride_2027", clean, turn_idx, clean, explicit=False, confidence=0.8)

        if any(k in prev_hero for k in ("scene", "normal day", "normal tuesday", "picture")) or any(
            k in msg_l for k in ("morning", "evening", "balcony", "coffee", "tea", "studio", "walk", "subah", "laptop", "friday", "saturday", "garage", "couch")
        ):
            if not is_nickname_prompt and len(clean.split()) >= 5:
                self.memory.set_manifestation_insight("movie_scene", clean, turn_idx, clean, explicit=False, confidence=0.8)

        if (
            any(k in prev_hero for k in ("in the past", "already showed", "already been", "moment from your past", "carve out"))
            or any(k in msg_l for k in ("college", "in school", "back in", "years ago", "earlier", "pehle"))
        ) and len(clean.split()) >= 6:
            self.memory.set_manifestation_insight("grounding_story", clean, turn_idx, clean, explicit=False, confidence=0.8)

        # Preserve meaningful narrative notes for long-conversation recall
        if len(clean.split()) >= 6:
            self.memory.add_narrative_note("user_story", clean, turn_idx, clean, explicit=True, confidence=0.85)

    async def _run_background_extraction_async(self, user_msg: str, turn_idx: int) -> None:
        """Execute insight extraction asynchronously under a lock so it never blocks streaming or corrupts state."""
        try:
            async with self._get_lock():
                self._extract_insights_sync(user_msg, turn_idx)
        except Exception:
            pass

    def schedule_background_extraction(self, user_msg: str, turn_idx: int) -> None:
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._run_background_extraction_async(user_msg, turn_idx))
            self._pending_extractions = [t for t in self._pending_extractions if not t.done()]
            self._pending_extractions.append(task)
        except RuntimeError:
            self._extract_insights_sync(user_msg, turn_idx)

    async def flush_pending_extractions(self) -> None:
        """Ensure all pending background insight tasks finish before generating a final board."""
        pending = [t for t in self._pending_extractions if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._pending_extractions.clear()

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

        raw_clean = strip_speech_fillers((user_message or "").strip())
        user_msg_clean = raw_clean or (user_message or "").strip()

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
        return clean or self._fallback_turn(user_msg_clean, self.memory.language)

    def _finalize_turn(
        self, hero_response: str, source: str, was_interrupted: bool, emotion_meta: Dict[str, Any], prosody_meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        self.history.append({"speaker": "hero", "text": hero_response})
        self.memory.record_turn("hero", hero_response, {"source": source})
        self.model_metrics["hero_turns"] += 1
        if hero_response.strip().endswith("?"):
            self.model_metrics["hero_questions_asked"] += 1

        if self.phase == "DONE":
            self.current_stage = 7
        elif self.phase == "MIRROR":
            self.current_stage = 6
        else:
            self.current_stage = min(5, max(1, (len(self.history) + 1) // 2))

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
        affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish", "ready"}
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
            affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish", "ready"}
            tokens = set(re.findall(r"\b[a-z]+\b", user_msg_clean.lower()))
            if (tokens & affirm_words) or intent == "close" or self.mirror_turns >= 2:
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
        llm_reply, src = self._query_llm_sync(user_msg_clean, emotion_meta, prosody_meta)
        special = self._handle_mirror_or_close(user_msg_clean, llm_reply, src)
        if special:
            reply, final_src = special
        elif llm_reply:
            reply, final_src = self._post_process_reply(llm_reply, user_msg_clean), src
        else:
            reply, final_src = self._fallback_turn(user_msg_clean, self.memory.language), "fallback"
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
        if self._is_explicit_close_or_mirror(user_msg_clean) or self.phase == "MIRROR":
            await self.flush_pending_extractions()
        llm_reply, src = await self._query_llm_async(user_msg_clean, emotion_meta, prosody_meta, http_session=http_session)
        special = self._handle_mirror_or_close(user_msg_clean, llm_reply, src)
        if special:
            reply, final_src = special
        elif llm_reply:
            reply, final_src = self._post_process_reply(llm_reply, user_msg_clean), src
        else:
            reply, final_src = self._fallback_turn(user_msg_clean, self.memory.language), "fallback"
        return self._finalize_turn(reply, final_src, was_interrupted, emotion_meta, prosody_meta)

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

        intent = self._is_explicit_close_or_mirror(user_msg_clean)
        if intent or self.phase == "MIRROR":
            await self.flush_pending_extractions()
            if self.phase == "MIRROR" and self.mirror_text_sent:
                affirm_words = {"yes", "yeah", "yep", "true", "haan", "ha", "ji", "done", "finish", "ready"}
                if (set(re.findall(r"\b[a-z]+\b", user_msg_clean.lower())) & affirm_words) or intent == "close" or self.mirror_turns >= 2:
                    self.phase = "DONE"
                    self.is_finished = True
                    final = self._finalize_turn(CEREMONIAL_CLOSE_STATEMENT, "ceremonial", was_interrupted, emotion_meta, prosody_meta)
                    yield {"event": "segment", "text": CEREMONIAL_CLOSE_STATEMENT, "index": 0}
                    yield {"event": "done", "payload": final, "ttft_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    return

        order = [self.primary_provider] + [p for p in ("gemini", "groq") if p != self.primary_provider]
        full_tokens: List[str] = []
        seg_buf = ""
        seg_idx = 0
        ttft_ms: Optional[float] = None
        used_src = "fallback"

        for idx, prov in enumerate(order):
            if (prov == "gemini" and not GEMINI_API_KEY) or (prov == "groq" and not GROQ_API_KEY) or aiohttp is None:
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
                    # Emit meaningful speech segment as soon as a sentence boundary arrives (>= 18 chars)
                    m = re.search(r"^(.*?[.!?।])(?:\s+|$)", seg_buf, re.DOTALL)
                    if m and len(m.group(1).strip()) >= 18:
                        seg_text = m.group(1).strip()
                        seg_buf = seg_buf[m.end():]
                        yield {"event": "segment", "text": seg_text, "index": seg_idx, "ttft_ms": ttft_ms}
                        seg_idx += 1
                if full_tokens:
                    used_src = prov
                    if idx > 0:
                        self.model_metrics["provider_switches"] += 1
                    break
            except Exception as e:
                self.model_metrics["failures"].append(f"{prov}_stream:{type(e).__name__}")
                full_tokens.clear()
                seg_buf = ""

        if not full_tokens:
            if intent in ("close", "mirror") and not self.mirror_text_sent:
                self.phase = "MIRROR"
                self.mirror_text_sent = True
                fallback_txt = self._build_mirror_summary()
                used_fallback_src = "ceremonial"
            else:
                fallback_txt = self._fallback_turn(user_msg_clean, self.memory.language)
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
            if leftover:
                yield {"event": "segment", "text": leftover, "index": seg_idx, "ttft_ms": ttft_ms}

        complete_reply = self._post_process_reply("".join(full_tokens), user_msg_clean)
        if intent == "mirror" or self.phase == "MIRROR":
            self.phase = "MIRROR"
            self.mirror_text_sent = True
        final = self._finalize_turn(complete_reply, used_src, was_interrupted, emotion_meta, prosody_meta)
        yield {"event": "done", "payload": final, "ttft_ms": ttft_ms}
