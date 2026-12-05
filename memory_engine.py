"""
Layered Conversational & Manifestation Memory Engine (Hero V2)

Layers:
1. Working Memory: Full recent turns + interruption-aware heard-text tracking
2. Rolling Summary: Semantic theme/event summary for older turns (bounded, never mid-word cut)
3. Narrative Memory: Experiences, aspirations, challenges, relationships with provenance & relevance retrieval
4. Open Threads: Unfinished stories or user-raised topics
5. Communication Preferences: Language (en / hi / hinglish), response depth, rejected topics
6. Manifestation Memory: Decoupled board insights with explicit/inferred provenance & confidence
"""
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Set, Tuple


HINGLISH_MARKERS = {
    "yaar", "hai", "hain", "hoon", "hu", "nahi", "nhi", "kya", "kyu", "kyun",
    "kaise", "kaisa", "kaisi", "mein", "me", "aur", "lekin", "par", "toh", "to",
    "bhi", "matlab", "samajh", "pata", "acha", "accha", "theek", "thik", "haan",
    "ha", "bas", "bahut", "bohot", "kaafi", "kuch", "abhi", "phir", "fir",
    "karna", "karun", "karu", "raha", "rahi", "rahe", "hua", "hui", "tha", "thi",
    "mujhe", "mera", "meri", "mere", "tum", "tumhe", "aap", "apna", "apni",
    "saal", "kaam", "ghar", "subah", "raat", "khush", "dard", "thak", "gaya",
    "gayi", "chahiye", "lagta", "lagti", "bilkul", "shayad", "waise", "waqt",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "you", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "how", "why",
    "about", "just", "like", "from", "they", "them", "been", "being", "into",
    "hai", "hain", "aur", "par", "toh", "kya", "mein", "nahi", "bhi", "tha",
}


def _keywords(text: str) -> Set[str]:
    return {
        w for w in re.findall(r"[a-zA-Z\u0900-\u097F0-9]{3,}", (text or "").lower())
        if w not in _STOP_WORDS
    }


_CONCEPT_CLUSTERS: List[Set[str]] = [
    {"dog", "pet", "puppy", "retriever", "cat", "animal", "bruno", "walk"},
    {"coffee", "cafe", "cart", "espresso", "chai", "tea", "shop", "canteen", "bakery"},
    {"family", "mom", "mother", "dad", "father", "parents", "sister", "brother", "hospital", "surgery", "health"},
    {"work", "job", "office", "boss", "corporate", "overtime", "career", "business", "startup", "freelance", "clients", "company"},
    {"morning", "evening", "routine", "balcony", "weekend", "sleep", "peace", "calm", "quiet", "sukoon"},
    {"college", "school", "hackathon", "robotics", "exams", "coding", "python", "festival", "fest"},
]


def _expand_concepts(kws: Set[str]) -> Set[str]:
    """Expand keywords with lightweight semantic concept tags for indirect memory recall."""
    expanded = set(kws)
    for idx, cluster in enumerate(_CONCEPT_CLUSTERS):
        if kws & cluster:
            expanded.add(f"__concept_{idx}")
    return expanded


def detect_language_style(text: str, previous_lang: str = "en") -> str:
    """Detect whether the user is communicating in English, Hindi (Devanagari), or Hinglish."""
    if not text or not text.strip():
        return previous_lang
    if DEVANAGARI_RE.search(text):
        has_latin = bool(re.search(r"[a-zA-Z]{2,}", text))
        return "hinglish" if has_latin else "hi"
    tokens = set(re.findall(r"\b[a-zA-Z]+\b", text.lower()))
    hinglish_hits = tokens & HINGLISH_MARKERS
    if len(hinglish_hits) >= 2 or (len(hinglish_hits) == 1 and len(tokens) <= 6):
        return "hinglish"
    if len(tokens) >= 4 and not hinglish_hits:
        return "en"
    return previous_lang


@dataclass
class InsightRecord:
    category: str
    value: str
    source_turn: int
    source_snippet: str
    explicit: bool = True
    confidence: float = 0.9
    needs_confirmation: bool = False
    superseded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LayeredMemory:
    """Bounded, relevance-indexed conversational and manifestation memory."""

    MAX_WORKING_TURNS = 60
    MAX_NARRATIVE_ITEMS = 40

    def __init__(self, initial_context: Optional[Dict[str, Any]] = None):
        ctx = initial_context or {}
        self.working_turns: List[Dict[str, Any]] = []
        self.rolling_summary: List[str] = []
        self.narrative_items: List[InsightRecord] = []
        self.open_threads: List[str] = []
        self.rejected_topics: Set[str] = set()

        self.language: str = "en"
        self.preferred_depth: str = "balanced"
        self.user_asked_direct_question: bool = False

        self.manifestation: Dict[str, Optional[InsightRecord]] = {
            "user_name": None,
            "pride_2026": None,
            "pride_2027": None,
            "movie_scene": None,
            "character_name": None,
            "grounding_story": None,
            "blockers": None,
            "requests": None,
            "people": None,
            "time_energy": None,
            "thinking_habits": None,
            "unknowns": None,
            "emotion_note": None,
        }

        if ctx.get("user_name"):
            self.set_manifestation_insight(
                "user_name", str(ctx["user_name"]).strip(), turn_idx=0, snippet="pre-call context", explicit=True, confidence=1.0
            )
        for ctx_key, field_key in (
            ("pride2026", "pride_2026"),
            ("pride2027", "pride_2027"),
            ("characterNameIdea", "character_name"),
        ):
            if ctx.get(ctx_key):
                self.set_manifestation_insight(
                    field_key, str(ctx[ctx_key]).strip(), turn_idx=0, snippet="pre-call context", explicit=True, confidence=0.95
                )

    def record_turn(self, speaker: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        turn_idx = (self.working_turns[-1]["turn"] + 1) if self.working_turns else 1
        clean = (text or "").strip()
        self.working_turns.append({
            "turn": turn_idx,
            "speaker": speaker,
            "text": clean,
            "meta": metadata or {},
        })

        if speaker == "user" and clean:
            self.language = detect_language_style(clean, self.language)
            words = len(clean.split())
            if words <= 5:
                self.preferred_depth = "concise"
            elif words >= 20:
                self.preferred_depth = "reflective"
            else:
                self.preferred_depth = "balanced"
            self.user_asked_direct_question = "?" in clean or bool(
                re.search(r"\b(what do you think|tumhe kya lagta|do you think|tell me about|why|how|kya lagta|should i)\b", clean.lower())
            )

        # Compact older turns into semantic rolling summary when working window exceeds limit
        if len(self.working_turns) > self.MAX_WORKING_TURNS:
            evicted = self.working_turns[:-30]
            self.working_turns = self.working_turns[-30:]
            self._absorb_into_summary(evicted)
        elif len(self.working_turns) > 14 and len(self.working_turns) % 4 == 0:
            self._absorb_into_summary(self.working_turns[:-10])

        return turn_idx

    def _absorb_into_summary(self, turns: List[Dict[str, Any]]) -> None:
        """Synthesize concise, complete-clause summary entries from older turns without mid-word truncation."""
        summary_entries: List[str] = []
        # Prefer grounded narrative items from earlier turns
        for item in self.narrative_items:
            if not item.superseded:
                entry = f"{item.category}: {item.value}"
                if entry not in summary_entries:
                    summary_entries.append(entry)
        # Supplement with complete user statements from earlier turns if needed
        for t in turns:
            if t.get("speaker") == "user" and t.get("text"):
                txt = t["text"].strip()
                first_sent = re.split(r"(?<=[.!?।])\s+", txt)[0].strip()
                if len(first_sent) >= 12 and first_sent not in summary_entries:
                    summary_entries.append(first_sent)
        self.rolling_summary = summary_entries[-8:]

    def mark_last_hero_interrupted(self, heard_text: str) -> None:
        """Update the last Hero turn so memory reflects only what the user actually heard."""
        cleaned_heard = (heard_text or "").strip()
        for t in reversed(self.working_turns):
            if t.get("speaker") == "hero":
                if cleaned_heard:
                    t["text"] = f"{cleaned_heard} [interrupted]"
                    t["meta"]["interrupted"] = True
                else:
                    t["text"] = "[Hero started speaking and was interrupted immediately]"
                    t["meta"]["interrupted"] = True
                break

    def set_manifestation_insight(
        self,
        field_name: str,
        value: str,
        turn_idx: int,
        snippet: str,
        explicit: bool = True,
        confidence: float = 0.85,
        needs_confirmation: bool = False,
    ) -> None:
        if field_name not in self.manifestation:
            return
        clean_val = (value or "").strip()
        if not clean_val or clean_val.upper() == "NONE":
            return
        prev = self.manifestation.get(field_name)
        if prev:
            prev.superseded = True
        rec = InsightRecord(
            category=field_name,
            value=clean_val,
            source_turn=turn_idx,
            source_snippet=snippet,
            explicit=explicit,
            confidence=confidence,
            needs_confirmation=needs_confirmation,
        )
        self.manifestation[field_name] = rec
        self._append_narrative_record(rec)

    def _append_narrative_record(self, rec: InsightRecord) -> None:
        self.narrative_items.append(rec)
        if len(self.narrative_items) > self.MAX_NARRATIVE_ITEMS:
            # Keep non-superseded items and most recent entries
            active = [r for r in self.narrative_items if not r.superseded]
            self.narrative_items = active[-self.MAX_NARRATIVE_ITEMS:]

    def add_narrative_note(
        self,
        category: str,
        value: str,
        turn_idx: int,
        snippet: str,
        explicit: bool = True,
        confidence: float = 0.8,
    ) -> None:
        clean_val = (value or "").strip()
        if not clean_val:
            return
        if any(n.value.lower() == clean_val.lower() and not n.superseded for n in self.narrative_items):
            return
        self._append_narrative_record(
            InsightRecord(
                category=category,
                value=clean_val,
                source_turn=turn_idx,
                source_snippet=snippet,
                explicit=explicit,
                confidence=confidence,
            )
        )

    def apply_correction(self, correction_text: str, turn_idx: int) -> List[str]:
        """Apply a correction only to the board field that contains the contested fact."""
        self.add_narrative_note(
            category="user_correction",
            value=correction_text,
            turn_idx=turn_idx,
            snippet=correction_text,
            explicit=True,
            confidence=1.0,
        )

        statement = re.split(r"[.!?](?:\s|$)", correction_text, maxsplit=1)[0].strip()
        correction_prefix = (
            r"^(?:(?:quick |one )?correction\s*:?|actually(?: wait| no)?\b|not quite\b|no,|i meant\b|"
            r"you misunderstood\b|(?:that['’]s )?not what i meant\b|change it to\b)\s*[,;:—\-]*\s*"
        )
        replacement = statement
        while (stripped := re.sub(correction_prefix, "", replacement, flags=re.IGNORECASE)) != replacement:
            replacement = stripped
        has_replacement_cue = statement != replacement
        replacement = re.sub(r"^change it to\s+", "", replacement, flags=re.IGNORECASE)
        parts = re.split(r",?\s+not\s+", replacement, maxsplit=1, flags=re.IGNORECASE)
        positive = parts[0].strip(" ,")
        old = parts[1].strip(" ,") if len(parts) > 1 else ""
        if not positive or positive.lower().startswith(("don't ", "do not ", "skip ")):
            return []

        number_words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
        number = r"(?:\d+|" + "|".join(number_words) + ")"
        counted = re.search(rf"\b({number})\s+((?:[\w-]+\s+)*[\w-]+)$", positive, re.IGNORECASE)
        is_count_correction = bool(counted and re.fullmatch(rf"{number}(?:\s+.*)?", old, re.IGNORECASE))
        if counted and is_count_correction:
            noun = re.escape(counted[2].split()[-1])
            old_count = old.split()[0].lower()
            alternatives = [old_count]
            if old_count in number_words:
                alternatives.append(str(number_words.index(old_count)))
            elif old_count.isascii() and old_count.isdecimal() and int(old_count) < len(number_words):
                alternatives.append(number_words[int(old_count)])
            old_fact = re.compile(rf"\b(?:{'|'.join(alternatives)})\b(?=\s+(?:[\w-]+\s+){{0,2}}{noun}\b)", re.IGNORECASE)
        else:
            old_fact = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)", re.IGNORECASE) if old else None

        candidates = [
            (field, record) for field, record in self.manifestation.items()
            if field != "user_name" and record
        ]
        matching = [(field, record) for field, record in candidates if old_fact and old_fact.search(record.value)]
        target = max(matching, key=lambda item: item[1].source_turn, default=None)
        if target:
            field, record = target
            if counted and is_count_correction:
                corrected = old_fact.sub(lambda _: counted[1], record.value, count=1)
            elif re.match(r"^(?:i|we|my|our)\b", positive, re.IGNORECASE):
                corrected = positive
            else:
                corrected = old_fact.sub(lambda _: positive, record.value, count=1)
        else:
            if is_count_correction:
                return []
            # A replacement without a literal match must still identify one field through shared details.
            words = _keywords(positive) - {"really", "want", "actually", "instead"}
            matches = [(len(words & _keywords(record.value)), field) for field, record in candidates]
            matches.sort(reverse=True)
            if not matches or not matches[0][0] or (len(matches) > 1 and matches[0][0] == matches[1][0]):
                recent = [field for field, record in candidates if record.source_turn == turn_idx - 1]
                if not has_replacement_cue or old or len(recent) != 1:
                    return []
                field = recent[0]
            else:
                field = matches[0][1]
            if not has_replacement_cue and not old:
                self.manifestation[field].superseded = True
                self.manifestation[field] = None
                return [field]
            corrected = positive
        self.set_manifestation_insight(field, corrected, turn_idx, correction_text, explicit=True, confidence=1.0)
        updated = [field]
        if counted and is_count_correction and field in {"grounding_story", "pride_2026"}:
            # Both sections may cite the same past event.
            for other, previous in matching:
                if other != field and other in {"grounding_story", "pride_2026"}:
                    value = old_fact.sub(lambda _: counted[1], previous.value, count=1)
                    self.set_manifestation_insight(other, value, turn_idx, correction_text, explicit=True, confidence=1.0)
                    updated.append(other)
        return updated

    def add_open_thread(self, topic: str) -> None:
        clean = (topic or "").strip()
        if clean and clean not in self.open_threads:
            self.open_threads.append(clean)
            if len(self.open_threads) > 5:
                self.open_threads.pop(0)

    def reject_topic(self, topic: str) -> None:
        clean = (topic or "").strip()
        if clean:
            self.rejected_topics.add(clean)
            self.open_threads = [t for t in self.open_threads if clean.lower() not in t.lower()]

    def retrieve_relevant_context(self, latest_user_msg: str, max_recent: int = 12) -> Dict[str, Any]:
        """Retrieve relevant narrative facts & earlier turns scored by semantic overlap + recency."""
        recent = self.working_turns[-max_recent:]
        query_kw = _expand_concepts(_keywords(latest_user_msg))

        # Score all active narrative items by direct + indirect concept overlap + recency + explicitness
        scored_narrative: List[Tuple[float, InsightRecord]] = []
        total_items = max(1, len(self.narrative_items))
        for idx, item in enumerate(self.narrative_items):
            if item.superseded:
                continue
            item_kw = _expand_concepts(_keywords(f"{item.value} {item.source_snippet}"))
            overlap = len(query_kw & item_kw)
            recency_bonus = (idx + 1) / total_items
            explicit_bonus = 0.5 if item.explicit else 0.0
            score = (overlap * 3.0) + recency_bonus + explicit_bonus
            scored_narrative.append((score, item))

        scored_narrative.sort(key=lambda pair: pair[0], reverse=True)
        selected_narrative = [
            f"{it.category}: {it.value}" + (" [inferred, unconfirmed]" if not it.explicit else "")
            for _, it in scored_narrative[:8]
        ]

        # Also retrieve relevant older user turns outside the recent window (including indirect concept matches)
        relevant_older_turns: List[str] = []
        if query_kw and len(self.working_turns) > max_recent:
            older_pool = self.working_turns[:-max_recent]
            for t in older_pool:
                if t.get("speaker") == "user" and (_expand_concepts(_keywords(t.get("text", ""))) & query_kw):
                    relevant_older_turns.append(f"Turn {t['turn']}: {t['text']}")
            relevant_older_turns = relevant_older_turns[-3:]

        known_board = {
            k: rec.value
            for k, rec in self.manifestation.items()
            if rec is not None and not rec.superseded and rec.value
        }
        return {
            "recent_turns": recent,
            "earlier_summary": self.rolling_summary,
            "relevant_earlier_turns": relevant_older_turns,
            "narrative_highlights": selected_narrative,
            "known_insights": known_board,
            "open_threads": list(self.open_threads),
            "rejected_topics": sorted(self.rejected_topics),
            "language": self.language,
            "preferred_depth": self.preferred_depth,
            "user_asked_direct_question": self.user_asked_direct_question,
        }

    def export_manifestation_dict(self) -> Dict[str, str]:
        return {
            k: (rec.value if rec and not rec.superseded else "")
            for k, rec in self.manifestation.items()
        }

    def export_provenance(self) -> Dict[str, Dict[str, Any]]:
        """Expose explicit vs inferred provenance and confidence for board transparency."""
        out: Dict[str, Dict[str, Any]] = {}
        for k, rec in self.manifestation.items():
            if rec and not rec.superseded and rec.value:
                out[k] = {
                    "value": rec.value,
                    "explicit": rec.explicit,
                    "confidence": rec.confidence,
                    "source_turn": rec.source_turn,
                }
        return out
