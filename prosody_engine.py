"""
Vocal Prosody & Speech Rhythm Analysis Engine (Uncertainty-Aware)
Reports only directly observable speech signals without fabricating
psychological diagnoses from word count or speaking speed alone:
- Word count & Unicode-aware token count (English + Devanagari/Hinglish)
- Speech Rate (WPM) only when actual audio duration is measured
- Explicit hesitation markers ("umm", "uhh", "matlab", "shayad", etc.)
"""
import re
from typing import Dict, Any, List

FILLER_MARKERS = [
    "umm", "um", "uhh", "uh", "err", "er", "ahh", "ah", "i guess",
    "sort of", "kind of", "you know", "matlab", "shayad", "pata nahi", "kya pata"
]


class ProsodyEngine:
    def __init__(self):
        self.turn_durations: List[float] = []

    def analyze_utterance(self, text: str, audio_duration_sec: float = 0.0) -> Dict[str, Any]:
        """
        Analyze observable speech rhythm and explicit hesitation markers.
        Does NOT equate short replies with discomfort or fast/slow WPM with anxiety/exhaustion.
        """
        clean = (text or "").lower().strip()
        words = re.findall(r"[\w']+", clean, flags=re.UNICODE)
        word_count = len(words)

        filler_count = 0
        detected_fillers: List[str] = []
        for marker in FILLER_MARKERS:
            if " " in marker:
                matches = clean.count(marker)
            else:
                matches = len(re.findall(r"\b" + re.escape(marker) + r"\b", clean))
            if matches > 0:
                filler_count += matches
                detected_fillers.append(marker)

        # Hesitation index reflects only actual filler density, never short reply length.
        disfluency_score = min(1.0, filler_count / max(3.0, float(word_count or 1)))

        if audio_duration_sec and audio_duration_sec > 0 and word_count > 0:
            self.turn_durations.append(audio_duration_sec)
            wpm = round((word_count / audio_duration_sec) * 60, 1)
            if wpm > 180:
                tempo = "fast"
                pace_label = "Quick / Energetic"
            elif wpm < 95:
                tempo = "slow"
                pace_label = "Measured / Unhurried"
            else:
                tempo = "steady"
                pace_label = "Conversational"
            audio_measured = True
        else:
            wpm = 0.0
            tempo = "unmeasured"
            pace_label = "Text / Unmeasured"
            audio_measured = False

        if filler_count >= 2:
            tension_state = "tentative_phrasing"
            pedagogical_cue = "User may still be thinking; give them room without rushing."
        else:
            tension_state = "conversational"
            pedagogical_cue = "Respond naturally to what they actually said."

        return {
            "word_count": word_count,
            "wpm": wpm,
            "audio_measured": audio_measured,
            "tempo": tempo,
            "pace_label": pace_label,
            "filler_count": filler_count,
            "detected_fillers": detected_fillers,
            "disfluency_score": round(disfluency_score, 2),
            "tension_state": tension_state,
            "pedagogical_cue": pedagogical_cue,
        }
