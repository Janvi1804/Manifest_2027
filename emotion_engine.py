"""
Comprehensive Emotion & Sentiment Context Awareness Engine for Manifest 2027
Covers 15 Deep Human Emotional States:
1.  VULNERABLE_TENDER       - Raw openness, exposed, fragile truth
2.  GRIEF_LOSS_REGRET       - Heartbreak, mourning, lost opportunities, pain
3.  OVERWHELMED_BURNOUT     - Exhaustion, depleted, sensory overload
4.  FRUSTRATION_ANGER       - Resentment, blocked fire, feeling trapped, boundary defense
5.  IMPOSTOR_SHAME          - Self-criticism, unworthiness, feeling like a fraud
6.  LONELINESS_ISOLATION    - Solitary struggle, feeling unseen or misunderstood
7.  SKEPTICAL_GUARDED       - Cynicism, doubt, protective hesitation
8.  CONFUSED_CROSSROADS     - Mental fog, indecision, split paths
9.  HOPEFUL_YEARNING        - Tender longing, wanting better, quiet wish
10. DETERMINED_GRIT         - Relentless perseverance, stubborn fight, endurance
11. PROUD_ACCOMPLISHED      - Earned pride, diligence, honoured milestones
12. AUDACIOUS_SOVEREIGN     - Boldness, regal command, unbounded vision
13. EUPHORIC_PLAYFUL        - Joy, lightheartedness, exuberance, laughter
14. GRATITUDE_REVERENCE     - Deep thankfulness, sacred awe, humbled blessing
15. PEACEFUL_GROUNDED       - Stillness, morning serenity, unhurried ease
"""
import re
from typing import Dict, Any, List, Optional

# 15 Emotion Constants
EMOTION_VULNERABLE = "vulnerable_tender"
EMOTION_GRIEF = "grief_loss_regret"
EMOTION_OVERWHELMED = "overwhelmed_burnout"
EMOTION_FRUSTRATION = "frustration_anger"
EMOTION_IMPOSTOR = "impostor_shame"
EMOTION_LONELINESS = "loneliness_isolation"
EMOTION_SKEPTICAL = "skeptical_guarded"
EMOTION_CONFUSED = "confused_crossroads"
EMOTION_HOPEFUL = "hopeful_yearning"
EMOTION_DETERMINED = "determined_grit"
EMOTION_PROUD = "proud_accomplished"
EMOTION_AUDACIOUS = "audacious_sovereign"
EMOTION_EUPHORIC = "euphoric_playful"
EMOTION_GRATITUDE = "gratitude_reverence"
EMOTION_GROUNDED = "peaceful_grounded"
EMOTION_NEUTRAL = "neutral_reflective"

# Rich Multilingual & Conversational Markers
LEXICON = {
    EMOTION_VULNERABLE: [
        "vulnerable", "scared", "afraid", "nervous", "shy", "exposed", "soft", 
        "hesitant", "scary", "dar lag raha", "frightened", "trembling", "naked truth"
    ],
    EMOTION_GRIEF: [
        "grief", "loss", "lost", "heartbroken", "heartbreak", "cried", "crying", "tears",
        "regret", "mourning", "passed away", "miss them", "hurts", "pain", "sad", "sadness",
        "shattered", "broke my heart", "broke up", "breakup", "dard", "khona"
    ],
    EMOTION_OVERWHELMED: [
        "overwhelmed", "exhausted", "burnout", "burned out", "tired", "too much", "drowning",
        "suffocating", "pressure", "stress", "stressed", "hectic", "no energy", "depleted",
        "running on fumes", "can't take it", "thak gaya", "pareshan"
    ],
    EMOTION_FRUSTRATION: [
        "angry", "frustrated", "annoyed", "pissed", "furious", "unfair", "betrayed", "betrayal",
        "stuck", "fed up", "screwed", "resent", "resentment", "sick of", "hate", "gussa"
    ],
    EMOTION_IMPOSTOR: [
        "impostor", "fraud", "unworthy", "not good enough", "fail", "failure", "insecure",
        "insecurities", "ashamed", "shame", "guilt", "guilty", "don't deserve", "fake"
    ],
    EMOTION_LONELINESS: [
        "lonely", "alone", "isolated", "nobody understands", "on my own", "solitary",
        "alienated", "no support", "akela", "tanha", "nobody cares"
    ],
    EMOTION_SKEPTICAL: [
        "skeptical", "cynical", "doubt", "doubtful", "does this work", "is this real",
        "fake manifestation", "not sure if real", "bs", "gimmick", "questioning"
    ],
    EMOTION_CONFUSED: [
        "confused", "crossroads", "don't know what i want", "lost my way", "foggy", 
        "indecisive", "dilemma", "clueless", "no idea", "directionless", "kya karu"
    ],
    EMOTION_HOPEFUL: [
        "hope", "hopeful", "wish", "wishing", "yearn", "yearning", "longing", "someday",
        "aspire", "craving", "praying", "fingers crossed", "dreaming"
    ],
    EMOTION_DETERMINED: [
        "determined", "grit", "perseverance", "fight", "won't give up", "relentless", 
        "hustle", "endure", "survived", "push through", "unstoppable", "disciplined", "diligence"
    ],
    EMOTION_PROUD: [
        "proud", "achieved", "built", "launched", "pulled off", "finally did it", 
        "milestone", "accomplished", "proud of myself", "made it happen", "victory", "pride"
    ],
    EMOTION_AUDACIOUS: [
        "audacious", "bold", "massive", "huge", "sovereign", "empire", "dominate",
        "limitless", "unapologetic", "fearless", "sovereignty", "billion", "global scale"
    ],
    EMOTION_EUPHORIC: [
        "excited", "happy", "joy", "joyful", "fun", "laugh", "laughing", "amazing",
        "thrilled", "celebrating", "ecstatic", "vibrant", "khushi"
    ],
    EMOTION_GRATITUDE: [
        "grateful", "gratitude", "thankful", "blessed", "blessing", "appreciate",
        "thank god", "deeply touched", "shukriya", "dhanyawad", "reverence"
    ],
    EMOTION_GROUNDED: [
        "peace", "peaceful", "calm", "morning", "serene", "quiet", "tea", "ocean",
        "breathe", "breath", "stillness", "unhurried", "aligned", "sukoon", "ease"
    ]
}

# Emotion Archetype Metadata (Color Aura, Voice Cadence, SSML Rate/Pitch, Guidance Cue)
PROFILES = {
    EMOTION_VULNERABLE: {
        "label": "Vulnerable & Tender",
        "color": "#c084fc",  # Soft Violet
        "polarity": -0.25,
        "voice_rate": "-8%",
        "voice_pitch": "-1Hz",
        "guidance_cue": "Give them space; treat their honesty as real courage, in plain words."
    },
    EMOTION_GRIEF: {
        "label": "Grieving & Honoring Loss",
        "color": "#818cf8",  # Deep Indigo
        "polarity": -0.80,
        "voice_rate": "-12%",
        "voice_pitch": "-2Hz",
        "guidance_cue": "Don't rush past their pain. Acknowledge what they lost before talking about 2027."
    },
    EMOTION_OVERWHELMED: {
        "label": "Overwhelmed & Burned Out",
        "color": "#38bdf8",  # Sky Blue
        "polarity": -0.65,
        "voice_rate": "-10%",
        "voice_pitch": "-2Hz",
        "guidance_cue": "Slow down dramatically. Guide them into an unhurried exhale."
    },
    EMOTION_FRUSTRATION: {
        "label": "Frustrated & Fiery",
        "color": "#ef4444",  # Crimson Fire
        "polarity": -0.40,
        "voice_rate": "-2%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Acknowledge the frustration without judging it. Help that energy feel useful, not stuck."
    },
    EMOTION_IMPOSTOR: {
        "label": "Impostor Doubt & Self-Judgement",
        "color": "#a855f7",  # Amethyst
        "polarity": -0.50,
        "voice_rate": "-6%",
        "voice_pitch": "-1Hz",
        "guidance_cue": "Remind them of a real, specific thing they already did well."
    },
    EMOTION_LONELINESS: {
        "label": "Solitary & Seeking Alignment",
        "color": "#6366f1",  # Twilight Cobalt
        "polarity": -0.45,
        "voice_rate": "-6%",
        "voice_pitch": "-1Hz",
        "guidance_cue": "Remind them 'we are here as a mirror'. They are not doing this alone."
    },
    EMOTION_SKEPTICAL: {
        "label": "Skeptical & Guarded",
        "color": "#94a3b8",  # Slate Silver
        "polarity": 0.0,
        "voice_rate": "-4%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Do not argue or convince. Invite them to look only at what their hands built."
    },
    EMOTION_CONFUSED: {
        "label": "Crossroads & Seeking Clarity",
        "color": "#2dd4bf",  # Teal Cyan
        "polarity": -0.10,
        "voice_rate": "-5%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Strip away the 100 choices. Bring focus back to a single morning moment."
    },
    EMOTION_HOPEFUL: {
        "label": "Hopeful & Tender Yearning",
        "color": "#f472b6",  # Rose Quartz
        "polarity": 0.60,
        "voice_rate": "-3%",
        "voice_pitch": "+0.5Hz",
        "guidance_cue": "Protect that tender flame. Gently expand what they dare to yearn for."
    },
    EMOTION_DETERMINED: {
        "label": "Determined & Relentless Grit",
        "color": "#e11d48",  # Ruby Core
        "polarity": 0.70,
        "voice_rate": "+0%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Reflect back their grit in plain words — they've kept going before."
    },
    EMOTION_PROUD: {
        "label": "Grounded Pride & Fulfillment",
        "color": "#fbbf24",  # Warm Amber Gold
        "polarity": 0.85,
        "voice_rate": "-2%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Savour the milestone completely. Do not rush past their pride."
    },
    EMOTION_AUDACIOUS: {
        "label": "Audacious & Sovereign Leader",
        "color": "#f97316",  # Solar Ember
        "polarity": 0.95,
        "voice_rate": "+3%",
        "voice_pitch": "+1Hz",
        "guidance_cue": "Match their energy. Reflect the confident leader they already sound like."
    },
    EMOTION_EUPHORIC: {
        "label": "Joyful & Exuberant",
        "color": "#facc15",  # Radiant Sun
        "polarity": 0.90,
        "voice_rate": "+4%",
        "voice_pitch": "+1.5Hz",
        "guidance_cue": "Celebrate their lightness and childlike vitality."
    },
    EMOTION_GRATITUDE: {
        "label": "Grateful & Sacred Awe",
        "color": "#f59e0b",  # Golden Honey
        "polarity": 0.90,
        "voice_rate": "-5%",
        "voice_pitch": "-0.5Hz",
        "guidance_cue": "Hold reverent silence. Let the grace of their thankfulness expand."
    },
    EMOTION_GROUNDED: {
        "label": "Serene & Deeply Centered",
        "color": "#34d399",  # Emerald Sage
        "polarity": 0.80,
        "voice_rate": "-6%",
        "voice_pitch": "-1Hz",
        "guidance_cue": "Keep the unhurried morning rhythm alive."
    },
    EMOTION_NEUTRAL: {
        "label": "Reflective & Introspective",
        "color": "#a78bfa",  # Celestial Lavender
        "polarity": 0.0,
        "voice_rate": "-3%",
        "voice_pitch": "+0Hz",
        "guidance_cue": "Curious and attentive. Act as a crystal clear mirror."
    }
}

# Contextual disambiguation phrases that indicate uncertainty rather than bereavement
_UNCERTAINTY_LOST_PHRASES = (
    "feel lost", "feeling lost", "totally lost", "completely lost", "lost about",
    "lost in", "lost track", "lost my way", "samajh nahi", "kya karu", "pata nahi",
)

# Humor/sarcasm markers to avoid over-interpreting casual banter as crisis
_LIGHT_HUMOR_MARKERS = ("haha", "hehe", "lol", "jk", "just kidding", "mazak", "funny")

# Kept for backward-compatible imports; intentionally minimal so fallback replies never sound like therapy templates
EMOTION_BRIDGES = {cat: "" for cat in PROFILES}


class EmotionEngine:
    def __init__(self):
        self.history_emotions: List[Dict[str, Any]] = []

    def analyze(self, text: str, stage: int = 1, recent_context: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Analyze user utterance with word-boundary matching, contextual disambiguation,
        mixed-emotion support, and explicit uncertainty/confidence tracking.
        """
        clean_text = (text or "").lower().strip()
        if not clean_text:
            profile = PROFILES[EMOTION_NEUTRAL]
            return {
                "primary_emotion": EMOTION_NEUTRAL,
                "secondary_emotion": None,
                "label": "Open & Receptive",
                "polarity": 0.0,
                "intensity": "gentle",
                "confidence": 0.0,
                "is_uncertain": True,
                "is_mixed": False,
                "color": profile["color"],
                "voice_rate": profile["voice_rate"],
                "voice_pitch": profile["voice_pitch"],
                "guidance_cue": profile["guidance_cue"],
                "stage": stage,
            }

        scores = {cat: 0.0 for cat in LEXICON}

        for cat, keywords in LEXICON.items():
            for kw in keywords:
                if " " in kw:
                    if kw in clean_text:
                        scores[cat] += 2.0
                else:
                    if re.search(r"\b" + re.escape(kw) + r"\b", clean_text):
                        scores[cat] += 1.0

        # Contextual disambiguation: "totally lost about 2027" is confusion, NOT grief/bereavement.
        if any(p in clean_text for p in _UNCERTAINTY_LOST_PHRASES):
            scores[EMOTION_CONFUSED] += 2.0
            if scores[EMOTION_GRIEF] > 0 and not any(
                g in clean_text for g in ("grief", "passed away", "mourning", "cried", "tears", "heartbreak", "breakup", "loss of")
            ):
                scores[EMOTION_GRIEF] = 0.0

        # Humor/banter softener: avoid over-dramatizing lighthearted remarks.
        if any(h in clean_text for h in _LIGHT_HUMOR_MARKERS):
            scores[EMOTION_EUPHORIC] += 1.0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        primary, primary_score = ranked[0]
        secondary, secondary_score = ranked[1] if len(ranked) > 1 else (None, 0.0)

        if primary_score == 0.0:
            primary = EMOTION_NEUTRAL
            secondary = None

        is_mixed = secondary_score > 0.0 and secondary != primary and secondary_score >= (primary_score * 0.6)
        confidence = round(min(1.0, primary_score / 3.0), 2) if primary_score > 0 else 0.25
        is_uncertain = primary_score < 1.5

        profile = PROFILES.get(primary, PROFILES[EMOTION_NEUTRAL])

        if primary_score >= 3:
            intensity = "very_high"
        elif primary_score >= 2:
            intensity = "high"
        elif primary_score >= 1:
            intensity = "moderate"
        else:
            intensity = "subtle"

        result = {
            "primary_emotion": primary,
            "secondary_emotion": secondary if is_mixed else None,
            "label": profile["label"],
            "polarity": profile["polarity"],
            "intensity": intensity,
            "confidence": confidence,
            "is_uncertain": is_uncertain,
            "is_mixed": is_mixed,
            "color": profile["color"],
            "voice_rate": profile["voice_rate"],
            "voice_pitch": profile["voice_pitch"],
            "guidance_cue": profile["guidance_cue"],
            "stage": stage,
        }

        self.history_emotions.append(result)
        return result
