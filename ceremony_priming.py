"""Interpret voice priming answers as participant-supplied context."""

import re

PRIMING_FIELDS = {
    "beginning", "before_pride", "before_gratitude", "after_pride",
    "after_gratitude", "ritual", "gift", "dream",
}

PRIMING_QUESTIONS = {
    "beginning": r"\bhow did (?:your )?2026 (?:begin|start)\b",
    "before_pride": r"\b(?:proud|pride|bliss|happy|felt free)\b.{0,40}\bbefore july\b",
    "after_pride": r"\b(?:proud|pride|bliss|happy|felt free)\b.{0,40}\bafter july\b",
    "before_gratitude": r"\b(?:who|whom)\b.{0,40}\b(?:thankful|grateful|thank)\b",
    "after_gratitude": r"\b(?:who|whom)\b.{0,40}\b(?:thankful|grateful|thank)\b",
    "ritual": r"\b(?:what|which)\b.{0,38}\b(?:ritual|routine)\b.{0,55}\b(?:carried|got|helped)\b",
    "gift": r"\b(?:what|which)\b.{0,45}\bgift\b.{0,35}\b2026\b",
    "dream": r"\b(?:what(?:'s| is) your (?:2027 )?dream|what do you (?:want|hope) (?:for|in) 2027)\b",
}


def voice_priming(context):
    supplied = context.get("priming")
    if not isinstance(supplied, dict):
        return {}
    return {
        key: value.strip()[:800]
        for key, value in supplied.items()
        if key in PRIMING_FIELDS and isinstance(value, str) and value.strip()
    }


def roar_text(context):
    value = context.get("roar")
    return value.strip()[:2400] if isinstance(value, str) else ""


def roar_excerpt(speech):
    """Quote a concrete short span without paraphrasing the participant."""
    clauses = re.split(r"(?<=[.!?])\s+|[,;]\s+|\s+(?=because\b)", re.sub(r"\s+", " ", speech))
    substantive = next((
        clause for clause in clauses if len(clause.split()) >= 5
        and re.search(r"\b(?:i|my|we|our)\b", clause, re.I)
    ), "")
    return " ".join(substantive.split()[:16]).strip(' .!?,"“”')


def offer_tier(speech):
    """Route offers using evidence in the speech rather than vocal style."""
    intensity = re.search(r"\b(?:matters|commit(?:ted)?|ready|keep showing up|every (?:day|week)|promise)\b", speech, re.I)
    intention = re.search(r"\b(?:i will|i plan|i want to|i choose to|i intend to|i am going to|i'm going to)\b", speech, re.I)
    complexity = re.search(r"\b(?:because|so that|alongside|while i|by [a-z]+ing|even if)\b", speech, re.I)
    return "higher" if intensity and intention and complexity else "baseline"


def repeats_priming(question, answers):
    if not answers:
        return False
    if re.search(r"\b(?:what should (?:i|we) call you|what(?:'s| is) your name)\b", question, re.I):
        return True
    if re.search(r"\bwhat (?:happened|did you do) in july\b", question, re.I):
        return True
    if ("before_pride" in answers or "after_pride" in answers) and re.search(
        r"\bwhat\b.{0,35}\bproud of\b.{0,22}\b(?:2026|last year)\b", question, re.I
    ):
        return True
    return any(
        re.search(pattern, question, re.I)
        for field, pattern in PRIMING_QUESTIONS.items() if field in answers
    )
