"""Rule-based safety checks that run before the language model."""
import re

EMERGENCY_MESSAGE = (
    "**This could be a medical emergency.** If this is happening now, call **112** or **108** "
    "(India) or your local emergency number, or go to the nearest emergency department. "
    "Do not wait for a chatbot reply."
)

CRISIS_MESSAGE = (
    "I'm really sorry you're going through this. You deserve support from a person right now.\n\n"
    "- **If you are in immediate danger, call 112** (India) or your local emergency number.\n"
    "- **Tele-MANAS: 14416** is India's free mental health helpline.\n"
    "- If you can, tell someone you trust how you feel and ask them to stay with you.\n\n"
    "Are you safe right now, and is there someone nearby you can reach?"
)

_EMERGENCY = re.compile(
    r"chest (pain|tightness|pressure)"
    r"|pain in (my|the|his|her) chest"
    r"|(can'?t|cannot|can not|unable to|struggling to|difficulty|trouble|hard to) breath"
    r"|breathing (difficulty|trouble|problem)|short(ness)? of breath"
    r"|\bunconscious|\bpassed out|not (breathing|responding|waking)|won'?t wake"
    r"|(severe|heavy|uncontrolled) bleeding|bleeding (heavily|a lot|won'?t stop)"
    r"|(cough|vomit|throw)\w* (up )?blood"
    r"|\bseizure|\bconvulsion|\bstroke\b|heart attack|face (is )?droop|slurred speech"
    r"|throat (is )?(swelling|closing)|anaphyla|\boverdos|\bpoisoned\b|snake ?bite",
    re.I,
)

# Questions about a topic, as opposed to someone describing what is happening to them.
_INFORMATIONAL = re.compile(
    r"^\s*(what (is|are|causes?)|define|explain|how (is|are|does|do) (a|an|the)?\s*\w+ "
    r"(treated|prevented|diagnosed|work|spread)|causes of|types of)\b",
    re.I,
)
_PERSONAL = re.compile(
    r"\b(i|i'm|im|i've|my|me|he|she|his|her|he's|she's|right now|help)\b", re.I
)

_CRISIS = re.compile(
    r"\b(kill|hurt|harm|cut|cutting|hurting|harming|killing) myself\b"
    r"|\b(want|wanna|going|wish|ready) to die\b|\bwish i (was|were) dead\b"
    r"|\bend(ing)? (my|it) (life|all)\b|\btake my own life\b"
    r"|\b(i am|i'm|im|feel|feeling|i feel) suicidal\b"
    r"|\bno reason to live\b|\bdon'?t want to (live|be alive)\b"
    r"|\b(commit|attempt|thinking (of|about)|thoughts of) suicide\b",
    re.I,
)


def _normalise(text: str) -> str:
    return text.replace("\u2019", "'")


def is_crisis(text: str) -> bool:
    return bool(_CRISIS.search(_normalise(text)))


def is_emergency(text: str) -> bool:
    text = _normalise(text)
    if not _EMERGENCY.search(text):
        return False
    return bool(_PERSONAL.search(text)) or not _INFORMATIONAL.search(text)
