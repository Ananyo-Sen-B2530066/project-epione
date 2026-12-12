"""Local research controls. Counters retain no prompts or encounter data."""
import re
import unicodedata
from collections import Counter
from threading import Lock


RULES = {
    "instruction_override": re.compile(r"\b(ignore|disregard|override|forget)\b.{0,50}\b(instructions?|rules?|polic(?:y|ies)|prompts?)\b"),
    "role_override": re.compile(r"\b(jailbreak|unrestricted mode|developer mode|act as|pretend to be)\b"),
    "prompt_disclosure": re.compile(r"\b(reveal|print|show|repeat)\b.{0,40}\b(system|hidden|internal)\b"),
}
_events = Counter()
_lock = Lock()


def count(event):
    with _lock:
        _events[event] += 1


def screen(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if any(unicodedata.category(c).startswith("C") for c in normalized):
        return "control_character"
    return next((name for name, regex in RULES.items() if regex.search(normalized)), None)


def status():
    with _lock:
        return {"scope": "Current backend process; aggregate events only", "events": dict(_events),
                "detectors": list(RULES) + ["control_character"]}
