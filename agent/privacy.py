"""Strip obvious personal data before it is stored or sent to outside services.

Pattern-based, so it is a safety net and not a full PII detector.
"""
import re

PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), "[IBAN]"),
    (re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), "[CARD]"),
    (re.compile(r"(?<!\w)\+?\d(?:[ -]?\d){8,11}\b"), "[PHONE]"),
    (re.compile(r"\b(pin|cvv|cvc|password|otp)(\s*(?:is|:|=)\s*)\S+", re.I), r"\1\2[SECRET]"),
]


def redact(text):
    for pattern, replacement in PATTERNS:
        text = pattern.sub(replacement, text)
    return text
