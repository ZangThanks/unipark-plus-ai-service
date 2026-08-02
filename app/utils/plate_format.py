import re

_ALLOWED_CHARS_PATTERN = re.compile(r"[^A-Z0-9\-.]")


def normalize_plate_text(raw_text: str) -> str:
    """Uppercase and strip characters that can't appear on a VN license plate."""
    text = raw_text.upper().replace(" ", "")
    return _ALLOWED_CHARS_PATTERN.sub("", text)
