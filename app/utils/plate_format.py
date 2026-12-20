import re

_ALLOWED_CHARS_PATTERN = re.compile(r"[^A-Z0-9\-.]")
_PLATE = re.compile(r"[0-9]{2}[A-Z][A-Z0-9]?(?:[0-9]{4}|[0-9]{3}\.?[0-9]{2})")


def plate_error(text: str) -> str | None:
    """Validate normalized OCR without inventing missing characters."""
    compact = text.replace("-", "")
    if not compact.strip("."):
        return "NO_TEXT"
    if len(compact.replace(".", "")) < 7:
        return "INCOMPLETE_PLATE"
    # A visible decimal point requires three digits before it and two after it.
    if not _PLATE.fullmatch(compact):
        return "INVALID_FORMAT"
    return None


def normalize_plate_text(raw_text: str) -> str:
    """Uppercase and strip characters that can't appear on a VN license plate.

    Also eliminates false-positive digits caused by the circular Vietnam national emblem
    embossed between the 2-digit province code and series (e.g., '299-Y3' -> '29-Y3').
    """
    text = raw_text.upper().replace(" ", "")
    text = _ALLOWED_CHARS_PATTERN.sub("", text)
    # Khử các số 0 thừa do viền hoặc ốc vít đứng ở đầu chuỗi (vd: 0092-CA... -> 92-CA..., 092-CA... -> 92-CA...)
    text = re.sub(r"^0+(\d{2}-?[A-Z])", r"\1", text)
    # Khử chữ số thứ 3 thừa do hình tròn Quốc huy dập nổi bị đọc nhầm (vd: 299-Y3 -> 29-Y3, 299Y3 -> 29Y3)
    text = re.sub(r"^(\d{2})\d(-?[A-Z])", r"\1\2", text)
    # Gộp các dấu chấm hoặc gạch ngang liên tiếp nếu có
    text = re.sub(r"\.+", ".", text)
    text = re.sub(r"-+", "-", text)
    return text

