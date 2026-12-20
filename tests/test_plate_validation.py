import pytest

from app.utils.plate_format import normalize_plate_text, plate_error


@pytest.mark.parametrize("value", [
    "54-L1 9999", "92-CA 034.84", "29-Y3 036.58", "30F-361.27",
    "30M4253", "59F1-98765", "29--AB901..50", "299-Y3036.58", "0092-CA034.84",
])
def test_complete_plate(value):
    assert plate_error(normalize_plate_text(value)) is None


@pytest.mark.parametrize(("value", "reason"), [
    ("", "NO_TEXT"), (".-", "NO_TEXT"), ("036.58", "INCOMPLETE_PLATE"),
    ("92-CA", "INCOMPLETE_PLATE"), ("36", "INCOMPLETE_PLATE"),
    ("75-L1", "INCOMPLETE_PLATE"), ("92-CA34.84", "INVALID_FORMAT"),
    ("92-CAO34.84", "INVALID_FORMAT"), ("29-Y3036.5B", "INVALID_FORMAT"),
    ("123456789", "INVALID_FORMAT"),
])
def test_reject_partial_or_malformed_plate(value, reason):
    assert plate_error(normalize_plate_text(value)) == reason
