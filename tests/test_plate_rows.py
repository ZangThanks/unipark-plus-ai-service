from unittest.mock import Mock

import numpy as np
import pytest

from app.services.ocr import PlateOCR


def read(first, second, box, width=240):
    reader = PlateOCR.__new__(PlateOCR)
    reader._ocr = Mock()
    reader._ocr.predict.side_effect = [
        [{"rec_texts": [first], "rec_boxes": [box], "rec_scores": [0.9999],
          "rec_polys": [np.array([[10, 10], [200, 20], [200, 50], [10, 40]])]}],
        [{"rec_texts": [second], "rec_boxes": [[10, 0, 200, 60]], "rec_scores": [0.81]}],
    ]
    text, score = reader.recognize(np.zeros((160, width, 3), np.uint8))
    return text, score, reader._ocr.predict.call_count


def test_recover_only_complementary_rows_and_keep_weaker_score():
    assert read("92-CA", "034.84", [5, 5, 230, 70]) == ("92-CA034.84", 0.81, 2)
    assert read("036.58", "29-Y3", [5, 90, 230, 150]) == ("29-Y3036.58", 0.81, 2)
    assert read("92-CA", "29-Y3", [5, 5, 230, 70]) == ("92-CA", 0.9999, 2)


@pytest.mark.parametrize(("text", "width"), [("92-CA034.84", 240), ("036.58", 240),
                                           ("92-CA", 500), ("36", 240)])
def test_skip_unnecessary_or_ambiguous_second_pass(text, width):
    assert read(text, "034.84", [5, 5, 230, 70], width) == (text, 0.9999, 1)
