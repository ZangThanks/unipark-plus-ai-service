import numpy as np
from paddleocr import PaddleOCR


class PlateOCR:
    """Wraps PaddleOCR (v3.x pipeline API) to read the character string off a cropped plate image."""

    def __init__(self, lang: str = "en") -> None:
        self._ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            lang=lang,
            # enable_mkldnn=True gây lỗi "ConvertPirAttribute2RuntimeAttribute not support" trên
            # paddlepaddle 3.3.x CPU (bug đã biết của Paddle, xem PaddlePaddle/Paddle#77340).
            enable_mkldnn=False,
        )

    def recognize(self, plate_image: np.ndarray) -> tuple[str, float]:
        """Return (raw_text, confidence). raw_text is "" if nothing was read."""
        results = self._ocr.predict(plate_image)
        if not results:
            return "", 0.0

        res = results[0]
        texts = res["rec_texts"]
        scores = res["rec_scores"]
        boxes = res["rec_boxes"]

        if not texts:
            return "", 0.0

        # Sort top-to-bottom then left-to-right so 2-line plates concatenate in reading order.
        order = sorted(range(len(texts)), key=lambda i: (boxes[i][1], boxes[i][0]))
        texts = [texts[i] for i in order]
        scores = [scores[i] for i in order]

        raw_text = "".join(texts)
        avg_confidence = sum(scores) / len(scores)
        return raw_text, avg_confidence
