import numpy as np
from paddleocr import PaddleOCR


def _extract_box_coords(box) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) from box representation."""
    b = np.array(box, dtype=float)
    if b.ndim == 2 and b.shape[0] >= 4:
        return float(np.min(b[:, 0])), float(np.min(b[:, 1])), float(np.max(b[:, 0])), float(np.max(b[:, 1]))
    elif b.ndim == 1 and len(b) >= 4:
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return 0.0, 0.0, 0.0, 0.0


def _sort_and_merge_boxes(texts: list[str], boxes, scores: list[float]) -> tuple[str, float]:
    """Group boxes into rows and sort left-to-right within each row."""
    if not texts:
        return "", 0.0

    if len(texts) == 1:
        return texts[0], float(scores[0])

    items = []
    for i, (text, score, box) in enumerate(zip(texts, scores, boxes)):
        xmin, ymin, xmax, ymax = _extract_box_coords(box)
        yc = (ymin + ymax) / 2.0
        h = max(ymax - ymin, 1.0)
        items.append({"text": text, "score": float(score), "xmin": xmin, "yc": yc, "h": h})

    median_h = float(np.median([it["h"] for it in items]))
    line_thresh = max(median_h * 0.5, 10.0)

    # Lọc bỏ các box nhiễu (ốc vít góc biển số, vết ố, viền khung).
    # Chữ thật trên biển số luôn có chiều cao tương đối đồng đều và độ tin cậy cao (thường >0.85).
    # Box ốc vít thường có độ tin cậy thấp (<0.70) và kích thước nhỏ bất thường (< 0.65 * median_h).
    if len(items) > 1:
        filtered_items = [
            it for it in items
            if not (it["score"] < 0.70 and it["h"] < median_h * 0.65)
        ]
        # Nếu có các box chữ chính độ tin cậy cao (>=0.85), loại bỏ mọi box rác có score < 0.65
        has_high_conf = any(it["score"] >= 0.85 for it in filtered_items)
        if has_high_conf:
            filtered_items = [it for it in filtered_items if it["score"] >= 0.65]

        if filtered_items:
            items = filtered_items
            median_h = float(np.median([it["h"] for it in items]))
            line_thresh = max(median_h * 0.5, 10.0)

    # Sort items vertically by vertical center
    items.sort(key=lambda it: it["yc"])

    lines: list[list[dict]] = []
    for item in items:
        matched_line = None
        min_diff = float("inf")
        for line in lines:
            line_yc = sum(it["yc"] for it in line) / len(line)
            diff = abs(item["yc"] - line_yc)
            if diff <= line_thresh and diff < min_diff:
                min_diff = diff
                matched_line = line
        if matched_line is not None:
            matched_line.append(item)
        else:
            lines.append([item])

    # Sort lines top-to-bottom
    lines.sort(key=lambda line: sum(it["yc"] for it in line) / len(line))

    # Sort boxes in each line left-to-right
    for line in lines:
        line.sort(key=lambda it: it["xmin"])

    ordered_items = [it for line in lines for it in line]
    raw_text = "".join(it["text"] for it in ordered_items)
    avg_confidence = sum(it["score"] for it in ordered_items) / len(ordered_items)
    return raw_text, avg_confidence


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

        return _sort_and_merge_boxes(texts, boxes, scores)

