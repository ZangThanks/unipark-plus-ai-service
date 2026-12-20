import re

import cv2
import numpy as np
from paddleocr import PaddleOCR

from app.utils.plate_format import normalize_plate_text

_TOP = re.compile(r"[0-9]{2}-?[A-Z][A-Z0-9]?")
_BOTTOM = re.compile(r"(?:[0-9]{4}|[0-9]{3}\.?[0-9]{2})")


def _missing_row(image, result, text: str) -> tuple[np.ndarray, bool] | None:
    """Use only an isolated row whose content and position agree."""
    h, w = image.shape[:2]
    if w > 2.2 * h or len(result["rec_boxes"]) != 1:
        return None
    x1, y1, x2, y2 = _extract_box_coords(result["rec_boxes"][0])
    if x2 - x1 < w * 0.35 or y2 <= y1:
        return None
    center = (y1 + y2) / 2
    is_top = bool(_TOP.fullmatch(text))
    if is_top:
        if center > 0.42 * h:
            return None
    elif not _BOTTOM.fullmatch(text) or center < 0.58 * h:
        return None

    # Estimate skew from the recognized row, then take the opposite half.
    polygons = result.get("rec_polys")
    if polygons is not None and len(polygons) == 1:
        polygon = np.asarray(polygons[0], dtype=float)
        if polygon.shape == (4, 2):
            dx, dy = polygon[1] - polygon[0]
            angle = np.degrees(np.arctan2(dy, dx))
            if 2 <= abs(angle) <= 20:
                rotation = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
                image = cv2.warpAffine(image, rotation, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return (image[h // 2:] if is_top else image[:h // 2]), is_top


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

        raw, confidence = _sort_and_merge_boxes(texts, boxes, scores)
        text = normalize_plate_text(raw)
        missing = _missing_row(plate_image, res, text)
        if missing is None:
            return raw, confidence

        row, is_top = missing
        extra = self._ocr.predict(row)
        if not extra:
            return raw, confidence
        other = extra[0]
        other_raw, other_confidence = _sort_and_merge_boxes(
            other["rec_texts"], other["rec_boxes"], other["rec_scores"]
        )
        other_text = normalize_plate_text(other_raw)
        if not (_BOTTOM if is_top else _TOP).fullmatch(other_text):
            return raw, confidence
        combined = text + other_text if is_top else other_text + text
        return combined, min(confidence, other_confidence)

