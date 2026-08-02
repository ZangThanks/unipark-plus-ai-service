import cv2
import numpy as np


def decode_image(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw uploaded bytes into a BGR OpenCV image, or None if invalid."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        return None
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return image


def crop_with_padding(image: np.ndarray, bbox: tuple[int, int, int, int], padding_ratio: float = 0.05) -> np.ndarray:
    """Crop a region from image given bbox (x1, y1, x2, y2), with a small padding margin."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox

    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    return image[y1:y2, x1:x2]


def upscale_if_small(image: np.ndarray, min_height: int = 64) -> np.ndarray:
    """Upscale a cropped plate image if it's too small for reliable OCR."""
    height, width = image.shape[:2]
    if height >= min_height:
        return image

    scale = min_height / height
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
