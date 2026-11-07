import base64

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


def draw_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Return a copy of image with a rectangle drawn around bbox (x1, y1, x2, y2)."""
    annotated = image.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
    return annotated


def encode_image_base64(image: np.ndarray, quality: int = 85) -> str:
    """Encode image as JPEG and return a data URI usable directly in <img src>/RN <Image uri>."""
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Không encode được ảnh sang JPEG")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def encode_image_webp_base64(image: np.ndarray, quality: int = 60) -> str:
    """Như encode_image_base64 nhưng WebP: ảnh minh hoạ nhỏ hơn JPEG khoảng 2,5 lần ở cùng độ rõ.

    Dùng cho kết quả gửi về qua đường mạng chậm (AI chạy sau ngrok). Trình duyệt và React Native
    đều hiển thị được data URI image/webp.
    """
    ok, buffer = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise ValueError("Không encode được ảnh sang WebP")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/webp;base64,{b64}"
