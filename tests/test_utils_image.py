import base64

import numpy as np

from app.utils.image import draw_bbox, encode_image_base64


def test_draw_bbox_does_not_mutate_original_image():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    original = image.copy()

    annotated = draw_bbox(image, (5, 5, 40, 40))

    assert np.array_equal(image, original)
    assert not np.array_equal(annotated, original)


def test_encode_image_base64_returns_decodable_data_uri():
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    data_uri = encode_image_base64(image)

    assert data_uri.startswith("data:image/jpeg;base64,")
    payload = data_uri.removeprefix("data:image/jpeg;base64,")
    decoded = base64.b64decode(payload)
    assert decoded[:2] == b"\xff\xd8"  # JPEG magic bytes
