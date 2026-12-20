import base64

import numpy as np

from app.utils.image import draw_bbox, encode_image_base64, prepare_plate_crop


def test_plate_crop_rejects_empty_and_extreme_boxes():
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    for box in [(20, 30, 10, 5), (0, 0, 300, 15), (900, 0, 910, 20), (0, 0, 15, 10)]:
        assert prepare_plate_crop(image, box) is None


def test_plate_crop_keeps_aspect_ratio_and_limits_work():
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    assert prepare_plate_crop(image[:400], (0, 0, 800, 400)).shape[:2] == (160, 320)
    assert prepare_plate_crop(image, (0, 0, 800, 130)).shape[1] == 640
    assert prepare_plate_crop(image, (-10, -10, 50, 40)).shape[0] == 160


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
