import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
def client(app):
    # Bỏ qua lifespan (không cần load model YOLOv8/PaddleOCR thật khi test).
    with TestClient(app) as test_client:
        yield test_client
