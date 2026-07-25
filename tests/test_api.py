"""
tests/test_api.py
==================
Basic smoke tests for the FastAPI service. Run with:
    pytest tests/test_api.py -v

Notes:
  - /health should always work, even without a trained model.
  - /predict and /predict/gradcam require models/best_model.pt to exist
    (run `python run.py` or `python src/train.py` first); those tests are
    skipped automatically if no checkpoint is present.
"""

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import app  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"

client = TestClient(app)


def _dummy_image_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="No trained model checkpoint found.")
def test_classes():
    resp = client.get("/classes")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["classes"], list)
    assert len(body["classes"]) == 38


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="No trained model checkpoint found.")
def test_predict():
    files = {"file": ("test.png", _dummy_image_bytes(), "image/png")}
    resp = client.post("/predict", files=files, params={"top_k": 3})
    assert resp.status_code == 200
    predictions = resp.json()["predictions"]
    assert len(predictions) == 3
    for p in predictions:
        assert "class_name" in p
        assert 0.0 <= p["confidence"] <= 1.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="No trained model checkpoint found.")
def test_predict_gradcam():
    files = {"file": ("test.png", _dummy_image_bytes(), "image/png")}
    resp = client.post("/predict/gradcam", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert "predicted_class" in body
    assert "gradcam_image_base64" in body
    assert len(body["gradcam_image_base64"]) > 0


def test_predict_rejects_non_image():
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    resp = client.post("/predict", files=files)
    assert resp.status_code in (400, 503)  # 503 if model isn't loaded yet
