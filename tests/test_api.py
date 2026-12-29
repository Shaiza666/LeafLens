import io

import torch
from fastapi.testclient import TestClient
from PIL import Image

from leaflens.api import create_app
from leaflens.classes import CLASSES
from tests.conftest import TinyClassifier


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (48, 48), (20, 130, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_missing_weights_returns_503():
    client = TestClient(create_app(bundle=None, try_load=False))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["weights_loaded"] is False
    response = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 503
    assert "weights" in response.json()["detail"].lower()


def test_predict_with_dummy_model():
    model = TinyClassifier(num_classes=len(CLASSES))
    meta = {
        "backbone": "tiny",
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "image_size": 32,
    }
    client = TestClient(create_app(bundle=(model, meta), try_load=False))
    listed = client.get("/classes")
    assert listed.status_code == 200
    assert len(listed.json()["classes"]) == 38
    response = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    assert body["gradcam_png_base64"]
    assert "severity_pct" in body["severity"]
    assert body["advice_en"]["crop"]
    assert body["advice_ur"]["crop"]
    bad = client.post("/predict", files={"file": ("x.txt", b"not-an-image", "text/plain")})
    assert bad.status_code == 400


def test_low_confidence_or_grey_image_is_flagged():
    torch.manual_seed(1)

    class Flat(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.head = torch.nn.Linear(4, len(CLASSES))
            torch.nn.init.zeros_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)

        def forward(self, batch):
            hidden = self.conv(batch).mean(dim=(2, 3))
            return self.head(hidden)

    meta = {
        "backbone": "flat",
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "image_size": 32,
    }
    client = TestClient(create_app(bundle=(Flat(), meta), try_load=False))
    grey = io.BytesIO()
    Image.new("RGB", (48, 48), (150, 150, 150)).save(grey, format="PNG")
    response = client.post("/predict", files={"file": ("grey.png", grey.getvalue(), "image/png")})
    body = response.json()
    assert body["rejected"] is True
    assert body["rejection_reasons"]


def _has_arabic_script(text: str) -> bool:
    return any("\u0600" <= char <= "\u06ff" for char in text)


def test_urdu_advice_is_returned_as_arabic_script():
    model = TinyClassifier(num_classes=len(CLASSES))
    meta = {"backbone": "tiny", "num_classes": len(CLASSES), "classes": CLASSES, "image_size": 32}
    client = TestClient(create_app(bundle=(model, meta), try_load=False))
    response = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 200
    # Decode the JSON first. Checking an escaped dump ("\\u06..") for Urdu letters
    # never matches, so the check has to run on the parsed strings.
    advice_ur = response.json()["advice_ur"]
    for key in ("crop", "disease", "symptoms", "disclaimer"):
        assert _has_arabic_script(advice_ur[key]), key
    assert not _has_arabic_script(response.json()["advice_en"]["symptoms"])
    assert _has_arabic_script(response.content.decode("utf-8"))


def test_health_reports_lesion_model_flag_and_fitted_threshold():
    model = TinyClassifier(num_classes=len(CLASSES))
    meta = {
        "backbone": "tiny",
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "image_size": 32,
        "temperature": 2.0,
        "reject_threshold": 0.99,
    }
    client = TestClient(create_app(bundle=(model, meta), try_load=False))
    assert client.get("/health").json()["lesion_model_loaded"] is False
    body = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")}).json()
    assert body["temperature"] == 2.0
    assert body["reject_threshold"] == 0.99
    assert "low_confidence" in body["rejection_reasons"]
    assert body["severity"]["method"] == "hsv-color-heuristic"
    assert body["lesion_png_base64"] is None
