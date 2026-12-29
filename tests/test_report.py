from PIL import Image

from leaflens.kb import advice_sections
from leaflens.report import build_pdf


def test_pdf_starts_with_header(tmp_path):
    result = {
        "message": "Top class from the model.",
        "rejected": False,
        "rejection_reasons": [],
        "predictions": [
            {"display_name": "Tomato · healthy", "confidence": 0.91},
        ],
        "severity": {
            "severity_pct": 4.0,
            "band": "little visible change",
            "leaf_area_pct": 80.0,
            "note": "A colour heuristic.",
        },
        "advice_en": advice_sections("Tomato___healthy", "en"),
        "advice_ur": advice_sections("Tomato___healthy", "ur"),
        "overlay": Image.new("RGB", (40, 30), (10, 120, 30)),
    }
    path = build_pdf(result, tmp_path / "report.pdf")
    blob = path.read_bytes()
    assert blob.startswith(b"%PDF")
    assert len(blob) > 1000
