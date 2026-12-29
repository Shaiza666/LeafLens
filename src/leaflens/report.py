"""One-page PDF diagnosis report in English, with an Urdu section."""

from __future__ import annotations

from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from fpdf import FPDF
from PIL import Image

from leaflens.paths import project_root


def _font_path(name: str) -> Path | None:
    path = project_root() / "assets" / "fonts" / name
    if path.is_file():
        return path
    return None


def _shape_urdu(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def _write_wrapped(pdf: FPDF, text: str, height: float = 5.5) -> None:
    pdf.multi_cell(0, height, text, new_x="LMARGIN", new_y="NEXT")


def build_pdf(result: dict, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    latin = _font_path("NotoSans-Regular.ttf")
    naskh = _font_path("NotoNaskhArabic-Regular.ttf")
    if latin is None:
        raise FileNotFoundError("assets/fonts/NotoSans-Regular.ttf is required for the PDF report.")
    pdf.add_font("Noto", "", str(latin))
    if naskh is not None:
        pdf.add_font("Naskh", "", str(naskh))

    pdf.set_font("Noto", size=18)
    pdf.set_text_color(20, 83, 45)
    _write_wrapped(pdf, "LeafLens diagnosis report", height=9)
    pdf.set_font("Noto", size=10)
    pdf.set_text_color(60, 60, 60)
    _write_wrapped(pdf, result["message"])
    pdf.ln(1)

    if result.get("rejected"):
        pdf.set_text_color(153, 60, 10)
        _write_wrapped(pdf, "This result was flagged: " + ", ".join(result["rejection_reasons"]))
        pdf.set_text_color(60, 60, 60)

    pdf.set_font("Noto", size=13)
    pdf.set_text_color(20, 83, 45)
    _write_wrapped(pdf, "Top predictions", height=7)
    pdf.set_font("Noto", size=11)
    pdf.set_text_color(20, 20, 20)
    for row in result["predictions"]:
        _write_wrapped(pdf, f"{row['display_name']}  —  {row['confidence'] * 100:.1f}%")

    severity = result["severity"]
    pdf.ln(1)
    pdf.set_font("Noto", size=13)
    pdf.set_text_color(20, 83, 45)
    _write_wrapped(pdf, "Severity estimate", height=7)
    pdf.set_font("Noto", size=11)
    pdf.set_text_color(20, 20, 20)
    if severity.get("method") == "lesion-segmentation":
        line = (
            f"{severity['severity_pct']:.1f}% of the leaf is marked as lesion ({severity['band']}). "
            f"Leaf covers about {severity['leaf_area_pct']:.1f}% of the frame."
        )
    else:
        line = (
            f"{severity['severity_pct']:.1f}% of leaf-like pixels ({severity['band']}). "
            f"Leaf covers about {severity['leaf_area_pct']:.1f}% of the frame."
        )
    _write_wrapped(pdf, line)
    _write_wrapped(pdf, severity["note"])

    advice = result["advice_en"]
    pdf.ln(1)
    pdf.set_font("Noto", size=13)
    pdf.set_text_color(20, 83, 45)
    title = f"{advice['crop']} — {advice['disease']}" if advice["crop"] else "Advice"
    _write_wrapped(pdf, title, height=7)
    pdf.set_font("Noto", size=11)
    pdf.set_text_color(20, 20, 20)
    for heading, key in (
        ("Symptoms", "symptoms"),
        ("Cause", "cause"),
        ("Organic and cultural steps", "treatment_organic"),
        ("Chemical options", "treatment_chemical"),
        ("Prevention", "prevention"),
    ):
        pdf.set_font("Noto", size=11)
        _write_wrapped(pdf, heading)
        pdf.set_font("Noto", size=10)
        _write_wrapped(pdf, advice[key])
        pdf.ln(0.5)
    pdf.set_font("Noto", size=9)
    _write_wrapped(pdf, advice["disclaimer"])

    if naskh is not None:
        urdu = result["advice_ur"]
        pdf.ln(2)
        pdf.set_font("Naskh", size=13)
        pdf.set_text_color(20, 83, 45)
        heading_ur = _shape_urdu(f"{urdu['crop']} — {urdu['disease']}")
        pdf.multi_cell(0, 8, heading_ur, align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Naskh", size=11)
        pdf.set_text_color(20, 20, 20)
        for key in ("symptoms", "cause", "treatment_organic", "treatment_chemical", "prevention"):
            pdf.multi_cell(0, 6.5, _shape_urdu(urdu[key]), align="R", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.4)
        pdf.set_font("Naskh", size=9)
        pdf.multi_cell(0, 6, _shape_urdu(urdu["disclaimer"]), align="R", new_x="LMARGIN", new_y="NEXT")

    overlay: Image.Image | None = result.get("overlay")
    if overlay is not None:
        thumb = destination.with_suffix(".thumb.png")
        overlay.convert("RGB").resize((480, 360)).save(thumb, format="PNG")
        pdf.add_page()
        pdf.set_font("Noto", size=13)
        pdf.set_text_color(20, 83, 45)
        _write_wrapped(pdf, "Grad-CAM overlay", height=7)
        pdf.set_font("Noto", size=10)
        pdf.set_text_color(60, 60, 60)
        _write_wrapped(
            pdf,
            "Brighter red marks regions that most influenced the top class. "
            "This is an explanation of the model, not a lesion outline.",
        )
        pdf.image(str(thumb), w=160)
        thumb.unlink(missing_ok=True)

    pdf.output(str(destination))
    return destination
