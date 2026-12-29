"""Gradio application."""

from __future__ import annotations

from typing import Any

import gradio as gr
from PIL import Image

from leaflens import __version__
from leaflens.infer import (
    load_checkpoint,
    load_lesion_model,
    missing_weights_message,
    predict_pil,
    resolve_checkpoint,
)
from leaflens.paths import project_root
from leaflens.report import build_pdf

CSS = """
.ll-header {
  background: linear-gradient(135deg, #14532d 0%, #3f6212 55%, #a16207 140%);
  color: #f7fee7;
  border-radius: 18px;
  padding: 22px 26px 18px 26px;
  margin-bottom: 8px;
}
.ll-header h1 {
  margin: 0 0 4px 0;
  font-size: 2.1rem;
  letter-spacing: -0.03em;
  color: white;
}
.ll-kicker {
  font-size: 0.95rem;
  opacity: 0.92;
  margin: 0 0 8px 0;
}
.ll-tag {
  margin: 0;
  max-width: 62rem;
  line-height: 1.45;
  color: #ecfccb;
}
.ll-note { font-size: 0.92rem; color: #3f6212; }
"""

THEME = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="lime",
    neutral_hue="stone",
    font=gr.themes.GoogleFont("Source Sans 3"),
).set(
    body_background_fill="#f7fee7",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_radius="14px",
)


def _example_paths() -> list[list[str]]:
    folder = project_root() / "examples"
    if not folder.is_dir():
        return []
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    return [[str(path)] for path in paths]


def _advice_markdown(result: dict[str, Any], language: str) -> str:
    advice = result["advice_ur"] if language == "اردو" else result["advice_en"]
    align = 'dir="rtl"' if language == "اردو" else ""
    headings = {
        "en": {
            "symptoms": "Symptoms",
            "cause": "Cause",
            "treatment_organic": "Organic and cultural steps",
            "treatment_chemical": "Chemical options",
            "prevention": "Prevention",
        },
        "ur": {
            "symptoms": "علامات",
            "cause": "سبب",
            "treatment_organic": "نامیاتی اور زرعی اقدامات",
            "treatment_chemical": "کیمیائی اختیار",
            "prevention": "بچاؤ",
        },
    }["ur" if language == "اردو" else "en"]
    parts = [
        f"<div {align}>",
        f"<h3>{advice['crop']} — {advice['disease']}</h3>",
        f"<p><b>{headings['symptoms']}</b><br>{advice['symptoms']}</p>",
        f"<p><b>{headings['cause']}</b><br>{advice['cause']}</p>",
        f"<p><b>{headings['treatment_organic']}</b><br>{advice['treatment_organic']}</p>",
        f"<p><b>{headings['treatment_chemical']}</b><br>{advice['treatment_chemical']}</p>",
        f"<p><b>{headings['prevention']}</b><br>{advice['prevention']}</p>",
        f"<p><i>{advice['disclaimer']}</i></p>",
        "</div>",
    ]
    return "\n".join(parts)


def _severity_markdown(result: dict[str, Any]) -> str:
    stats = result["severity"]
    if stats.get("method") == "lesion-segmentation":
        return (
            f"**{stats['severity_pct']:.1f}%** of the leaf is marked as lesion ({stats['band']}). "
            f"Lesions cover **{stats['lesion_area_pct']:.1f}%** of the frame and the leaf about "
            f"**{stats['leaf_area_pct']:.1f}%**.\n\n{stats['note']}"
        )
    return (
        f"**{stats['severity_pct']:.1f}%** of leaf-like pixels look unlike healthy green "
        f"({stats['band']}). The leaf covers about **{stats['leaf_area_pct']:.1f}%** of the frame.\n\n"
        f"{stats['note']}"
    )


def build_demo(bundle: tuple[Any, dict] | None = None, lesion_model: Any | None = None) -> gr.Blocks:
    state: dict[str, Any] = {"bundle": bundle, "error": "", "lesion": lesion_model}
    if lesion_model is None and bundle is None:
        try:
            state["lesion"] = load_lesion_model()
        except Exception:  # noqa: BLE001 — severity falls back to the colour rule
            state["lesion"] = None
    if bundle is None:
        path = resolve_checkpoint()
        if path is None:
            state["error"] = missing_weights_message()
        else:
            try:
                state["bundle"] = load_checkpoint(path)
            except Exception as exc:  # noqa: BLE001
                state["error"] = f"Could not load weights: {exc}"

    def run(image: Image.Image | None, language: str):
        if image is None:
            raise gr.Error("Upload a leaf photo or use the webcam.")
        if state["bundle"] is None:
            raise gr.Error(state["error"] or missing_weights_message())
        model, meta = state["bundle"]
        result = predict_pil(model, meta, image, lesion_model=state["lesion"])
        labels = {row["display_name"]: row["confidence"] for row in result["predictions"]}
        banner = result["message"]
        if result["rejected"]:
            gr.Warning(banner)
        return (
            labels,
            result["overlay"],
            result.get("lesion_overlay"),
            _severity_markdown(result),
            _advice_markdown(result, language),
            banner,
            result,
        )

    def refresh_language(language: str, result: dict[str, Any] | None):
        if not result:
            return "Run a photo first."
        return _advice_markdown(result, language)

    def make_report(result: dict[str, Any] | None):
        if not result:
            raise gr.Error("Run a photo before downloading a report.")
        destination = project_root() / "results" / "latest_report.pdf"
        build_pdf(result, destination)
        return str(destination)

    banner = state["error"] or (
        "Upload one leaf. You will get the top three classes, a Grad-CAM heatmap, "
        "a lesion map with a severity estimate, and treatment notes in English or Urdu."
    )
    with gr.Blocks(title="LeafLens", theme=THEME, css=CSS) as demo:
        gr.HTML(
            f"""
            <div class="ll-header">
              <p class="ll-kicker">Plant disease diagnosis · v{__version__}</p>
              <h1>LeafLens</h1>
              <p class="ll-tag">Snap a leaf, get a diagnosis: deep learning plant disease
              detection with heatmaps showing the infected area, a severity estimate,
              and treatment advice in English and Urdu.</p>
            </div>
            """
        )
        gr.Markdown(banner)
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(
                    type="pil",
                    sources=["upload", "webcam"],
                    label="Leaf photo",
                    height=360,
                )
                language = gr.Radio(
                    choices=["English", "اردو"],
                    value="English",
                    label="Advice language",
                )
                run_button = gr.Button("Diagnose", variant="primary")
                report_button = gr.Button("Download PDF report")
                report_file = gr.File(label="PDF report")
            with gr.Column(scale=6):
                status = gr.Textbox(label="Reading", interactive=False)
                scores = gr.Label(label="Top 3", num_top_classes=3)
                with gr.Row():
                    heatmap = gr.Image(label="Grad-CAM overlay", height=260)
                    lesions = gr.Image(label="Lesion map (orange)", height=260)
                severity = gr.Markdown(label="Severity")
                advice = gr.HTML(label="Treatment card")
        diagnosis = gr.State(None)
        examples = _example_paths()
        if examples:
            gr.Examples(examples=examples, inputs=[image], label="Example leaves")
        gr.Markdown(
            "<p class='ll-note'>PlantVillage photos are detached leaves on plain backgrounds. "
            "A high score there does not mean the same score in a field. "
            "The heatmap explains the classifier. The lesion map comes from a separate segmentation "
            "network trained on field photos; its percentage is an estimate. Confirm any treatment "
            "with a local agriculture extension officer.</p>"
        )
        run_button.click(
            run,
            inputs=[image, language],
            outputs=[scores, heatmap, lesions, severity, advice, status, diagnosis],
        )
        language.change(refresh_language, inputs=[language, diagnosis], outputs=[advice])
        report_button.click(make_report, inputs=[diagnosis], outputs=[report_file])
    return demo
