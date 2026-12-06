"""FastAPI inference endpoint."""

from __future__ import annotations

import base64
import io
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from leaflens import __version__
from leaflens.infer import load_checkpoint, missing_weights_message, predict_pil, resolve_checkpoint


class PredictionOut(BaseModel):
    class_label: str
    display_name: str
    confidence: float
    crop_en: str = ""
    disease_en: str = ""
    healthy: bool = False


class SeverityOut(BaseModel):
    severity_pct: float
    band: str
    leaf_area_pct: float
    method: str
    note: str


class PredictOut(BaseModel):
    rejected: bool
    rejection_reasons: list[str]
    message: str
    predictions: list[PredictionOut]
    severity: SeverityOut
    advice_en: dict[str, str]
    advice_ur: dict[str, str]
    gradcam_png_base64: str | None = None
    backbone: str | None = None


class HealthOut(BaseModel):
    status: str
    version: str
    weights_loaded: bool
    detail: str = ""


class ClassList(BaseModel):
    classes: list[str] = Field(default_factory=list)


def create_app(bundle: tuple[torch.nn.Module, dict[str, Any]] | None = None, *, try_load: bool = True) -> FastAPI:
    app = FastAPI(
        title="LeafLens",
        version=__version__,
        description="Plant-leaf disease scores, Grad-CAM, a severity estimate, and bilingual advice.",
    )
    state: dict[str, Any] = {"bundle": bundle, "error": ""}
    if bundle is None and try_load:
        path = resolve_checkpoint()
        if path is None:
            state["error"] = missing_weights_message()
        else:
            try:
                state["bundle"] = load_checkpoint(path)
            except Exception as exc:  # noqa: BLE001 — surface a clear API error
                state["error"] = f"Could not load {path.name}: {exc}"

    @app.get("/health", response_model=HealthOut)
    def health() -> HealthOut:
        loaded = state["bundle"] is not None
        return HealthOut(
            status="ok" if loaded else "weights_missing",
            version=__version__,
            weights_loaded=loaded,
            detail="" if loaded else state["error"],
        )

    @app.get("/classes", response_model=ClassList)
    def classes() -> ClassList:
        from leaflens.classes import CLASSES

        return ClassList(classes=list(CLASSES))

    @app.post("/predict", response_model=PredictOut)
    async def predict(file: UploadFile = File(...)) -> PredictOut:
        if state["bundle"] is None:
            raise HTTPException(status_code=503, detail=state["error"] or missing_weights_message())
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty upload.")
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Upload is not a readable image.") from exc
        model, meta = state["bundle"]
        result = predict_pil(model, meta, image)
        png = base64.b64encode(_png(result)).decode("ascii")
        return PredictOut(
            rejected=result["rejected"],
            rejection_reasons=result["rejection_reasons"],
            message=result["message"],
            predictions=[PredictionOut(**_public_prediction(row)) for row in result["predictions"]],
            severity=SeverityOut(**result["severity"]),
            advice_en=result["advice_en"],
            advice_ur=result["advice_ur"],
            gradcam_png_base64=png,
            backbone=result["checkpoint_backbone"],
        )

    return app


def _public_prediction(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "class_label": row["class_label"],
        "display_name": row["display_name"],
        "confidence": row["confidence"],
        "crop_en": row.get("crop_en", ""),
        "disease_en": row.get("disease_en", ""),
        "healthy": row.get("healthy", False),
    }


def _png(result: dict[str, Any]) -> bytes:
    import io

    buffer = io.BytesIO()
    result["overlay"].save(buffer, format="PNG")
    return buffer.getvalue()


app = create_app()
