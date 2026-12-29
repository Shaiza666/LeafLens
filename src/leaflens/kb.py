"""Disease knowledge base in English and Urdu."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from leaflens.paths import kb_path

REQUIRED_FIELDS = (
    "crop_en",
    "crop_ur",
    "disease_en",
    "disease_ur",
    "pathogen_en",
    "pathogen_ur",
    "healthy",
    "symptoms_en",
    "symptoms_ur",
    "cause_en",
    "cause_ur",
    "treatment_organic_en",
    "treatment_organic_ur",
    "treatment_chemical_en",
    "treatment_chemical_ur",
    "prevention_en",
    "prevention_ur",
)


@lru_cache(maxsize=1)
def load_kb() -> dict[str, Any]:
    return json.loads(kb_path().read_text(encoding="utf-8"))


def get_entry(class_label: str) -> dict[str, Any] | None:
    return load_kb()["classes"].get(class_label)


def disclaimer(language: str) -> str:
    card = load_kb()
    if language == "ur":
        return card["disclaimer_ur"]
    return card["disclaimer_en"]


def advice_text(class_label: str, language: str) -> str:
    entry = get_entry(class_label)
    if entry is None:
        if language == "ur":
            return "اس کلاس کے لیے مشورہ موجود نہیں۔ مقامی زرعی توسیعی افسر سے رجوع کریں۔"
        return "No advice is stored for this class. Ask a local agriculture extension officer."
    suffix = "ur" if language == "ur" else "en"
    crop = entry[f"crop_{suffix}"]
    disease = entry[f"disease_{suffix}"]
    lines = [
        f"{crop} — {disease}",
        "",
        entry[f"symptoms_{suffix}"],
        "",
        entry[f"cause_{suffix}"],
        "",
        entry[f"treatment_organic_{suffix}"],
        "",
        entry[f"treatment_chemical_{suffix}"],
        "",
        entry[f"prevention_{suffix}"],
        "",
        disclaimer(language),
    ]
    return "\n".join(lines)


def advice_sections(class_label: str, language: str) -> dict[str, str]:
    entry = get_entry(class_label) or {}
    suffix = "ur" if language == "ur" else "en"
    return {
        "crop": entry.get(f"crop_{suffix}", ""),
        "disease": entry.get(f"disease_{suffix}", ""),
        "pathogen": entry.get(f"pathogen_{suffix}", ""),
        "symptoms": entry.get(f"symptoms_{suffix}", ""),
        "cause": entry.get(f"cause_{suffix}", ""),
        "treatment_organic": entry.get(f"treatment_organic_{suffix}", ""),
        "treatment_chemical": entry.get(f"treatment_chemical_{suffix}", ""),
        "prevention": entry.get(f"prevention_{suffix}", ""),
        "disclaimer": disclaimer(language),
    }
