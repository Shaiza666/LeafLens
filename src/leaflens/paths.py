"""Locate the repository root whether the code is run from a checkout or Docker."""

from __future__ import annotations

import os
from pathlib import Path

_MARKERS = ("pyproject.toml", "src")


def project_root() -> Path:
    env = os.environ.get("LEAFLENS_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for candidate in [Path.cwd(), *here.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "leaflens").is_dir():
            return candidate
    return Path.cwd()


def kb_path() -> Path:
    packaged = Path(__file__).resolve().parent / "knowledge" / "diseases.json"
    if packaged.is_file():
        return packaged
    return project_root() / "src" / "leaflens" / "knowledge" / "diseases.json"
