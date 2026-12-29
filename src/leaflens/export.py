"""ONNX export and CPU latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def export_onnx(model: nn.Module, path: str | Path, image_size: int, opset: int = 17) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    export_kwargs = {
        "opset_version": opset,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
    }
    try:
        torch.onnx.export(model, dummy, str(destination), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(destination), **export_kwargs)
    return destination


def measure_onnx_latency(
    path: str | Path,
    image_size: int,
    *,
    warmup: int = 10,
    repeats: int = 40,
) -> dict[str, float | int | str]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {input_name: dummy})
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        session.run(None, {input_name: dummy})
        samples.append((time.perf_counter() - started) * 1000.0)
    array = np.asarray(samples)
    return {
        "provider": "CPUExecutionProvider",
        "batch": 1,
        "image_size": image_size,
        "warmup": warmup,
        "repeats": repeats,
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
    }


def measure_torch_latency(
    model: nn.Module,
    image_size: int,
    *,
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, float | int | str]:
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(dummy)
            samples.append((time.perf_counter() - started) * 1000.0)
    array = np.asarray(samples)
    return {
        "provider": "pytorch-cpu",
        "batch": 1,
        "image_size": image_size,
        "warmup": warmup,
        "repeats": repeats,
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
    }


def write_latency(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
