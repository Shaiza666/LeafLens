"""Send real HTTP requests to a running LeafLens API and Gradio app.

    uvicorn leaflens.api:app --port 8000 &
    python app.py &
    python scripts/smoke_test.py --api http://127.0.0.1:8000 --ui http://127.0.0.1:7860

Writes a JSON summary (status codes, top classes, timings) to --output.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _post_file(url: str, name: str, payload: bytes, content_type: str) -> tuple[int, bytes, float]:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read(), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.perf_counter() - started


def check_api(base: str, images: list[Path]) -> dict:
    out: dict = {"base": base, "checks": []}

    def record(name: str, ok: bool, **extra) -> None:
        out["checks"].append({"check": name, "ok": bool(ok), **extra})

    status, body = _get(f"{base}/health")
    health = json.loads(body)
    record("GET /health", status == 200 and health["weights_loaded"], status=status, body=health)
    status, body = _get(f"{base}/classes")
    record("GET /classes", status == 200 and len(json.loads(body)["classes"]) == 38, status=status)
    status, _ = _get(f"{base}/docs")
    record("GET /docs", status == 200, status=status)
    status, body = _get(f"{base}/openapi.json")
    record("GET /openapi.json", status == 200, status=status, paths=sorted(json.loads(body)["paths"]))
    for path in images:
        status, body, seconds = _post_file(f"{base}/predict", path.name, path.read_bytes(), "image/jpeg")
        ok = status == 200
        extra = {"status": status, "seconds": round(seconds, 3)}
        if ok:
            data = json.loads(body)
            urdu = any("\u0600" <= c <= "\u06ff" for c in data["advice_ur"]["symptoms"])
            ok = ok and bool(data["gradcam_png_base64"]) and urdu and len(data["predictions"]) == 3
            extra.update(
                top=data["predictions"][0]["class_label"],
                confidence=round(data["predictions"][0]["confidence"], 4),
                rejected=data["rejected"],
                severity_method=data["severity"]["method"],
                severity_pct=data["severity"]["severity_pct"],
                lesion_png=bool(data.get("lesion_png_base64")),
                urdu_script=urdu,
            )
        record(f"POST /predict {path.name}", ok, **extra)
    status, body, _ = _post_file(f"{base}/predict", "note.txt", b"not an image", "text/plain")
    record("POST /predict non-image -> 400", status == 400, status=status)
    status, body, _ = _post_file(f"{base}/predict", "empty.jpg", b"", "image/jpeg")
    record("POST /predict empty -> 400", status == 400, status=status)
    return out


def check_ui(base: str, image: Path) -> dict:
    out: dict = {"base": base, "checks": []}
    status, _ = _get(base + "/")
    out["checks"].append({"check": "GET / (Gradio page)", "ok": status == 200, "status": status})
    from gradio_client import Client, handle_file

    client = Client(base + "/", verbose=False)
    started = time.perf_counter()
    result = client.predict(handle_file(str(image)), "English", api_name="/run")
    seconds = time.perf_counter() - started
    label = result[0]
    out["checks"].append(
        {
            "check": "Gradio Diagnose (/run) with an example leaf",
            "ok": bool(label) and result[1] is not None,
            "top": label.get("label") if isinstance(label, dict) else str(label)[:80],
            "lesion_map_returned": result[2] is not None,
            "seconds": round(seconds, 3),
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=None)
    parser.add_argument("--ui", default=None)
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    images = [Path(p) for p in args.images] if args.images else sorted((ROOT / "examples").glob("*.jpg"))
    report: dict = {}
    if args.api:
        report["api"] = check_api(args.api.rstrip("/"), images)
    if args.ui:
        report["ui"] = check_ui(args.ui.rstrip("/"), images[0])
    checks = [c for part in report.values() for c in part["checks"]]
    report["passed"] = sum(c["ok"] for c in checks)
    report["total"] = len(checks)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    if report["passed"] != report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
