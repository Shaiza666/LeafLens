"""Command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from leaflens.paths import project_root


def _cmd_train(args: argparse.Namespace) -> None:
    from leaflens.engine import run_training

    metrics = run_training(args.config)
    print(json.dumps({key: metrics[key] for key in ("backbone", "accuracy", "macro_f1", "n_test")}))


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from leaflens.engine import run_evaluation

    print(json.dumps(run_evaluation(args.checkpoint, args.config, args.split), indent=2))


def _cmd_predict(args: argparse.Namespace) -> None:
    from PIL import Image

    from leaflens.infer import load_checkpoint, predict_pil, resolve_checkpoint

    path = resolve_checkpoint(args.checkpoint)
    if path is None:
        raise SystemExit("No checkpoint found. Train a model or pass --checkpoint.")
    model, meta = load_checkpoint(path)
    result = predict_pil(model, meta, Image.open(args.image))
    payload = {
        "checkpoint": str(path),
        "rejected": result["rejected"],
        "rejection_reasons": result["rejection_reasons"],
        "message": result["message"],
        "predictions": result["predictions"],
        "severity": result["severity"],
    }
    text = json.dumps(payload, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        result["overlay"].save(out.with_suffix(".png"))
    print(text)


def _cmd_export(args: argparse.Namespace) -> None:
    from leaflens.export import (
        export_onnx,
        measure_onnx_latency,
        measure_torch_latency,
        write_latency,
    )
    from leaflens.infer import load_checkpoint

    model, meta = load_checkpoint(args.checkpoint)
    destination = Path(args.output)
    export_onnx(model, destination, int(meta["image_size"]), opset=args.opset)
    onnx_stats = measure_onnx_latency(destination, int(meta["image_size"]))
    torch_stats = measure_torch_latency(model, int(meta["image_size"]))
    payload = {"onnx": str(destination), "onnx_cpu": onnx_stats, "pytorch_cpu": torch_stats}
    latency_path = project_root() / "results" / "latency.json"
    latency_path.parent.mkdir(parents=True, exist_ok=True)
    write_latency(latency_path, payload)
    print(json.dumps(payload, indent=2))


def _cmd_download(args: argparse.Namespace) -> None:
    from leaflens.data import load_plantvillage

    dataset = load_plantvillage(revision=args.revision)
    print(f"rows={len(dataset)} revision={args.revision}")


def _cmd_field(args: argparse.Namespace) -> None:
    from leaflens.field_eval import evaluate_plantdoc

    payload = evaluate_plantdoc(args.checkpoint, revision=args.revision)
    print(json.dumps({key: payload[key] for key in ("status", "n_scored", "accuracy", "macro_f1")}, indent=2))


def _cmd_app(args: argparse.Namespace) -> None:
    from leaflens.ui import build_demo

    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port)


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("leaflens.api:app", host=args.host, port=args.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="leaflens", description="LeafLens plant disease tools")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a backbone on the fixed leaf-grouped subset")
    train.add_argument("--config", required=True)
    train.set_defaults(func=_cmd_train)

    evaluate = sub.add_parser("evaluate", help="Score a checkpoint on a manifest split")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--split", default="test", choices=["train", "val", "test"])
    evaluate.set_defaults(func=_cmd_evaluate)

    predict = sub.add_parser("predict", help="Score one image")
    predict.add_argument("--image", required=True)
    predict.add_argument("--checkpoint", default=None)
    predict.add_argument("--output", default=None)
    predict.set_defaults(func=_cmd_predict)

    export = sub.add_parser("export", help="Export ONNX and measure CPU latency")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--opset", type=int, default=17)
    export.set_defaults(func=_cmd_export)

    download = sub.add_parser("download-data", help="Download the PlantVillage mirror into the HF cache")
    download.add_argument("--revision", default="v0.1.0")
    download.set_defaults(func=_cmd_download)

    field = sub.add_parser("field-eval", help="Score the PlantDoc test split with a hand-made label map")
    field.add_argument("--checkpoint", required=True)
    field.add_argument("--revision", default="v0.1.0")
    field.set_defaults(func=_cmd_field)

    app = sub.add_parser("app", help="Launch the Gradio app")
    app.add_argument("--host", default="0.0.0.0")
    app.add_argument("--port", type=int, default=7860)
    app.set_defaults(func=_cmd_app)

    serve = sub.add_parser("serve", help="Launch the FastAPI server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
