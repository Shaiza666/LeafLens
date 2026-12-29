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


def _cmd_prepare(args: argparse.Namespace) -> None:
    from leaflens.prepare import prepare_healthy_negatives, prepare_plantdoc, prepare_plantseg

    if args.dataset in ("plantdoc", "all"):
        print(f"plantdoc -> {prepare_plantdoc()}", flush=True)
    if args.dataset in ("plantseg", "all"):
        print(f"plantseg -> {prepare_plantseg()}", flush=True)
    if args.dataset in ("negatives", "all"):
        print(f"healthy negatives -> {prepare_healthy_negatives()}", flush=True)


def _cmd_field_train(args: argparse.Namespace) -> None:
    from leaflens.field_train import run_field_experiment

    run_field_experiment(args.config)


def _cmd_field_score(args: argparse.Namespace) -> None:
    from leaflens.field_train import score_existing_checkpoint

    print(json.dumps(score_existing_checkpoint(args.checkpoint, args.config, args.output)["scores"], indent=2))


def _cmd_train_lesion(args: argparse.Namespace) -> None:
    from leaflens.lesion import train_segmenter

    metrics = train_segmenter(
        encoder=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_limit=args.train_limit,
        threads=args.threads,
        checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        init_checkpoint=args.init_checkpoint,
        healthy_negatives=args.healthy_negatives,
        train_seed=args.train_seed,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
    )
    print(json.dumps(metrics["test"], indent=2))


def _cmd_lesion_baseline(args: argparse.Namespace) -> None:
    from leaflens.lesion import hsv_baseline_on_plantseg, load_plantseg_index

    rows, folder = load_plantseg_index()
    test = [row for row in rows if row["split"] == "test"]
    payload = {
        "method": "hsv-color-heuristic (affected = leaf-like pixels outside the green band)",
        "split": "PlantSeg test",
        "test": hsv_baseline_on_plantseg(test, folder),
    }
    destination = project_root() / "results" / "lesion" / "hsv_baseline.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _cmd_reliability(args: argparse.Namespace) -> None:
    from leaflens.reliability import run_reliability

    payload = run_reliability(args.deploy, args.baseline)
    for name, exp in payload["experiments"].items():
        cal = exp["calibration"]["both_tests"]
        print(f"{name}: T={exp['temperature']:.3f} ECE {cal['ece_before']:.4f} -> {cal['ece_after']:.4f}")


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

    prepare = sub.add_parser("prepare-data", help="Cache resized PlantDoc and PlantSeg copies")
    prepare.add_argument("--dataset", default="all", choices=["plantdoc", "plantseg", "negatives", "all"])
    prepare.set_defaults(func=_cmd_prepare)

    ftrain = sub.add_parser("field-train", help="Train on PlantVillage and/or PlantDoc and score both test sets")
    ftrain.add_argument("--config", required=True)
    ftrain.set_defaults(func=_cmd_field_train)

    fscore = sub.add_parser("field-score", help="Score a saved checkpoint on both test sets and save logits")
    fscore.add_argument("--checkpoint", required=True)
    fscore.add_argument("--config", required=True)
    fscore.add_argument("--output", required=True)
    fscore.set_defaults(func=_cmd_field_score)

    lesion = sub.add_parser("train-lesion", help="Train the PlantSeg lesion U-Net")
    lesion.add_argument("--encoder", default="mobilenetv3_large_100")
    lesion.add_argument("--epochs", type=int, default=5)
    lesion.add_argument("--batch-size", type=int, default=12)
    lesion.add_argument("--train-limit", type=int, default=None)
    lesion.add_argument("--threads", type=int, default=4)
    lesion.add_argument("--checkpoint", default="models/lesion_unet.pt")
    lesion.add_argument("--out-dir", default="results/lesion")
    lesion.add_argument("--init-checkpoint", default=None)
    lesion.add_argument("--healthy-negatives", action="store_true")
    lesion.add_argument("--train-seed", type=int, default=None)
    lesion.add_argument("--lr", type=float, default=1e-3)
    lesion.add_argument("--encoder-lr", type=float, default=3e-4)
    lesion.set_defaults(func=_cmd_train_lesion)

    lbase = sub.add_parser("lesion-baseline", help="Score the old HSV rule against PlantSeg test masks")
    lbase.set_defaults(func=_cmd_lesion_baseline)

    rel = sub.add_parser("reliability", help="Temperature scaling, ECE, and rejection thresholds")
    rel.add_argument("--deploy", required=True, help="Experiment folder under results/field")
    rel.add_argument("--baseline", default="baseline_frozen_b0")
    rel.set_defaults(func=_cmd_reliability)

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
