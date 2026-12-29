from leaflens.export import export_onnx, measure_onnx_latency
from tests.conftest import TinyClassifier


def test_onnx_export_and_latency(tmp_path):
    model = TinyClassifier(num_classes=5)
    path = tmp_path / "tiny.onnx"
    export_onnx(model, path, image_size=16, opset=17)
    assert path.is_file() and path.stat().st_size > 0
    stats = measure_onnx_latency(path, 16, warmup=1, repeats=2)
    assert stats["mean_ms"] >= 0
    assert stats["provider"] == "CPUExecutionProvider"
