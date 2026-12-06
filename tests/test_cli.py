import pytest

from leaflens.cli import main


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_predict_without_weights(tmp_path):
    image = tmp_path / "x.png"
    from PIL import Image

    Image.new("RGB", (8, 8), (0, 100, 0)).save(image)
    with pytest.raises(SystemExit):
        main(["predict", "--image", str(image), "--checkpoint", str(tmp_path / "missing.pt")])
