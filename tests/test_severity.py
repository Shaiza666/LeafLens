from PIL import Image

from leaflens.severity import estimate_severity, looks_like_leaf


def test_green_leaf_is_mostly_healthy():
    image = Image.new("RGB", (80, 80), (30, 140, 40))
    stats = estimate_severity(image)
    assert stats["leaf_area_pct"] > 50
    assert stats["severity_pct"] < 15
    assert looks_like_leaf(stats)
    assert stats["method"] == "hsv-color-heuristic"


def test_brown_patch_raises_severity():
    image = Image.new("RGB", (80, 80), (30, 140, 40))
    for x in range(40):
        for y in range(80):
            image.putpixel((x, y), (120, 60, 25))
    stats = estimate_severity(image)
    assert stats["severity_pct"] > 30


def test_grey_card_is_not_a_leaf():
    image = Image.new("RGB", (80, 80), (140, 140, 140))
    stats = estimate_severity(image)
    assert stats["leaf_area_pct"] < 8
    assert looks_like_leaf(stats) is False
