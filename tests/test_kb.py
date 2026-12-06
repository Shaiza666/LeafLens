from leaflens.classes import CLASSES, pretty_label
from leaflens.kb import REQUIRED_FIELDS, disclaimer, get_entry, load_kb


def test_thirty_eight_classes_match_the_knowledge_base():
    assert len(CLASSES) == 38
    assert len(set(CLASSES)) == 38
    card = load_kb()
    assert set(card["classes"]) == set(CLASSES)
    for name, entry in card["classes"].items():
        for field in REQUIRED_FIELDS:
            assert field in entry, name
            if field != "healthy":
                assert isinstance(entry[field], str) and entry[field].strip()
        for field in REQUIRED_FIELDS:
            if field.endswith("_ur"):
                assert any("\u0600" <= char <= "\u06ff" for char in entry[field]), (name, field)
        if name.endswith("healthy") or name.endswith("Healthy"):
            assert entry["healthy"] is True
    assert "extension" in disclaimer("en").lower()
    assert any("\u0600" <= char <= "\u06ff" for char in disclaimer("ur"))
    apple = get_entry("Apple___Apple_scab")
    assert apple is not None
    assert apple["healthy"] is False
    assert "Venturia" in apple["pathogen_en"]
    mites = get_entry("Tomato___Spider_mites Two-spotted_spider_mite")
    assert mites is not None
    assert "mite" in mites["pathogen_en"].lower()
    assert "fungicide" not in mites["treatment_chemical_en"].lower() or "miticide" in mites[
        "treatment_chemical_en"
    ].lower()


def test_pretty_label_keeps_crop_and_disease():
    assert pretty_label("Tomato___Late_blight") == "Tomato · Late blight"
    assert pretty_label("Cherry_(including_sour)___healthy") == "Cherry · healthy"
    assert pretty_label("Pepper,_bell___healthy") == "Bell pepper · healthy"
    assert "healthy" in pretty_label("Apple___healthy")
