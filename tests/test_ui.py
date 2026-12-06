def test_demo_builds_without_weights():
    from leaflens.ui import build_demo

    demo = build_demo()
    assert demo is not None
