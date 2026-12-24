"""Headless Streamlit AppTest smoke checks complementing browser UI scenarios."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_without_exceptions() -> None:
    """Verify initial render succeeds with KPI cards, tabs, and zero exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 2
    assert len(at.table) >= 1


def test_app_student_t_and_stress_toggle() -> None:
    """Verify switching to Student-t and enabling stress testing executes cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Switch distribution radio to Multivariate Student-t
    dist_radios = [r for r in at.radio if r.label == "Return Distribution Model"]
    assert len(dist_radios) == 1
    dist_radios[0].set_value("Multivariate Student-t")

    # Enable stress scenario toggle
    stress_toggles = [t for t in at.toggle if t.label == "Enable Stress Scenario"]
    assert len(stress_toggles) == 1
    stress_toggles[0].set_value(True)

    at.run()
    assert not at.exception
    # Confirm active stress status pill rendered
    rendered_html = " ".join(m.value for m in at.markdown)
    assert "STRESS ACTIVE:" in rendered_html
