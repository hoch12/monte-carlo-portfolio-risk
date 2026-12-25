"""Headless Streamlit AppTest smoke checks complementing browser UI scenarios."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_all_six_tabs_without_exceptions() -> None:
    """Verify initial render succeeds with all 6 tabs, tables, and zero exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
    assert len(at.dataframe) >= 4
    assert len(at.table) >= 1


def test_app_advanced_controls_and_stress_toggle() -> None:
    """Verify Student-t, Ledoit-Wolf, daily rebalance, and stress toggle run cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception

    dist_radios = [r for r in at.radio if r.label == "Return Distribution Model"]
    dist_radios[0].set_value("Multivariate Student-t")

    rebal_radios = [r for r in at.radio if r.label == "Portfolio Rebalancing"]
    rebal_radios[0].set_value("Daily Rebalanced")

    cov_selects = [s for s in at.selectbox if s.label == "Covariance Estimator"]
    cov_selects[0].set_value("Ledoit-Wolf Shrinkage")

    stress_toggles = [t for t in at.toggle if t.label == "Enable Stress Scenario"]
    stress_toggles[0].set_value(True)

    at.run()
    assert not at.exception
    rendered_html = " ".join(m.value for m in at.markdown)
    assert "STRESS ACTIVE:" in rendered_html
    assert "LEDOIT-WOLF SHRINKAGE:" in rendered_html
