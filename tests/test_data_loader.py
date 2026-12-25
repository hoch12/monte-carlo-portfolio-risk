"""Unit tests for data ingestion, validation, caching, and offline fallback."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DEFAULT_TICKERS,
    DataValidationError,
    generate_fallback_prices,
    load_price_data,
    normalize_tickers,
    normalize_weights,
    validate_price_data,
)


def _sample_prices(n_days: int = 80, tickers: tuple[str, ...] = ("SPY", "QQQ")) -> pd.DataFrame:
    dates = pd.bdate_range(start="2024-01-02", periods=n_days)
    rng = np.random.default_rng(7)
    data = {}
    for i, t in enumerate(tickers):
        rets = rng.normal(0.0004, 0.01 + i * 0.005, size=n_days)
        data[t] = 100.0 * np.exp(np.cumsum(rets))
    return pd.DataFrame(data, index=dates)


class TestNormalization:
    def test_normalize_tickers_string_and_dedup(self) -> None:
        result = normalize_tickers("spy, qqq; SPY\ntlt , gld")
        assert result == ["SPY", "QQQ", "TLT", "GLD"]

    def test_normalize_tickers_empty_raises(self) -> None:
        with pytest.raises(DataValidationError):
            normalize_tickers(" , ; ")

    def test_normalize_weights_sums_to_one(self) -> None:
        w = normalize_weights([30, 20, 50])
        assert np.allclose(w, [0.3, 0.2, 0.5])
        assert np.isclose(w.sum(), 1.0)

    def test_normalize_weights_rejects_invalid_inputs(self) -> None:
        with pytest.raises(DataValidationError):
            normalize_weights([-0.1, 1.1])
        with pytest.raises(DataValidationError):
            normalize_weights([0.0, 0.0])
        with pytest.raises(DataValidationError):
            normalize_weights([np.nan, 1.0])


class TestValidation:
    def test_validate_handles_non_positive_and_duplicates(self) -> None:
        df = _sample_prices(60, ("SPY", "TLT"))
        df.iloc[5, 0] = -10.0  # Invalid negative price
        df.iloc[10, 1] = 0.0  # Invalid zero price
        df = pd.concat([df, df.iloc[[3]]])  # Duplicate timestamp

        cleaned, warnings, dropped, missing = validate_price_data(
            df, expected_tickers=["SPY", "TLT"]
        )
        assert len(cleaned) == 60
        assert (cleaned > 0.0).all().all()
        assert missing == []
        assert dropped == 0
        assert any("duplicate" in w.lower() for w in warnings)
        assert any("non-positive" in w.lower() for w in warnings)

    def test_validate_drops_ticker_with_excessive_nans(self) -> None:
        df = _sample_prices(60, ("SPY", "BAD", "TLT"))
        df.iloc[:20, 1] = np.nan  # 33% missing > 20% threshold

        cleaned, warnings, _, missing = validate_price_data(
            df, expected_tickers=["SPY", "BAD", "TLT"], max_missing_fraction=0.20
        )
        assert list(cleaned.columns) == ["SPY", "TLT"]
        assert "BAD" in missing
        assert any("BAD" in w for w in warnings)

    def test_validate_rejects_insufficient_rows(self) -> None:
        df = _sample_prices(10, ("SPY",))
        with pytest.raises(DataValidationError, match="Insufficient aligned price history"):
            validate_price_data(df, min_observations=30)

    def test_validate_strips_timezone_and_aligns_calendar(self) -> None:
        df = _sample_prices(60, ("SPY", "QQQ"))
        df.index = df.index.tz_localize("America/New_York")
        cleaned, _, _, _ = validate_price_data(df)
        assert cleaned.index.tz is None


class TestCachingAndFallback:
    def test_load_price_data_writes_and_reads_cache(self, tmp_path: Path) -> None:
        calls = {"count": 0}
        sample = _sample_prices(80, ("SPY", "QQQ", "TLT"))

        def fake_fetcher(tickers: list[str], start: date, end: date) -> pd.DataFrame:
            calls["count"] += 1
            return sample

        res_live = load_price_data(
            tickers=["SPY", "QQQ", "TLT"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 6, 1),
            cache_dir=tmp_path,
            use_cache=True,
            fetcher=fake_fetcher,
        )
        assert res_live.source == "yfinance"
        assert calls["count"] == 1
        assert res_live.cache_path is not None and res_live.cache_path.exists()

        res_cached = load_price_data(
            tickers=["SPY", "QQQ", "TLT"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 6, 1),
            cache_dir=tmp_path,
            use_cache=True,
            fetcher=fake_fetcher,
        )
        assert res_cached.source == "cache"
        assert calls["count"] == 1  # Did not re-fetch
        assert list(res_cached.prices.columns) == ["SPY", "QQQ", "TLT"]

    def test_load_price_data_falls_back_on_fetch_failure(self, tmp_path: Path) -> None:
        def failing_fetcher(tickers: list[str], start: date, end: date) -> pd.DataFrame:
            raise RuntimeError("Rate limit exceeded")

        res = load_price_data(
            tickers=list(DEFAULT_TICKERS),
            start_date=date(2023, 1, 1),
            end_date=date(2025, 1, 1),
            cache_dir=tmp_path,
            allow_fallback=True,
            fetcher=failing_fetcher,
        )
        assert res.source == "fallback"
        assert list(res.prices.columns) == list(DEFAULT_TICKERS)
        assert (res.prices > 0.0).all().all()
        assert len(res.prices) > 200

    def test_load_price_data_raises_when_fallback_disabled(self, tmp_path: Path) -> None:
        def failing_fetcher(tickers: list[str], start: date, end: date) -> pd.DataFrame:
            raise RuntimeError("Network down")

        with pytest.raises(DataValidationError, match="fallback is disabled"):
            load_price_data(
                tickers=["SPY", "QQQ"],
                start_date=date(2023, 1, 1),
                end_date=date(2024, 1, 1),
                cache_dir=tmp_path,
                allow_fallback=False,
                fetcher=failing_fetcher,
            )

    def test_generate_fallback_prices_reproducible(self) -> None:
        p1 = generate_fallback_prices(DEFAULT_TICKERS, date(2023, 1, 1), date(2024, 1, 1), seed=99)
        p2 = generate_fallback_prices(DEFAULT_TICKERS, date(2023, 1, 1), date(2024, 1, 1), seed=99)
        pd.testing.assert_frame_equal(p1, p2)

    def test_portfolio_presets_are_valid_and_normalized(self) -> None:
        from src.data_loader import PORTFOLIO_PRESETS

        assert len(PORTFOLIO_PRESETS) >= 4
        for name, weight_map in PORTFOLIO_PRESETS.items():
            assert len(weight_map) >= 2, f"Preset {name} needs at least 2 tickers"
            assert np.isclose(sum(weight_map.values()), 1.0, atol=1e-6)
            assert all(w > 0.0 for w in weight_map.values())

    def test_cache_write_leaves_no_tmp_files(self, tmp_path: Path) -> None:
        sample = _sample_prices(60, ("SPY", "TLT"))

        def fake_fetcher(tickers: list[str], start: date, end: date) -> pd.DataFrame:
            return sample

        res = load_price_data(
            tickers=["SPY", "TLT"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 5, 1),
            cache_dir=tmp_path,
            use_cache=True,
            fetcher=fake_fetcher,
        )
        assert res.cache_path is not None and res.cache_path.exists()
        assert list(tmp_path.glob("*.tmp")) == []
