"""Historical market data ingestion, validation, caching, and offline fallback."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_TICKERS: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD", "NVDA")
DEFAULT_WEIGHTS: dict[str, float] = {
    "SPY": 0.30,
    "QQQ": 0.25,
    "TLT": 0.20,
    "GLD": 0.10,
    "NVDA": 0.15,
}
PORTFOLIO_PRESETS: dict[str, dict[str, float]] = {
    "Default Growth & Hedge": dict(DEFAULT_WEIGHTS),
    "Classic 60/40": {"SPY": 0.60, "TLT": 0.40},
    "All-Weather Parity": {
        "SPY": 0.30,
        "TLT": 0.40,
        "IEF": 0.15,
        "GLD": 0.08,
        "DBC": 0.07,
    },
    "AI & Tech Concentration": {
        "NVDA": 0.25,
        "MSFT": 0.25,
        "AAPL": 0.20,
        "QQQ": 0.20,
        "TLT": 0.10,
    },
    "Defensive Income": {
        "SPY": 0.25,
        "BND": 0.35,
        "IEF": 0.20,
        "GLD": 0.10,
        "JPM": 0.10,
    },
}
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
MIN_REQUIRED_OBSERVATIONS = 30
TRADING_DAYS_PER_YEAR = 252

PriceFetcher = Callable[[list[str], date, date], pd.DataFrame]


class DataValidationError(ValueError):
    """Raised when fetched or cached price data fails validation checks."""


@dataclass(frozen=True)
class DataLoadResult:
    """Container for validated price data and ingestion provenance metadata."""

    prices: pd.DataFrame
    source: str  # "yfinance" | "cache" | "fallback"
    warnings: list[str] = field(default_factory=list)
    cache_path: Path | None = None
    missing_tickers: list[str] = field(default_factory=list)
    dropped_rows: int = 0


def normalize_tickers(tickers: Sequence[str] | str) -> list[str]:
    """Parse, uppercase, strip, and deduplicate ticker symbols preserving order."""
    if isinstance(tickers, str):
        raw_items = tickers.replace(";", ",").replace("\n", ",").split(",")
    else:
        raw_items = list(tickers)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        symbol = item.strip().upper()
        if not symbol:
            continue
        if symbol not in seen:
            normalized.append(symbol)
            seen.add(symbol)

    if not normalized:
        raise DataValidationError("At least one valid ticker symbol must be provided.")
    return normalized


def normalize_weights(weights: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate non-negative portfolio weights and normalize them to sum to 1.0."""
    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise DataValidationError("Portfolio weights must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise DataValidationError("Portfolio weights must be finite numbers.")
    if np.any(arr < 0.0):
        raise DataValidationError("Portfolio weights must be non-negative.")

    total = float(arr.sum())
    if total <= 0.0:
        raise DataValidationError("Sum of portfolio weights must be strictly positive.")
    return arr / total


def validate_price_data(
    prices: pd.DataFrame,
    expected_tickers: Sequence[str] | None = None,
    max_missing_fraction: float = 0.20,
    max_ffill_gap: int = 5,
    min_observations: int = MIN_REQUIRED_OBSERVATIONS,
) -> tuple[pd.DataFrame, list[str], int, list[str]]:
    """Validate and clean a historical adjusted close price matrix.

    Returns:
        Tuple of (cleaned_prices, warnings, dropped_rows, missing_tickers).
    """
    if prices is None or prices.empty:
        raise DataValidationError("Price dataset is empty.")

    warnings: list[str] = []
    df = prices.copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as exc:
            raise DataValidationError("Price index must be convertible to DatetimeIndex.") from exc

    # Strip timezone information for consistent cross-source calendar alignment.
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df = df.sort_index()
    duplicate_count = int(df.index.duplicated(keep="last").sum())
    if duplicate_count > 0:
        df = df[~df.index.duplicated(keep="last")]
        warnings.append(f"Removed {duplicate_count} duplicate date rows.")

    df.columns = [str(col).strip().upper() for col in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    df = df.apply(pd.to_numeric, errors="coerce")

    missing_tickers: list[str] = []
    if expected_tickers is not None:
        expected = normalize_tickers(expected_tickers)
        for ticker in expected:
            if ticker not in df.columns:
                missing_tickers.append(ticker)
        present = [t for t in expected if t in df.columns]
        if not present:
            raise DataValidationError(
                f"None of the requested tickers were found: {', '.join(expected)}."
            )
        df = df[present]

    # Non-positive prices are invalid for log-return calculations.
    non_positive_mask = df <= 0.0
    non_positive_count = int(non_positive_mask.sum().sum())
    if non_positive_count > 0:
        df = df.mask(non_positive_mask, np.nan)
        warnings.append(
            f"Replaced {non_positive_count} non-positive price values with NaN before alignment."
        )

    # Drop series that are completely empty or exceed the missing-value threshold.
    valid_cols: list[str] = []
    for col in df.columns:
        missing_fraction = float(df[col].isna().mean())
        if missing_fraction >= 1.0 or missing_fraction > max_missing_fraction:
            missing_tickers.append(col)
            warnings.append(
                f"Dropped ticker {col}: {missing_fraction * 100:.1f}% missing prices "
                f"(threshold: {max_missing_fraction * 100:.0f}%)."
            )
        else:
            valid_cols.append(col)

    if not valid_cols:
        raise DataValidationError(
            "No tickers remained after removing series with excessive missing values."
        )
    df = df[valid_cols]

    # Forward-fill short calendar/holiday gaps, then align trading calendars strictly.
    if df.isna().any().any():
        df = df.ffill(limit=max_ffill_gap)

    before_drop = len(df)
    df = df.dropna(how="any")
    dropped_rows = before_drop - len(df)
    if dropped_rows > 0:
        warnings.append(
            f"Dropped {dropped_rows} rows during trading-calendar alignment "
            f"({len(df)} aligned observations retained)."
        )

    if len(df) < min_observations:
        raise DataValidationError(
            f"Insufficient aligned price history: {len(df)} rows "
            f"(minimum required: {min_observations})."
        )

    # Deduplicate missing_tickers while preserving order.
    deduped_missing = list(dict.fromkeys(missing_tickers))
    if deduped_missing:
        warnings.append(f"Unavailable tickers excluded: {', '.join(deduped_missing)}.")

    df.index.name = "Date"
    return df.astype(float), warnings, dropped_rows, deduped_missing


def _build_cache_key(tickers: Sequence[str], start_date: date, end_date: date) -> str:
    """Create a deterministic cache filename key."""
    sorted_tickers = ",".join(sorted(normalize_tickers(tickers)))
    payload = f"{sorted_tickers}|{start_date.isoformat()}|{end_date.isoformat()}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"prices_{digest}"


def _parquet_available() -> bool:
    """Return True if a Parquet engine (pyarrow or fastparquet) is installed."""
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401

            return True
        except ImportError:
            return False


def _save_to_cache(prices: pd.DataFrame, cache_dir: Path, cache_key: str) -> Path:
    """Persist validated prices atomically to local Parquet (preferred) or CSV cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if _parquet_available():
        path = cache_dir / f"{cache_key}.parquet"
        tmp_path = cache_dir / f"{cache_key}.parquet.tmp"
        prices.to_parquet(tmp_path)
        tmp_path.replace(path)
        return path

    path = cache_dir / f"{cache_key}.csv"
    tmp_path = cache_dir / f"{cache_key}.csv.tmp"
    prices.to_csv(tmp_path, index=True)
    tmp_path.replace(path)
    return path


def _load_from_cache(
    cache_dir: Path, cache_key: str, max_age_hours: float
) -> tuple[pd.DataFrame, Path] | None:
    """Load fresh cached price data if available and younger than max_age_hours."""
    candidates = [cache_dir / f"{cache_key}.parquet", cache_dir / f"{cache_key}.csv"]
    now = time.time()
    max_age_seconds = max_age_hours * 3600.0

    for path in candidates:
        if not path.exists():
            continue
        age_seconds = now - path.stat().st_mtime
        if max_age_hours >= 0 and age_seconds > max_age_seconds:
            continue
        try:
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
            return df, path
        except Exception as exc:
            logger.warning("Failed to read cache file %s: %s", path, exc)
    return None


def _default_yfinance_fetcher(
    tickers: list[str], start_date: date, end_date: date
) -> pd.DataFrame:
    """Download adjusted close prices using yfinance."""
    import yfinance as yf

    # yfinance end parameter is exclusive, so add 1 day to include end_date.
    raw = yf.download(
        tickers=tickers,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise DataValidationError("yfinance returned an empty response.")

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = set(raw.columns.get_level_values(0))
        if "Close" in level_0:
            prices = raw["Close"].copy()
        elif "Adj Close" in level_0:
            prices = raw["Adj Close"].copy()
        else:
            raise DataValidationError(
                f"Expected 'Close' or 'Adj Close' column in yfinance data, got {sorted(level_0)}."
            )
    else:
        col_name = "Close" if "Close" in raw.columns else "Adj Close"
        if col_name not in raw.columns:
            raise DataValidationError("Could not locate Close prices in yfinance response.")
        single_ticker = tickers[0]
        prices = raw[[col_name]].rename(columns={col_name: single_ticker})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    return prices


def generate_fallback_prices(
    tickers: Sequence[str],
    start_date: date,
    end_date: date,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic correlated synthetic price series for offline fallback.

    Default profiles approximate annualized return, volatility, and correlation
    characteristics of major ETFs and equities (SPY, QQQ, TLT, GLD, NVDA).
    """
    clean_tickers = normalize_tickers(tickers)
    dates = pd.bdate_range(start=start_date, end=end_date)
    if len(dates) < MIN_REQUIRED_OBSERVATIONS:
        dates = pd.bdate_range(end=end_date, periods=MIN_REQUIRED_OBSERVATIONS * 4)

    # Calibrated asset profiles: (initial_price, annualized_mu, annualized_vol, asset_group)
    profiles: dict[str, tuple[float, float, float, str]] = {
        "SPY": (420.0, 0.11, 0.16, "equity"),
        "VOO": (390.0, 0.11, 0.16, "equity"),
        "IVV": (420.0, 0.11, 0.16, "equity"),
        "QQQ": (350.0, 0.15, 0.22, "tech"),
        "TLT": (98.0, 0.035, 0.15, "bond"),
        "IEF": (96.0, 0.032, 0.08, "bond"),
        "BND": (74.0, 0.030, 0.06, "bond"),
        "GLD": (185.0, 0.075, 0.15, "gold"),
        "IAU": (38.0, 0.075, 0.15, "gold"),
        "NVDA": (45.0, 0.34, 0.48, "semi"),
        "AAPL": (170.0, 0.18, 0.26, "tech"),
        "MSFT": (330.0, 0.19, 0.24, "tech"),
        "AMZN": (135.0, 0.20, 0.31, "tech"),
        "META": (290.0, 0.22, 0.36, "tech"),
        "GOOGL": (130.0, 0.17, 0.27, "tech"),
        "TSLA": (210.0, 0.22, 0.52, "semi"),
        "AMD": (110.0, 0.23, 0.46, "semi"),
        "JPM": (150.0, 0.13, 0.22, "equity"),
        "BRK-B": (340.0, 0.12, 0.16, "equity"),
    }

    group_corr: dict[tuple[str, str], float] = {
        ("equity", "equity"): 0.88,
        ("equity", "tech"): 0.86,
        ("equity", "semi"): 0.65,
        ("equity", "bond"): -0.25,
        ("equity", "gold"): 0.08,
        ("tech", "tech"): 0.84,
        ("tech", "semi"): 0.76,
        ("tech", "bond"): -0.20,
        ("tech", "gold"): 0.05,
        ("semi", "semi"): 0.78,
        ("semi", "bond"): -0.18,
        ("semi", "gold"): 0.02,
        ("bond", "bond"): 0.85,
        ("bond", "gold"): 0.28,
        ("gold", "gold"): 0.95,
    }

    n_assets = len(clean_tickers)
    rng = np.random.default_rng(seed)

    initial_prices = np.empty(n_assets, dtype=float)
    annual_mu = np.empty(n_assets, dtype=float)
    annual_vol = np.empty(n_assets, dtype=float)
    groups: list[str] = []

    for i, ticker in enumerate(clean_tickers):
        if ticker in profiles:
            p0, mu, vol, grp = profiles[ticker]
        else:
            # Deterministic ticker-derived profile for unknown symbols.
            ticker_hash = int(hashlib.md5(ticker.encode("utf-8")).hexdigest()[:8], 16)
            p0 = 50.0 + (ticker_hash % 300)
            mu = 0.06 + ((ticker_hash >> 8) % 14) * 0.01
            vol = 0.16 + ((ticker_hash >> 16) % 24) * 0.01
            grp = "equity"
        initial_prices[i] = p0
        annual_mu[i] = mu
        annual_vol[i] = vol
        groups.append(grp)

    corr = np.eye(n_assets, dtype=float)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            pair = (groups[i], groups[j])
            rev_pair = (groups[j], groups[i])
            rho = group_corr.get(pair, group_corr.get(rev_pair, 0.35))
            corr[i, j] = rho
            corr[j, i] = rho

    # Ensure positive semi-definiteness before decomposition.
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-6)
    corr_psd = (eigvecs * eigvals) @ eigvecs.T
    diag_std = np.sqrt(np.diag(corr_psd))
    corr_psd = corr_psd / np.outer(diag_std, diag_std)

    chol = np.linalg.cholesky(corr_psd)
    dt = 1.0 / TRADING_DAYS_PER_YEAR
    drift_step = (annual_mu - 0.5 * annual_vol**2) * dt

    n_steps = len(dates) - 1
    z = rng.standard_normal(size=(n_steps, n_assets))
    shocks = (z @ chol.T) * (annual_vol * np.sqrt(dt))
    log_returns = drift_step + shocks

    # Inject mild Student-t-like tail episodes so historical VaR reflects realism.
    stress_mask = rng.random(size=n_steps) < 0.02
    if np.any(stress_mask):
        log_returns[stress_mask] *= 2.1

    cum_log = np.vstack([np.zeros((1, n_assets)), np.cumsum(log_returns, axis=0)])
    price_matrix = initial_prices * np.exp(cum_log)

    df = pd.DataFrame(price_matrix, index=dates, columns=clean_tickers)
    df.index.name = "Date"
    return df


def load_price_data(
    tickers: Sequence[str] | str,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_years: int = 3,
    cache_dir: Path | None = None,
    cache_ttl_hours: float = 24.0,
    use_cache: bool = True,
    force_refresh: bool = False,
    allow_fallback: bool = True,
    fetcher: PriceFetcher | None = None,
    fallback_seed: int = 42,
) -> DataLoadResult:
    """Load validated historical prices via cache, yfinance, or offline fallback.

    Args:
        tickers: Portfolio ticker symbols.
        start_date: Optional inclusive start date.
        end_date: Optional inclusive end date (defaults to today).
        lookback_years: History length used when start_date is None.
        cache_dir: Directory for local Parquet/CSV cache files.
        cache_ttl_hours: Maximum cache age before refreshing from source.
        use_cache: Whether to read/write local cache files.
        force_refresh: If True, bypass reading cache and re-fetch from source.
        allow_fallback: If True, generate realistic synthetic data if live fetch fails.
        fetcher: Optional injectable download callable for testing.
        fallback_seed: Random seed for synthetic fallback generation.
    """
    clean_tickers = normalize_tickers(tickers)
    resolved_end = end_date or date.today()
    resolved_start = start_date or (resolved_end - timedelta(days=int(lookback_years * 365.25)))
    if resolved_start >= resolved_end:
        raise DataValidationError("start_date must be strictly before end_date.")

    resolved_cache_dir = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    cache_key = _build_cache_key(clean_tickers, resolved_start, resolved_end)
    warnings: list[str] = []

    if use_cache and not force_refresh:
        cached = _load_from_cache(resolved_cache_dir, cache_key, max_age_hours=cache_ttl_hours)
        if cached is not None:
            cached_df, cached_path = cached
            try:
                clean_df, val_warnings, dropped, missing = validate_price_data(
                    cached_df, expected_tickers=clean_tickers
                )
                return DataLoadResult(
                    prices=clean_df,
                    source="cache",
                    warnings=val_warnings,
                    cache_path=cached_path,
                    missing_tickers=missing,
                    dropped_rows=dropped,
                )
            except DataValidationError as exc:
                warnings.append(f"Cached dataset failed validation ({exc}); refetching live data.")

    active_fetcher = fetcher if fetcher is not None else _default_yfinance_fetcher
    try:
        raw_df = active_fetcher(clean_tickers, resolved_start, resolved_end)
        clean_df, val_warnings, dropped, missing = validate_price_data(
            raw_df, expected_tickers=clean_tickers
        )
        warnings.extend(val_warnings)

        saved_path: Path | None = None
        if use_cache:
            try:
                saved_path = _save_to_cache(clean_df, resolved_cache_dir, cache_key)
            except Exception as exc:
                warnings.append(f"Could not write cache file: {exc}")

        return DataLoadResult(
            prices=clean_df,
            source="yfinance",
            warnings=warnings,
            cache_path=saved_path,
            missing_tickers=missing,
            dropped_rows=dropped,
        )
    except Exception as exc:
        logger.warning("Live market data download failed: %s", exc)
        warnings.append(f"Live market data fetch failed: {exc}")

        # Try stale cache before falling back to synthetic data.
        if use_cache:
            stale = _load_from_cache(resolved_cache_dir, cache_key, max_age_hours=-1.0)
            if stale is not None:
                stale_df, stale_path = stale
                try:
                    clean_df, val_warnings, dropped, missing = validate_price_data(
                        stale_df, expected_tickers=clean_tickers
                    )
                    warnings.append("Using expired local cache due to live fetch failure.")
                    warnings.extend(val_warnings)
                    return DataLoadResult(
                        prices=clean_df,
                        source="cache",
                        warnings=warnings,
                        cache_path=stale_path,
                        missing_tickers=missing,
                        dropped_rows=dropped,
                    )
                except DataValidationError:
                    pass

        if not allow_fallback:
            raise DataValidationError(
                f"Failed to fetch live market data and fallback is disabled: {exc}"
            ) from exc

        warnings.append(
            "Loaded calibrated synthetic sample data (offline fallback) for demonstration."
        )
        fallback_df = generate_fallback_prices(
            clean_tickers, resolved_start, resolved_end, seed=fallback_seed
        )
        return DataLoadResult(
            prices=fallback_df,
            source="fallback",
            warnings=warnings,
            cache_path=None,
            missing_tickers=[],
            dropped_rows=0,
        )
