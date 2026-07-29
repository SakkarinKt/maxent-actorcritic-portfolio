"""Vendored market-data snapshot: fetch once, commit, reproduce forever.

``fetch-data`` writes ``prices.csv`` (daily adjusted closes), ``aux.csv``
(risk-free proxy ^IRX and ^VIX levels), and ``METADATA.json`` under
``data/vendored/``. Source order: yfinance -> Stooq CSV endpoint -> a clearly
labeled synthetic snapshot (correlated, regime-switching; deterministic by
seed) for environments without market-data egress. The pipeline downstream is
identical for all three, so real data can replace a synthetic snapshot by
rerunning ``fetch-data`` somewhere with network access.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import generate_synthetic_prices
from .log import get_logger
from .utils import ensure_dir

logger = get_logger(__name__)

UNIVERSE_10 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "DBC"]
AUX_TICKERS = {"^IRX": "IRX", "^VIX": "VIX"}

# Annualized (drift, volatility) roughly calibrated to 2010-2024 behavior.
CALIBRATION = {
    "SPY": (0.115, 0.165),
    "QQQ": (0.155, 0.200),
    "IWM": (0.090, 0.210),
    "EFA": (0.055, 0.170),
    "EEM": (0.030, 0.190),
    "TLT": (0.015, 0.150),
    "IEF": (0.020, 0.065),
    "LQD": (0.035, 0.070),
    "GLD": (0.055, 0.150),
    "DBC": (0.000, 0.160),
}

_CORR_PAIRS = {
    ("SPY", "QQQ"): 0.90,
    ("SPY", "IWM"): 0.88,
    ("SPY", "EFA"): 0.85,
    ("SPY", "EEM"): 0.75,
    ("QQQ", "IWM"): 0.82,
    ("QQQ", "EFA"): 0.78,
    ("QQQ", "EEM"): 0.72,
    ("IWM", "EFA"): 0.78,
    ("IWM", "EEM"): 0.70,
    ("EFA", "EEM"): 0.82,
    ("TLT", "IEF"): 0.90,
    ("TLT", "LQD"): 0.75,
    ("IEF", "LQD"): 0.80,
    ("SPY", "TLT"): -0.35,
    ("SPY", "IEF"): -0.30,
    ("SPY", "LQD"): 0.10,
    ("QQQ", "TLT"): -0.32,
    ("QQQ", "IEF"): -0.28,
    ("QQQ", "LQD"): 0.08,
    ("IWM", "TLT"): -0.35,
    ("IWM", "IEF"): -0.30,
    ("IWM", "LQD"): 0.05,
    ("EFA", "TLT"): -0.30,
    ("EFA", "IEF"): -0.25,
    ("EFA", "LQD"): 0.12,
    ("EEM", "TLT"): -0.25,
    ("EEM", "IEF"): -0.20,
    ("EEM", "LQD"): 0.15,
    ("GLD", "SPY"): 0.05,
    ("GLD", "QQQ"): 0.05,
    ("GLD", "IWM"): 0.02,
    ("GLD", "EFA"): 0.10,
    ("GLD", "EEM"): 0.15,
    ("GLD", "TLT"): 0.25,
    ("GLD", "IEF"): 0.30,
    ("GLD", "LQD"): 0.20,
    ("GLD", "DBC"): 0.40,
    ("DBC", "SPY"): 0.40,
    ("DBC", "QQQ"): 0.35,
    ("DBC", "IWM"): 0.38,
    ("DBC", "EFA"): 0.45,
    ("DBC", "EEM"): 0.50,
    ("DBC", "TLT"): -0.25,
    ("DBC", "IEF"): -0.28,
    ("DBC", "LQD"): -0.05,
}

REGIMES = {"stay_prob": [0.985, 0.94], "drift_multiplier": [1.3, -2.5], "vol_multiplier": [0.85, 2.2]}


def calibrated_correlation(tickers: list[str]) -> np.ndarray:
    n = len(tickers)
    matrix = np.eye(n)
    for i, a in enumerate(tickers):
        for j, b in enumerate(tickers):
            if i >= j:
                continue
            rho = _CORR_PAIRS.get((a, b), _CORR_PAIRS.get((b, a), 0.30))
            matrix[i, j] = matrix[j, i] = rho
    # project to the nearest PSD correlation matrix (eigenvalue clipping)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if eigenvalues.min() < 1e-8:
        eigenvalues = np.clip(eigenvalues, 1e-8, None)
        matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        scale = np.sqrt(np.diag(matrix))
        matrix = matrix / np.outer(scale, scale)
        np.fill_diagonal(matrix, 1.0)
    return matrix


def fetch_yahoo(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    import yfinance as yf

    raw = yf.download(tickers=tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo returned an empty frame")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = closes[tickers].dropna(how="all").ffill().dropna()

    aux = None
    try:
        aux_raw = yf.download(tickers=list(AUX_TICKERS), start=start, end=end, auto_adjust=False, progress=False)
        aux_closes = aux_raw["Close"] if isinstance(aux_raw.columns, pd.MultiIndex) else aux_raw
        aux = aux_closes.rename(columns=AUX_TICKERS)[list(AUX_TICKERS.values())].ffill()
    except Exception:  # noqa: BLE001 - aux series are optional
        logger.warning("Aux series (^IRX/^VIX) download failed; continuing without them")
    return prices.astype(float), aux


def fetch_stooq(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    frames = []
    for ticker in tickers:
        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        frame = pd.read_csv(url, parse_dates=["Date"])
        if "Close" not in frame.columns or frame.empty:
            raise RuntimeError(f"Stooq returned no data for {ticker}")
        frames.append(frame.set_index("Date")["Close"].rename(ticker))
    prices = pd.concat(frames, axis=1).sort_index().loc[start:end].ffill().dropna()
    if prices.empty:
        raise RuntimeError("Stooq data empty after date filtering")
    return prices.astype(float), None  # Stooq has no ^IRX/^VIX equivalents


def build_synthetic_snapshot(
    tickers: list[str], start: str, end: str, seed: int = 2024
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.bdate_range(start=start, end=end)
    periods = len(index)
    all_calibrated = all(ticker in CALIBRATION for ticker in tickers)
    drift = [CALIBRATION.get(ticker, (0.08, 0.18))[0] for ticker in tickers]
    volatility = [CALIBRATION.get(ticker, (0.08, 0.18))[1] for ticker in tickers]
    correlation = calibrated_correlation(tickers).tolist() if all_calibrated else 0.30

    prices = generate_synthetic_prices(
        tickers=tickers,
        start_date=start,
        periods=periods,
        annual_drift=drift,
        annual_volatility=volatility,
        start_price=100.0,
        seed=seed,
        correlation=correlation,
        regimes=REGIMES,
    )
    prices.index = index[: len(prices)]

    rng = np.random.default_rng(seed + 1)
    irx = np.empty(periods)
    irx[0] = 1.5
    for step in range(1, periods):
        irx[step] = max(0.01, irx[step - 1] + 0.001 * (2.0 - irx[step - 1]) + 0.03 * rng.standard_normal())
    realized = prices.pct_change().mean(axis=1).rolling(21).std().fillna(0.01) * np.sqrt(252)
    vix = np.clip(100.0 * realized.to_numpy() * 1.2 + rng.normal(0.0, 1.0, periods), 8.0, None)
    aux = pd.DataFrame({"IRX": irx, "VIX": vix}, index=index)
    return prices, aux


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vendor_data(
    output_dir: str | Path = "data/vendored",
    tickers: list[str] | None = None,
    start: str = "2010-01-01",
    end: str = "2024-12-31",
    source: str = "auto",
    seed: int = 2024,
) -> dict:
    """Fetch (or synthesize) the snapshot and write prices/aux/metadata files."""
    tickers = tickers or list(UNIVERSE_10)
    output = ensure_dir(output_dir)

    attempts = [source] if source != "auto" else ["yahoo", "stooq", "synthetic"]
    prices = aux = None
    used = None
    errors: dict[str, str] = {}
    for candidate in attempts:
        try:
            if candidate == "yahoo":
                prices, aux = fetch_yahoo(tickers, start, end)
            elif candidate == "stooq":
                prices, aux = fetch_stooq(tickers, start, end)
            elif candidate == "synthetic":
                prices, aux = build_synthetic_snapshot(tickers, start, end, seed=seed)
            else:
                raise ValueError(f"Unknown source: {candidate}")
            used = candidate
            break
        except Exception as exc:  # noqa: BLE001 - fall through the source chain
            errors[candidate] = str(exc)
            logger.warning("Source %s failed: %s", candidate, exc)
    if prices is None or used is None:
        raise RuntimeError(f"All data sources failed: {errors}")

    prices.to_csv(output / "prices.csv", float_format="%.4f")
    if aux is not None:
        aux.to_csv(output / "aux.csv", float_format="%.4f")

    metadata = {
        "source": used,
        "synthetic": used == "synthetic",
        "tickers": tickers,
        "start": start,
        "end": end,
        "rows": int(len(prices)),
        "fetched_at": datetime.now(UTC).isoformat(),
        "seed": seed if used == "synthetic" else None,
        "source_errors": errors,
        "checksums": {
            "prices.csv": _sha256(output / "prices.csv"),
            **({"aux.csv": _sha256(output / "aux.csv")} if aux is not None else {}),
        },
    }
    (output / "METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    notice = output / "SYNTHETIC_NOTICE.md"
    if used == "synthetic":
        notice.write_text(
            "# Synthetic data notice\n\n"
            "This snapshot was GENERATED (correlated, regime-switching GBM calibrated to "
            "2010-2024 ETF behavior), because the build environment had no market-data "
            "egress. It is deterministic given the seed in METADATA.json.\n\n"
            "To replace it with real market data, run `fetch-data` in an environment "
            "with network access and commit the refreshed files. Nothing else changes — "
            "the training/evaluation pipeline is identical for real and synthetic "
            "snapshots.\n",
            encoding="utf-8",
        )
    elif notice.exists():
        notice.unlink()

    logger.info("Vendored %d rows x %d tickers from %s into %s", len(prices), len(tickers), used, output)
    return metadata
