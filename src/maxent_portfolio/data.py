from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .utils import ensure_dir

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - import path exercised when dependency missing
    yf = None


@dataclass
class DatasetBundle:
    features: pd.DataFrame
    returns: pd.DataFrame
    prices: pd.DataFrame
    splits: Dict[str, pd.Index]
    feature_columns: List[str]
    tickers: List[str]


def download_yahoo_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    cache_dir: str | Path,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_dir = ensure_dir(cache_dir)
    cache_file = cache_dir / f"prices_{start_date}_{end_date}_{'-'.join(tickers)}.csv"
    if cache_file.exists() and not force_refresh:
        return pd.read_csv(cache_file, header=[0, 1], index_col=0, parse_dates=True)

    if yf is None:
        raise ImportError("yfinance is required to download data. Install project dependencies first.")

    try:
        raw = yf.download(tickers=tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    except Exception as exc:
        raise RuntimeError(
            "Yahoo Finance download failed. This project pins an older yfinance line to avoid recent TLS issues; "
            "if this still fails, verify outbound network access or seed data/cache manually."
        ) from exc
    if raw.empty:
        raise ValueError(
            "Downloaded price frame is empty. Verify the ticker list, date range, and network connectivity."
        )
    raw.to_csv(cache_file)
    return raw


def prepare_dataset(config: Dict) -> DatasetBundle:
    data_cfg = config["data"]
    provider = data_cfg.get("provider", "yahoo")
    if provider == "synthetic":
        close_prices = generate_synthetic_prices(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            periods=data_cfg.get("synthetic", {}).get("periods", 1500),
            annual_drift=data_cfg.get("synthetic", {}).get("annual_drift"),
            annual_volatility=data_cfg.get("synthetic", {}).get("annual_volatility"),
            start_price=float(data_cfg.get("synthetic", {}).get("start_price", 100.0)),
            seed=int(config["experiment"]["seed"]),
        )
    elif provider == "yahoo":
        prices_multi = download_yahoo_data(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            end_date=data_cfg["end_date"],
            cache_dir=data_cfg["cache_dir"],
        )
        close_prices = _extract_close_prices(prices_multi)
    else:
        raise ValueError(f"Unsupported data provider: {provider}")

    features, returns = engineer_features(close_prices)
    splits = split_index(features.index, data_cfg["train_ratio"], data_cfg["val_ratio"])
    feature_columns = list(data_cfg["feature_columns"])
    return DatasetBundle(
        features=features,
        returns=returns,
        prices=close_prices.loc[features.index],
        splits=splits,
        feature_columns=feature_columns,
        tickers=list(close_prices.columns),
    )


def _extract_close_prices(prices_multi: pd.DataFrame) -> pd.DataFrame:
    if isinstance(prices_multi.columns, pd.MultiIndex):
        if "Close" in prices_multi.columns.get_level_values(0):
            close_prices = prices_multi["Close"]
        elif "Adj Close" in prices_multi.columns.get_level_values(0):
            close_prices = prices_multi["Adj Close"]
        else:
            raise KeyError("Expected Close or Adj Close columns in downloaded price data")
    else:
        close_prices = prices_multi
    close_prices = close_prices.dropna(how="all").ffill().dropna()
    if isinstance(close_prices, pd.Series):
        close_prices = close_prices.to_frame(name="asset")
    return close_prices.astype(float)


def engineer_features(close_prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = close_prices.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    feature_frames = []
    for ticker in close_prices.columns:
        ticker_returns = returns[ticker]
        feature_frames.append(
            pd.DataFrame(
                {
                    f"{ticker}_return_1d": ticker_returns,
                    f"{ticker}_return_5d": close_prices[ticker].pct_change(5).fillna(0.0),
                    f"{ticker}_volatility_20d": ticker_returns.rolling(20).std().fillna(0.0),
                    f"{ticker}_momentum_20d": close_prices[ticker].pct_change(20).fillna(0.0),
                },
                index=close_prices.index,
            )
        )

    features = pd.concat(feature_frames, axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    valid_index = features.index[20:]
    return features.loc[valid_index], returns.loc[valid_index]


def split_index(index: pd.Index, train_ratio: float, val_ratio: float) -> Dict[str, pd.Index]:
    total = len(index)
    if total < 3:
        raise ValueError("Need at least 3 rows to create train/val/test splits")
    train_end = max(1, int(total * train_ratio))
    val_end = min(total - 1, train_end + max(1, int(total * val_ratio)))
    return {
        "train": index[:train_end],
        "val": index[train_end:val_end],
        "test": index[val_end:],
    }


def persist_splits(dataset: DatasetBundle, destination: str | Path) -> None:
    base = ensure_dir(destination)
    dataset.features.to_csv(base / "features.csv")
    dataset.returns.to_csv(base / "returns.csv")
    dataset.prices.to_csv(base / "prices.csv")
    for split_name, split_index_values in dataset.splits.items():
        pd.Series(split_index_values.astype(str)).to_csv(base / f"{split_name}_index.csv", index=False)


def generate_synthetic_prices(
    tickers: List[str],
    start_date: str,
    periods: int,
    annual_drift: List[float] | None,
    annual_volatility: List[float] | None,
    start_price: float,
    seed: int,
) -> pd.DataFrame:
    annual_drift = annual_drift or [0.08] * len(tickers)
    annual_volatility = annual_volatility or [0.18] * len(tickers)
    if len(annual_drift) != len(tickers) or len(annual_volatility) != len(tickers):
        raise ValueError("Synthetic drift and volatility vectors must match ticker count")

    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    index = pd.bdate_range(start=start_date, periods=periods)
    prices = {}
    for ticker, drift, volatility in zip(tickers, annual_drift, annual_volatility):
        shocks = rng.normal(loc=0.0, scale=np.sqrt(dt), size=periods)
        log_returns = (drift - 0.5 * volatility**2) * dt + volatility * shocks
        path = start_price * np.exp(np.cumsum(log_returns))
        prices[ticker] = path
    return pd.DataFrame(prices, index=index)
