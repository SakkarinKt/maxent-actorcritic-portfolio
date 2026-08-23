"""Feature engineering for the allocation env.

Two config-selectable sets:

- ``basic``: the original 4 features per ticker (20-row burn-in).
- ``rich``: 7 per-ticker features across multiple horizons, 3 cross-asset
  aggregates, and optional aux columns (risk-free level, VIX level) when an
  aux frame is supplied (252-row burn-in for the drawdown state).

Every feature is strictly backward-looking (pct_change / rolling on data
through the same row); the env additionally lags the whole window by one day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASIC_BURN_IN = 20
RICH_BURN_IN = 252


def compute_returns(close_prices: pd.DataFrame) -> pd.DataFrame:
    return close_prices.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _basic_ticker_features(close: pd.Series, returns: pd.Series, ticker: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f"{ticker}_return_1d": returns,
            f"{ticker}_return_5d": close.pct_change(5),
            f"{ticker}_volatility_20d": returns.rolling(20).std(),
            f"{ticker}_momentum_20d": close.pct_change(20),
        },
        index=close.index,
    )


def _rich_ticker_features(close: pd.Series, returns: pd.Series, ticker: str) -> pd.DataFrame:
    downside = returns.where(returns < 0.0, 0.0)
    rolling_peak = close.rolling(252, min_periods=1).max()
    return pd.DataFrame(
        {
            f"{ticker}_return_1d": returns,
            f"{ticker}_return_5d": close.pct_change(5),
            f"{ticker}_momentum_21d": close.pct_change(21),
            f"{ticker}_momentum_63d": close.pct_change(63),
            f"{ticker}_volatility_21d": returns.rolling(21).std(),
            f"{ticker}_downside_vol_21d": downside.rolling(21).std(),
            f"{ticker}_drawdown_252d": close / rolling_peak - 1.0,
        },
        index=close.index,
    )


def _cross_asset_features(returns: pd.DataFrame) -> pd.DataFrame:
    n = returns.shape[1]
    mean_corr = pd.Series(np.nan, index=returns.index)
    if n > 1:
        rolling_corr = returns.rolling(63).corr()
        corr_values = rolling_corr.to_numpy().reshape(len(returns), n, n)
        off_diagonal_values = corr_values[:, ~np.eye(n, dtype=bool)]
        counts = np.sum(~np.isnan(off_diagonal_values), axis=1)
        sums = np.nansum(off_diagonal_values, axis=1)
        averaged = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        mean_corr = pd.Series(averaged, index=returns.index)
    dispersion = returns.std(axis=1).rolling(21).mean()
    basket_vol = returns.mean(axis=1).rolling(21).std()
    return pd.DataFrame(
        {
            "xasset_mean_corr_63d": mean_corr,
            "xasset_dispersion_21d": dispersion,
            "xasset_basket_vol_21d": basket_vol,
        },
        index=returns.index,
    )


def engineer_features(
    close_prices: pd.DataFrame,
    feature_set: str = "basic",
    aux: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, returns) aligned on the post-burn-in index."""
    returns = compute_returns(close_prices)

    frames = []
    for ticker in close_prices.columns:
        if feature_set == "rich":
            frames.append(_rich_ticker_features(close_prices[ticker], returns[ticker], ticker))
        elif feature_set == "basic":
            frames.append(_basic_ticker_features(close_prices[ticker], returns[ticker], ticker))
        else:
            raise ValueError(f"Unsupported feature_set: {feature_set}")
    if feature_set == "rich":
        frames.append(_cross_asset_features(returns))
        if aux is not None:
            aligned = aux.reindex(close_prices.index).ffill()
            if "IRX" in aligned.columns:
                frames.append((aligned["IRX"] / 100.0).rename("aux_rf_level").to_frame())
            if "VIX" in aligned.columns:
                frames.append((aligned["VIX"] / 100.0).rename("aux_vix_level").to_frame())

    features = pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan)
    burn_in = RICH_BURN_IN if feature_set == "rich" else BASIC_BURN_IN
    valid_index = features.index[burn_in:]
    features = features.loc[valid_index].fillna(0.0)
    return features, returns.loc[valid_index]


def risk_free_series(
    aux: pd.DataFrame | None,
    index: pd.Index,
    fallback_annual: float = 0.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Daily risk-free rate: from the aux IRX column (annualized %) when present."""
    if aux is not None and "IRX" in aux.columns:
        annual = aux["IRX"].reindex(index).ffill().fillna(0.0) / 100.0
        return annual / periods_per_year
    return pd.Series(fallback_annual / periods_per_year, index=index)
