from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import engineer_features, risk_free_series
from .utils import ensure_dir, save_json

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - import path exercised when dependency missing
    yf = None

__all__ = [
    "DatasetBundle",
    "Fold",
    "apply_normalization",
    "download_yahoo_data",
    "engineer_features",
    "generate_synthetic_prices",
    "load_csv_prices",
    "load_vendored_data",
    "normalize_features",
    "persist_splits",
    "prepare_dataset",
    "split_index",
    "walk_forward_splits",
]


@dataclass
class DatasetBundle:
    features: pd.DataFrame
    returns: pd.DataFrame
    prices: pd.DataFrame
    splits: dict[str, pd.Index]
    feature_columns: list[str]
    tickers: list[str]
    normalization: dict[str, dict[str, float]] | None = None
    rf_daily: pd.Series | None = None


def download_yahoo_data(
    tickers: list[str],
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


def prepare_dataset(config: dict) -> DatasetBundle:
    data_cfg = config["data"]
    provider = data_cfg.get("provider", "yahoo")
    aux: pd.DataFrame | None = None
    if provider == "synthetic":
        synthetic_cfg = data_cfg.get("synthetic") or {}
        close_prices = generate_synthetic_prices(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            periods=synthetic_cfg.get("periods", 1500),
            annual_drift=synthetic_cfg.get("annual_drift"),
            annual_volatility=synthetic_cfg.get("annual_volatility"),
            start_price=float(synthetic_cfg.get("start_price", 100.0)),
            seed=int(config["experiment"]["seed"]),
            correlation=synthetic_cfg.get("correlation"),
            regimes=synthetic_cfg.get("regimes"),
        )
    elif provider == "yahoo":
        prices_multi = download_yahoo_data(
            tickers=data_cfg["tickers"],
            start_date=data_cfg["start_date"],
            end_date=data_cfg["end_date"],
            cache_dir=data_cfg["cache_dir"],
        )
        close_prices = _extract_close_prices(prices_multi)
    elif provider == "csv":
        close_prices = load_csv_prices(data_cfg)
    elif provider == "vendored":
        close_prices, aux = load_vendored_data(data_cfg)
    else:
        raise ValueError(f"Unsupported data provider: {provider}")

    feature_set = data_cfg.get("feature_set", "basic")
    include_aux = bool(data_cfg.get("include_aux_features", False))
    features, returns = engineer_features(close_prices, feature_set=feature_set, aux=aux if include_aux else None)

    walk_forward = data_cfg.get("walk_forward")
    fold_index = data_cfg.get("fold_index")
    if walk_forward:
        folds = walk_forward_splits(
            features.index,
            test_years=walk_forward["test_years"],
            val_months=walk_forward.get("val_months", 12),
            train_start=walk_forward.get("train_start"),
            embargo_days=walk_forward.get("embargo_days", 0),
        )
        fold = folds[fold_index if fold_index is not None else 0]
        splits = {"train": fold.train, "val": fold.val, "test": fold.test}
    else:
        splits = split_index(features.index, data_cfg["train_ratio"], data_cfg["val_ratio"])

    normalization = None
    if data_cfg.get("normalize_features", True):
        features, normalization = normalize_features(features, splits["train"])

    rf_daily = risk_free_series(aux, features.index) if aux is not None and "IRX" in aux.columns else None
    return DatasetBundle(
        features=features,
        returns=returns,
        prices=close_prices.loc[features.index],
        splits=splits,
        feature_columns=list(features.columns),
        tickers=list(close_prices.columns),
        normalization=normalization,
        rf_daily=rf_daily,
    )


def load_vendored_data(data_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load the committed snapshot written by the ``fetch-data`` CLI."""
    vendored_dir = Path(data_cfg.get("vendored_dir", "data/vendored"))
    prices_path = vendored_dir / "prices.csv"
    if not prices_path.exists():
        raise FileNotFoundError(f"Vendored prices not found at {prices_path}. Run `fetch-data` first (see README).")
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True).sort_index()
    tickers = list(data_cfg["tickers"])
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Vendored snapshot is missing tickers: {missing}")
    prices = prices[tickers].loc[data_cfg["start_date"] : data_cfg["end_date"]]
    prices = prices.replace([np.inf, -np.inf], np.nan).ffill().dropna()

    aux_path = vendored_dir / "aux.csv"
    aux = None
    if aux_path.exists():
        aux = pd.read_csv(aux_path, index_col=0, parse_dates=True).sort_index()
        aux = aux.loc[data_cfg["start_date"] : data_cfg["end_date"]]
    return prices.astype(float), aux


@dataclass
class Fold:
    name: str
    train: pd.Index
    val: pd.Index
    test: pd.Index


def walk_forward_splits(
    index: pd.Index,
    test_years: list[int],
    val_months: int = 12,
    train_start: str | None = None,
    embargo_days: int = 0,
) -> list[Fold]:
    """Expanding-train walk-forward folds keyed by calendar test year.

    For each test year Y: test = all rows in Y, val = the ``val_months`` months
    preceding Y, train = everything earlier (optionally clipped at
    ``train_start``). ``embargo_days`` trims the tail of train and val to leave
    a gap before the following split.
    """
    datetime_index = pd.DatetimeIndex(index)
    folds: list[Fold] = []
    for year in test_years:
        test = datetime_index[datetime_index.year == int(year)]
        if len(test) < 2:
            raise ValueError(f"Walk-forward test year {year} has fewer than 2 rows")
        val_end = test[0]
        val_start = val_end - pd.DateOffset(months=val_months)
        val = datetime_index[(datetime_index >= val_start) & (datetime_index < val_end)]
        train_lower = pd.Timestamp(train_start) if train_start else datetime_index[0]
        train = datetime_index[(datetime_index >= train_lower) & (datetime_index < val_start)]
        if embargo_days > 0:
            train = train[:-embargo_days] if len(train) > embargo_days else train[:0]
            val = val[:-embargo_days] if len(val) > embargo_days else val[:0]
        if len(train) < 2 or len(val) < 2:
            raise ValueError(f"Walk-forward fold for {year} has an empty or too-small train/val split")
        folds.append(Fold(name=f"fold_{year}", train=train, val=val, test=test))
    return folds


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


def load_csv_prices(data_cfg: dict) -> pd.DataFrame:
    csv_cfg = data_cfg.get("csv", {})
    tickers = list(data_cfg["tickers"])
    date_column = csv_cfg.get("date_column", "Date")
    close_column = csv_cfg.get("close_column", "Close")

    if "path" in csv_cfg:
        frame = pd.read_csv(csv_cfg["path"], parse_dates=[date_column])
        frame = frame.set_index(date_column).sort_index()
        missing = [ticker for ticker in tickers if ticker not in frame.columns]
        if missing:
            raise ValueError(
                f"Wide CSV data must contain one close-price column per ticker. Missing columns: {missing}"
            )
        prices = frame[tickers]
    elif "files" in csv_cfg:
        price_frames = []
        for ticker in tickers:
            path = csv_cfg["files"].get(ticker)
            if not path:
                raise ValueError(f"Missing CSV file path for ticker {ticker}")
            frame = pd.read_csv(path, parse_dates=[date_column])
            if close_column not in frame.columns:
                raise ValueError(f"CSV for {ticker} must contain close column '{close_column}'")
            price_frames.append(frame.set_index(date_column)[close_column].rename(ticker))
        prices = pd.concat(price_frames, axis=1).sort_index()
    else:
        raise ValueError("CSV provider requires either data.csv.path or data.csv.files")

    prices = prices.loc[data_cfg["start_date"] : data_cfg["end_date"]]
    prices = prices.replace([np.inf, -np.inf], np.nan).ffill().dropna()
    if prices.empty:
        raise ValueError("CSV price data is empty after date filtering and cleaning")
    return prices.astype(float)


def normalize_features(
    features: pd.DataFrame, train_index: pd.Index
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Z-score all rows with statistics fit on the train split only."""
    train_features = features.loc[train_index]
    mean = train_features.mean()
    std = train_features.std().replace(0.0, 1.0).fillna(1.0)
    normalized = ((features - mean) / std).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    stats = {"mean": mean.astype(float).to_dict(), "std": std.astype(float).to_dict()}
    return normalized, stats


def apply_normalization(features: pd.DataFrame, stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Apply previously-fit z-score statistics (used at inference time)."""
    mean = pd.Series(stats["mean"]).reindex(features.columns)
    std = pd.Series(stats["std"]).reindex(features.columns).replace(0.0, 1.0).fillna(1.0)
    return ((features - mean) / std).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def split_index(index: pd.Index, train_ratio: float, val_ratio: float) -> dict[str, pd.Index]:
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
    if dataset.normalization is not None:
        save_json(dataset.normalization, base / "normalization.json")


def build_correlation_matrix(correlation: float | list[list[float]] | None, n_assets: int) -> np.ndarray:
    if correlation is None:
        return np.eye(n_assets)
    if isinstance(correlation, int | float):
        matrix = np.full((n_assets, n_assets), float(correlation))
        np.fill_diagonal(matrix, 1.0)
    else:
        matrix = np.asarray(correlation, dtype=np.float64)
        if matrix.shape != (n_assets, n_assets):
            raise ValueError(f"Correlation matrix must be {n_assets}x{n_assets}, got {matrix.shape}")
        if not np.allclose(matrix, matrix.T, atol=1e-8):
            raise ValueError("Correlation matrix must be symmetric")
        if not np.allclose(np.diag(matrix), 1.0, atol=1e-8):
            raise ValueError("Correlation matrix diagonal must be 1")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix must be positive semi-definite") from exc
    return matrix


def _sample_regime_states(rng: np.random.Generator, periods: int, stay_prob: list[float]) -> np.ndarray:
    states = np.zeros(periods, dtype=np.int64)
    for step in range(1, periods):
        current = states[step - 1]
        if rng.random() < stay_prob[current]:
            states[step] = current
        else:
            states[step] = 1 - current
    return states


def generate_synthetic_prices(
    tickers: list[str],
    start_date: str,
    periods: int,
    annual_drift: list[float] | None = None,
    annual_volatility: list[float] | None = None,
    start_price: float = 100.0,
    seed: int = 7,
    correlation: float | list[list[float]] | None = None,
    regimes: dict | None = None,
) -> pd.DataFrame:
    """Correlated (optionally regime-switching) GBM price paths, deterministic by seed."""
    n_assets = len(tickers)
    drift = np.asarray(annual_drift if annual_drift is not None else [0.08] * n_assets, dtype=np.float64)
    volatility = np.asarray(annual_volatility if annual_volatility is not None else [0.18] * n_assets, dtype=np.float64)
    if len(drift) != n_assets or len(volatility) != n_assets:
        raise ValueError("Synthetic drift and volatility vectors must match ticker count")

    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    index = pd.bdate_range(start=start_date, periods=periods)

    cholesky_factor = np.linalg.cholesky(build_correlation_matrix(correlation, n_assets))
    shocks = rng.standard_normal((periods, n_assets)) @ cholesky_factor.T * np.sqrt(dt)

    if regimes:
        states = _sample_regime_states(rng, periods, list(regimes["stay_prob"]))
        drift_multiplier = np.asarray(regimes["drift_multiplier"], dtype=np.float64)[states]
        vol_multiplier = np.asarray(regimes["vol_multiplier"], dtype=np.float64)[states]
    else:
        drift_multiplier = np.ones(periods)
        vol_multiplier = np.ones(periods)

    step_drift = drift[None, :] * drift_multiplier[:, None]
    step_vol = volatility[None, :] * vol_multiplier[:, None]
    log_returns = (step_drift - 0.5 * step_vol**2) * dt + step_vol * shocks
    paths = start_price * np.exp(np.cumsum(log_returns, axis=0))
    return pd.DataFrame(paths, index=index, columns=tickers)
