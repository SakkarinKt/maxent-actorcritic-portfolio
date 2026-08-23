from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .benchmarks import run_benchmark_suite
from .data import DatasetBundle, persist_splits, prepare_dataset
from .env import PortfolioEnv
from .log import get_logger
from .metrics import compute_metrics
from .sac import SACAgent, SACConfig
from .utils import ensure_dir, save_json, serialize_config, set_seed, timestamp

logger = get_logger(__name__)


def build_run_dir(config: dict) -> Path:
    experiment = config["experiment"]
    if experiment.get("exact_output_dir"):
        return ensure_dir(Path(experiment["output_dir"]))
    base = Path(experiment["output_dir"]) / f"{experiment['name']}-{timestamp()}-seed{experiment['seed']}"
    return ensure_dir(base)


def build_sac_config(config: dict, state_dim: int, action_dim: int) -> SACConfig:
    agent_cfg = config["agent"]
    return SACConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=agent_cfg["hidden_dim"],
        gamma=agent_cfg["gamma"],
        tau=agent_cfg["tau"],
        actor_lr=agent_cfg["actor_lr"],
        critic_lr=agent_cfg["critic_lr"],
        alpha_lr=agent_cfg["alpha_lr"],
        alpha=agent_cfg["alpha"],
        batch_size=agent_cfg["batch_size"],
        replay_size=agent_cfg["replay_size"],
        warmup_steps=agent_cfg["warmup_steps"],
        updates_per_step=agent_cfg["updates_per_step"],
        entropy_tuning=agent_cfg["entropy_tuning"],
        target_entropy_scale=agent_cfg["target_entropy_scale"],
        device=config["training"]["device"],
        policy_type=agent_cfg["policy_type"],
        critic_type=agent_cfg["critic_type"],
        n_critics=agent_cfg["n_critics"],
        n_quantiles=agent_cfg["n_quantiles"],
        drop_per_critic=agent_cfg["drop_per_critic"],
        layer_norm=agent_cfg["layer_norm"],
        dropout=agent_cfg["dropout"],
        min_concentration=agent_cfg["min_concentration"],
        max_concentration=agent_cfg["max_concentration"],
        target_entropy_offset=agent_cfg["target_entropy_offset"],
        max_grad_norm=agent_cfg["max_grad_norm"],
    )


def train_experiment(config: dict) -> dict:
    _ensure_torch_available()
    seed = config["experiment"]["seed"]
    set_seed(seed)
    run_dir = build_run_dir(config)
    serialize_config(config, run_dir / "config.json")

    dataset = prepare_dataset(config)
    persist_splits(dataset, run_dir / "dataset")

    train_env = make_env(dataset, config, split="train")
    val_env = make_env(dataset, config, split="val")

    sac_config = build_sac_config(config, train_env.observation_space.shape[0], train_env.action_space.shape[0])
    log_dir = run_dir / "tensorboard" if config["training"].get("tensorboard", False) else None
    agent = SACAgent(sac_config, seed=seed, log_dir=log_dir)
    checkpoint_metadata = {
        "config": config,
        "normalization": dataset.normalization,
        "tickers": dataset.tickers,
    }

    training_rows: list[dict] = []
    episodes = config["training"]["episodes"]
    warmup_steps = config["agent"]["warmup_steps"]
    best_validation_metric = -np.inf
    best_episode = -1
    selection_metric = config["training"].get("selection_metric", "sharpe")
    best_checkpoint = run_dir / "checkpoints" / "best_validation.pt"
    action_rng = np.random.default_rng(seed)
    n_assets = train_env.action_space.shape[0]

    for episode in range(episodes):
        state, _ = train_env.reset(seed=seed + episode)
        episode_reward = 0.0
        episode_returns: list[float] = []
        episode_turnover: list[float] = []
        update_rows: list[dict[str, float]] = []

        while True:
            if len(agent.replay_buffer) < warmup_steps:
                action = action_rng.dirichlet(np.ones(n_assets)).astype(np.float32)
            else:
                action = agent.act(state, deterministic=False)
            next_state, reward, terminated, truncated, info = train_env.step(action)
            agent.replay_buffer.add(state, action, reward, next_state, terminated)
            state = next_state
            episode_reward += reward
            episode_returns.append(info["net_return"])
            episode_turnover.append(info["turnover"])

            for _ in range(config["agent"]["updates_per_step"]):
                update_metrics = agent.update()
                if update_metrics is not None:
                    update_rows.append(update_metrics)

            if terminated or truncated:
                break

        metrics = compute_metrics(
            np.asarray(episode_returns, dtype=np.float64), np.asarray(episode_turnover, dtype=np.float64)
        )
        row = {"episode": episode, "episode_reward": episode_reward, **metrics}
        if update_rows:
            update_frame = pd.DataFrame(update_rows)
            row.update({key: float(update_frame[key].mean()) for key in update_frame.columns})
        training_rows.append(row)

        if (episode + 1) % config["training"]["checkpoint_every"] == 0:
            agent.save(run_dir / "checkpoints" / f"episode_{episode + 1}.pt", metadata=checkpoint_metadata)

        if (episode + 1) % config["training"].get("eval_every", 1) == 0:
            validation_metrics, _ = evaluate_agent(agent, val_env)
            row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
            current_metric = float(validation_metrics.get(selection_metric, -np.inf))
            if current_metric > best_validation_metric:
                best_validation_metric = current_metric
                best_episode = episode + 1
                agent.save(best_checkpoint, metadata=checkpoint_metadata)

        pd.DataFrame(training_rows).to_csv(run_dir / "training_metrics.csv", index=False)
        logger.info(
            "episode %d/%d reward=%.4f net_sharpe=%.3f val_sharpe=%s",
            episode + 1,
            episodes,
            episode_reward,
            metrics.get("sharpe", float("nan")),
            f"{row.get('validation_sharpe'):.3f}" if row.get("validation_sharpe") is not None else "n/a",
        )

    pd.DataFrame(training_rows).to_csv(run_dir / "training_metrics.csv", index=False)

    if not best_checkpoint.exists():
        best_episode = episodes
        agent.save(best_checkpoint, metadata=checkpoint_metadata)

    best_agent = SACAgent.from_checkpoint(best_checkpoint, device=config["training"]["device"])
    eval_dir = ensure_dir(run_dir / "eval")
    validation_metrics, validation_ts = evaluate_agent(best_agent, val_env)
    validation_ts.to_csv(eval_dir / "val_timeseries.csv")

    test_env = make_env(dataset, config, split="test")
    test_metrics, test_ts = evaluate_agent(best_agent, test_env)
    test_ts.to_csv(eval_dir / "test_timeseries.csv")

    benchmark_metrics, benchmark_ts = run_benchmark_suite(
        dataset.returns[dataset.tickers],
        trading_index=test_env.trading_dates,
        cost_rate=config["environment"]["transaction_cost"],
        rf_daily=resolve_rf(dataset, config),
        rebalance_frequency=config["benchmarks"]["periodic_rebalance_frequency"],
        seed=seed,
    )
    benchmarks_dir = ensure_dir(eval_dir / "benchmarks")
    for name, frame in benchmark_ts.items():
        frame.to_csv(benchmarks_dir / f"{name}.csv")

    results = {
        "run_dir": str(run_dir),
        "validation": validation_metrics,
        "test": test_metrics,
        "benchmarks_test": benchmark_metrics,
        "best_episode": best_episode if best_episode > 0 else episodes,
        "selection_metric": selection_metric,
    }
    save_json(results, run_dir / "results.json")
    return results


def evaluate_saved_model(config: dict, checkpoint_path: str | Path) -> tuple[dict, pd.DataFrame]:
    _ensure_torch_available()
    seed = config["experiment"]["seed"]
    set_seed(seed)

    dataset = prepare_dataset(config)
    test_env = make_env(dataset, config, split="test")
    agent = SACAgent.from_checkpoint(checkpoint_path, device=config["training"]["device"])
    return evaluate_agent(agent, test_env)


def evaluate_agent(agent: SACAgent, env: PortfolioEnv) -> tuple[dict[str, float], pd.DataFrame]:
    """Deterministic single-pass rollout; metrics on net-of-cost returns."""
    state, _ = env.reset()
    asset_names = [*env.tickers, "CASH"]
    rows = []
    while True:
        action = agent.act(state, deterministic=True)
        next_state, _, terminated, truncated, info = env.step(action)
        row = {
            "date": info["date"],
            "gross_return": info["gross_return"],
            "net_return": info["net_return"],
            "cost": info["cost"],
            "turnover": info["turnover"],
            "portfolio_value": info["portfolio_value"],
        }
        row.update({f"weight_{name}": float(value) for name, value in zip(asset_names, info["weights"], strict=True)})
        rows.append(row)
        state = next_state
        if terminated or truncated:
            break
    frame = pd.DataFrame(rows).set_index("date")
    metrics = compute_metrics(
        frame["net_return"].to_numpy(),
        frame["turnover"].to_numpy(),
        gross_returns=frame["gross_return"].to_numpy(),
    )
    return metrics, frame


def resolve_rf(dataset: DatasetBundle, config: dict) -> pd.Series | float:
    if dataset.rf_daily is not None:
        return dataset.rf_daily
    return config["environment"]["cash_rate_annual"] / 252.0


def make_env(dataset: DatasetBundle, config: dict, split: str) -> PortfolioEnv:
    env_cfg = config["environment"]
    is_train = split == "train"
    return PortfolioEnv(
        features=dataset.features,
        returns=dataset.returns,
        tickers=dataset.tickers,
        trading_index=dataset.splits[split],
        window_size=env_cfg["window_size"],
        transaction_cost=env_cfg["transaction_cost"],
        reward_scale=env_cfg["reward_scale"],
        reward_mode=env_cfg["reward_mode"],
        drawdown_penalty=env_cfg["drawdown_penalty"],
        risk_penalty_lambda=env_cfg["risk_penalty_lambda"],
        cov_window=env_cfg["cov_window"],
        action_blend=env_cfg["action_blend"],
        max_risky_weight=env_cfg["max_risky_weight"],
        turnover_cap=env_cfg["turnover_cap"],
        rf_daily=resolve_rf(dataset, config),
        random_start=bool(env_cfg["random_start"]) and is_train,
        episode_length=config["training"]["max_steps_per_episode"] if is_train else None,
        initial_cash=env_cfg["initial_cash"],
        seed=config["experiment"]["seed"],
    )


def _ensure_torch_available() -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on external environment
        raise ImportError(
            "torch is required to train or evaluate the SAC agent. Install project dependencies first."
        ) from exc
