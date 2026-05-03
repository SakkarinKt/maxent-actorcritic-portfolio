from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .benchmarks import run_benchmark_suite
from .data import DatasetBundle, persist_splits, prepare_dataset
from .env import PortfolioEnv
from .metrics import compute_metrics
from .sac import SACAgent, SACConfig
from .utils import ensure_dir, save_json, serialize_config, set_seed, timestamp


def build_run_dir(config: Dict) -> Path:
    experiment = config["experiment"]
    base = Path(experiment["output_dir"]) / f"{experiment['name']}-{timestamp()}-seed{experiment['seed']}"
    return ensure_dir(base)


def train_experiment(config: Dict) -> Dict:
    _ensure_torch_available()
    seed = config["experiment"]["seed"]
    set_seed(seed)
    run_dir = build_run_dir(config)
    serialize_config(config, run_dir / "config.json")

    dataset = prepare_dataset(config)
    persist_splits(dataset, run_dir / "dataset")

    train_env = make_env(dataset, config, split="train")
    val_env = make_env(dataset, config, split="val")

    sac_config = SACConfig(
        state_dim=train_env.observation_space.shape[0],
        action_dim=train_env.action_space.shape[0],
        hidden_dim=config["agent"]["hidden_dim"],
        gamma=config["agent"]["gamma"],
        tau=config["agent"]["tau"],
        actor_lr=config["agent"]["actor_lr"],
        critic_lr=config["agent"]["critic_lr"],
        alpha_lr=config["agent"]["alpha_lr"],
        alpha=config["agent"]["alpha"],
        batch_size=config["agent"]["batch_size"],
        replay_size=config["agent"]["replay_size"],
        warmup_steps=config["agent"]["warmup_steps"],
        updates_per_step=config["agent"]["updates_per_step"],
        entropy_tuning=config["agent"]["entropy_tuning"],
        target_entropy_scale=config["agent"]["target_entropy_scale"],
        device=config["training"]["device"],
    )
    log_dir = run_dir / "tensorboard" if config["training"].get("tensorboard", False) else None
    agent = SACAgent(sac_config, seed=seed, log_dir=log_dir)

    training_rows: List[Dict] = []
    episodes = config["training"]["episodes"]
    max_steps = config["training"]["max_steps_per_episode"]

    for episode in range(episodes):
        state, _ = train_env.reset(seed=seed + episode)
        episode_reward = 0.0
        episode_returns = []
        episode_turnover = []

        for _ in range(max_steps):
            action = agent.act(state, deterministic=False)
            next_state, reward, terminated, truncated, info = train_env.step(action)
            done = terminated or truncated
            agent.replay_buffer.add(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            episode_returns.append(info["portfolio_return"])
            episode_turnover.append(info["turnover"])

            for _ in range(config["agent"]["updates_per_step"]):
                update_metrics = agent.update()

            if done:
                break

        metrics = compute_metrics(np.asarray(episode_returns, dtype=np.float32), np.asarray(episode_turnover, dtype=np.float32))
        row = {"episode": episode, "episode_reward": episode_reward, **metrics}
        if update_metrics is not None:
            row.update(update_metrics)
        training_rows.append(row)

        if (episode + 1) % config["training"]["checkpoint_every"] == 0:
            agent.save(run_dir / "checkpoints" / f"episode_{episode + 1}.pt")

    training_df = pd.DataFrame(training_rows)
    training_df.to_csv(run_dir / "training_metrics.csv", index=False)

    validation_metrics = evaluate_agent(agent, val_env)
    benchmark_metrics = run_benchmark_suite(
        dataset.returns.loc[dataset.splits["test"], dataset.tickers],
        rebalance_frequency=config["benchmarks"]["periodic_rebalance_frequency"],
        seed=seed,
    )
    results = {
        "run_dir": str(run_dir),
        "validation": validation_metrics,
        "benchmarks": benchmark_metrics,
    }
    save_json(results, run_dir / "results.json")
    return results


def evaluate_saved_model(config: Dict, checkpoint_path: str | Path) -> Dict:
    _ensure_torch_available()
    seed = config["experiment"]["seed"]
    set_seed(seed)

    dataset = prepare_dataset(config)
    test_env = make_env(dataset, config, split="test")
    sac_config = SACConfig(
        state_dim=test_env.observation_space.shape[0],
        action_dim=test_env.action_space.shape[0],
        hidden_dim=config["agent"]["hidden_dim"],
        gamma=config["agent"]["gamma"],
        tau=config["agent"]["tau"],
        actor_lr=config["agent"]["actor_lr"],
        critic_lr=config["agent"]["critic_lr"],
        alpha_lr=config["agent"]["alpha_lr"],
        alpha=config["agent"]["alpha"],
        batch_size=config["agent"]["batch_size"],
        replay_size=config["agent"]["replay_size"],
        warmup_steps=config["agent"]["warmup_steps"],
        updates_per_step=config["agent"]["updates_per_step"],
        entropy_tuning=config["agent"]["entropy_tuning"],
        target_entropy_scale=config["agent"]["target_entropy_scale"],
        device=config["training"]["device"],
    )
    agent = SACAgent(sac_config, seed=seed)
    agent.load(checkpoint_path)
    return evaluate_agent(agent, test_env)


def evaluate_agent(agent: SACAgent, env: PortfolioEnv) -> Dict[str, float]:
    state, _ = env.reset()
    returns = []
    turnover = []
    while True:
        action = agent.act(state, deterministic=True)
        next_state, _, terminated, truncated, info = env.step(action)
        returns.append(info["portfolio_return"])
        turnover.append(info["turnover"])
        state = next_state
        if terminated or truncated:
            break
    return compute_metrics(np.asarray(returns, dtype=np.float32), np.asarray(turnover, dtype=np.float32))


def make_env(dataset: DatasetBundle, config: Dict, split: str) -> PortfolioEnv:
    env_cfg = config["environment"]
    return PortfolioEnv(
        features=dataset.features,
        returns=dataset.returns,
        tickers=dataset.tickers,
        split_index=dataset.splits[split],
        window_size=env_cfg["window_size"],
        transaction_cost=env_cfg["transaction_cost"],
        risk_penalty=env_cfg["risk_penalty"],
        initial_cash=env_cfg["initial_cash"],
        seed=config["experiment"]["seed"],
    )


def _ensure_torch_available() -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on external environment
        raise ImportError("torch is required to train or evaluate the SAC agent. Install project dependencies first.") from exc
