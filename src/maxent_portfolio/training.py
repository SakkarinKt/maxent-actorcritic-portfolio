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
    base = Path(experiment["output_dir"]) / f"{experiment['name']}-{timestamp()}-seed{experiment['seed']}"
    return ensure_dir(base)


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

    training_rows: list[dict] = []
    episodes = config["training"]["episodes"]
    max_steps = config["training"]["max_steps_per_episode"]
    best_validation_metric = -np.inf
    best_validation_metrics: dict[str, float] | None = None
    best_episode = -1
    selection_metric = config["training"].get("selection_metric", "sharpe")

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

        metrics = compute_metrics(
            np.asarray(episode_returns, dtype=np.float32), np.asarray(episode_turnover, dtype=np.float32)
        )
        row = {"episode": episode, "episode_reward": episode_reward, **metrics}
        if update_metrics is not None:
            row.update(update_metrics)
        training_rows.append(row)

        if (episode + 1) % config["training"]["checkpoint_every"] == 0:
            agent.save(run_dir / "checkpoints" / f"episode_{episode + 1}.pt")

        if (episode + 1) % config["training"].get("eval_every", 1) == 0:
            validation_metrics = evaluate_agent(agent, val_env)
            row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
            current_metric = float(validation_metrics.get(selection_metric, -np.inf))
            if current_metric > best_validation_metric:
                best_validation_metric = current_metric
                best_validation_metrics = validation_metrics
                best_episode = episode + 1
                agent.save(run_dir / "checkpoints" / "best_validation.pt")

        pd.DataFrame(training_rows).to_csv(run_dir / "training_metrics.csv", index=False)
        logger.info(
            "episode %d/%d reward=%.4f sharpe=%.3f val_sharpe=%s",
            episode + 1,
            episodes,
            episode_reward,
            metrics.get("sharpe", float("nan")),
            f"{row.get('validation_sharpe'):.3f}" if row.get("validation_sharpe") is not None else "n/a",
        )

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
        "best_validation": best_validation_metrics or validation_metrics,
        "best_episode": best_episode if best_episode > 0 else episodes,
        "selection_metric": selection_metric,
        "benchmarks": benchmark_metrics,
    }
    save_json(results, run_dir / "results.json")
    return results


def evaluate_saved_model(config: dict, checkpoint_path: str | Path) -> dict:
    _ensure_torch_available()
    seed = config["experiment"]["seed"]
    set_seed(seed)

    dataset = prepare_dataset(config)
    test_env = make_env(dataset, config, split="test")
    policy = NumpyActorPolicy.from_checkpoint(checkpoint_path)
    return evaluate_agent(policy, test_env)


def evaluate_agent(agent: SACAgent, env: PortfolioEnv) -> dict[str, float]:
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


class NumpyActorPolicy:
    def __init__(self, actor_state: dict[str, np.ndarray]) -> None:
        self.actor_state = actor_state

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path) -> NumpyActorPolicy:
        import torch

        payload = torch.load(checkpoint_path, map_location="cpu")
        actor_state = {key: value.detach().cpu().numpy().astype(np.float32) for key, value in payload["actor"].items()}
        return cls(actor_state)

    def act(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        hidden = self._linear(state.astype(np.float32), "backbone.model.0")
        hidden = np.maximum(hidden, 0.0)
        hidden = self._linear(hidden, "backbone.model.2")
        hidden = np.maximum(hidden, 0.0)
        hidden = self._linear(hidden, "backbone.model.4")
        hidden = np.maximum(hidden, 0.0)
        mean = self._linear(hidden, "mean")
        return _softmax(np.tanh(mean)).astype(np.float32)

    def _linear(self, inputs: np.ndarray, prefix: str) -> np.ndarray:
        weights = self.actor_state[f"{prefix}.weight"]
        bias = self.actor_state[f"{prefix}.bias"]
        return inputs @ weights.T + bias


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / np.clip(exp_values.sum(), a_min=1e-8, a_max=None)


def make_env(dataset: DatasetBundle, config: dict, split: str) -> PortfolioEnv:
    env_cfg = config["environment"]
    return PortfolioEnv(
        features=dataset.features,
        returns=dataset.returns,
        tickers=dataset.tickers,
        split_index=dataset.splits[split],
        window_size=env_cfg["window_size"],
        transaction_cost=env_cfg["transaction_cost"],
        risk_penalty=env_cfg["risk_penalty"],
        reward_scale=env_cfg.get("reward_scale", 1.0),
        reward_mode=env_cfg.get("reward_mode", "log_return"),
        drawdown_penalty=env_cfg.get("drawdown_penalty", 0.0),
        action_blend=env_cfg.get("action_blend", 1.0),
        max_risky_weight=env_cfg.get("max_risky_weight", 1.0),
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
