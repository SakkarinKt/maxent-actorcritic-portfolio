import numpy as np
import pytest

from maxent_portfolio.replay import ReplayBuffer


def _fill(buffer: ReplayBuffer, count: int, state_dim: int = 3, action_dim: int = 2) -> None:
    for i in range(count):
        buffer.add(
            np.full(state_dim, float(i)),
            np.full(action_dim, float(i)),
            float(i),
            np.full(state_dim, float(i + 1)),
            done=(i % 5 == 0),
        )


def test_wraparound_overwrites_oldest():
    buffer = ReplayBuffer(capacity=8, seed=0)
    _fill(buffer, 12)
    assert len(buffer) == 8
    states, _, rewards, _, _ = buffer.sample(64)
    # entries 0-3 were overwritten by 8-11
    assert rewards.min() >= 4.0
    assert states.shape == (64, 3)


def test_sample_shapes_and_dtypes():
    buffer = ReplayBuffer(capacity=16, seed=0)
    _fill(buffer, 10)
    states, actions, rewards, next_states, dones = buffer.sample(4)
    assert states.shape == (4, 3)
    assert actions.shape == (4, 2)
    assert rewards.shape == (4, 1)
    assert next_states.shape == (4, 3)
    assert dones.shape == (4, 1)
    for array in (states, actions, rewards, next_states, dones):
        assert array.dtype == np.float32


def test_sampling_is_seed_deterministic():
    buffer_a = ReplayBuffer(capacity=32, seed=123)
    buffer_b = ReplayBuffer(capacity=32, seed=123)
    _fill(buffer_a, 20)
    _fill(buffer_b, 20)
    sample_a = buffer_a.sample(8)
    sample_b = buffer_b.sample(8)
    for left, right in zip(sample_a, sample_b, strict=True):
        assert np.array_equal(left, right)


def test_empty_buffer_raises():
    buffer = ReplayBuffer(capacity=4, seed=0)
    with pytest.raises(ValueError):
        buffer.sample(1)
