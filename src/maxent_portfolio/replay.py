"""Uniform replay buffer backed by preallocated numpy arrays."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 7) -> None:
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.size = 0
        self._states: np.ndarray | None = None
        self._actions: np.ndarray | None = None
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_states: np.ndarray | None = None
        self._dones = np.zeros(capacity, dtype=np.float32)

    def _allocate(self, state: np.ndarray, action: np.ndarray) -> None:
        self._states = np.zeros((self.capacity, state.shape[-1]), dtype=np.float32)
        self._actions = np.zeros((self.capacity, action.shape[-1]), dtype=np.float32)
        self._next_states = np.zeros((self.capacity, state.shape[-1]), dtype=np.float32)

    def add(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        state = np.asarray(state, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        if self._states is None:
            self._allocate(state, action)
        assert self._states is not None and self._actions is not None and self._next_states is not None
        index = self.position
        self._states[index] = state
        self._actions[index] = action
        self._rewards[index] = reward
        self._next_states[index] = next_state
        self._dones[index] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        assert self._states is not None and self._actions is not None and self._next_states is not None
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            self._states[indices],
            self._actions[indices],
            self._rewards[indices].reshape(-1, 1),
            self._next_states[indices],
            self._dones[indices].reshape(-1, 1),
        )

    def __len__(self) -> int:
        return self.size
