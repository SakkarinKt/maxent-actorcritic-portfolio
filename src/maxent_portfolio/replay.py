from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: float


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 7) -> None:
        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        transitions = [self.buffer[idx] for idx in batch]
        states = np.stack([t.state for t in transitions])
        actions = np.stack([t.action for t in transitions])
        rewards = np.asarray([t.reward for t in transitions], dtype=np.float32).reshape(-1, 1)
        next_states = np.stack([t.next_state for t in transitions])
        dones = np.asarray([t.done for t in transitions], dtype=np.float32).reshape(-1, 1)
        return states, actions, rewards, next_states, dones
