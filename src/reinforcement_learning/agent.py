"""Agent DQN / Double DQN (Sessions 2 du cours : TD3) adapté à Gym Trading Env."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from .config import AgentConfig


class QNetwork(nn.Module):
    """MLP : état -> Q(s, a) pour chaque position discrète (architecture du TD3 par défaut)."""

    def __init__(self, state_size: int, n_actions: int, hidden_sizes: tuple[int, ...] = (64, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        in_size = state_size
        for size in hidden_sizes:
            layers += [nn.Linear(in_size, size), nn.ReLU()]
            in_size = size
        layers.append(nn.Linear(in_size, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ReplayBuffer:
    """Buffer circulaire NumPy.

    Les observations sont copiées à l'insertion : TradingEnv renvoie une *vue* sur son tableau
    interne d'observations, dont les features dynamiques sont réécrites lors des épisodes
    suivants. Stocker la référence (comme `deque.append(state)` dans le TD) corromprait le buffer.
    """

    def __init__(self, capacity: int, state_size: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, state, action: int, reward: float, next_state, done: bool) -> None:
        i = self.pos
        self.states[i] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.next_states[i] = np.asarray(next_state, dtype=np.float32).reshape(-1)
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Échantillonne sans remise (comme dans le TD3)."""
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


class DQNAgent:
    """DQN avec replay buffer et réseau cible ; Double DQN si `config.double_dqn`."""

    def __init__(self, state_size: int, n_actions: int, config: AgentConfig | None = None, seed: int = 0):
        self.config = config or AgentConfig()
        self.state_size = int(state_size)
        self.n_actions = int(n_actions)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        # Petit MLP : le CPU est plus rapide que MPS/CUDA pour des batchs de 64.
        self.device = torch.device("cpu")

        cfg = self.config
        self.q_network = QNetwork(state_size, n_actions, cfg.hidden_sizes).to(self.device)
        self.target_q_network = QNetwork(state_size, n_actions, cfg.hidden_sizes).to(self.device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()
        if cfg.weight_decay > 0:
            self.optimizer = optim.AdamW(self.q_network.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=cfg.lr)
        self.replay_buffer = ReplayBuffer(cfg.buffer_size, state_size, self.rng)
        self.epsilon = cfg.epsilon_start
        self.step_count = 0  # transitions stockées
        self.update_count = 0  # mises à jour de gradient

    # ------------------------------------------------------------------ actions
    def _to_tensor(self, state) -> torch.Tensor:
        array = np.asarray(state, dtype=np.float32).reshape(1, -1)
        return torch.from_numpy(array).to(self.device)

    @torch.no_grad()
    def q_values(self, state) -> np.ndarray:
        return self.q_network(self._to_tensor(state)).cpu().numpy()[0]

    def choose_action(self, state) -> int:
        """Politique epsilon-greedy utilisée pendant l'entraînement."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(state)))

    def choose_action_eval(self, state) -> int:
        """Politique gloutonne (sans exploration) appelée par `evaluate_agent`."""
        return int(np.argmax(self.q_values(state)))

    # ---------------------------------------------------------------- learning
    def store_experience(self, state, action: int, reward: float, next_state, done: bool) -> None:
        self.replay_buffer.add(state, action, reward * self.config.reward_scale, next_state, done)
        self.step_count += 1

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)

    def compute_targets(self, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Cible TD : r + gamma * (1 - done) * Q_cible(s', a*)."""
        with torch.no_grad():
            if self.config.double_dqn:
                # Double DQN : le réseau en ligne choisit a*, le réseau cible l'évalue.
                next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_q_network(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_q_network(next_states).max(dim=1).values
            return rewards + self.config.gamma * (1.0 - dones) * next_q

    def train_step(self) -> tuple[float, float] | None:
        """Une mise à jour ; renvoie (loss, Q moyen) ou None si aucune mise à jour."""
        cfg = self.config
        if len(self.replay_buffer) < max(cfg.batch_size, cfg.learning_starts):
            return None
        if self.step_count % cfg.train_freq != 0:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(cfg.batch_size)
        states_t = torch.from_numpy(states)
        actions_t = torch.from_numpy(actions)
        rewards_t = torch.from_numpy(rewards)
        next_states_t = torch.from_numpy(next_states)
        dones_t = torch.from_numpy(dones)

        current_q = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        target_q = self.compute_targets(rewards_t, next_states_t, dones_t)
        if cfg.loss == "huber":
            loss = F.smooth_l1_loss(current_q, target_q)
        else:
            loss = F.mse_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if cfg.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.q_network.parameters(), cfg.grad_clip)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % cfg.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
        return float(loss.item()), float(current_q.mean().item())

    # ----------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        torch.save(self.q_network.state_dict(), path)
        meta = {
            "state_size": self.state_size,
            "n_actions": self.n_actions,
            "seed": self.seed,
            "config": asdict(self.config),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> DQNAgent:
        meta = json.loads(path.with_suffix(".json").read_text())
        config = dict(meta["config"])
        config["hidden_sizes"] = tuple(config["hidden_sizes"])
        agent = cls(meta["state_size"], meta["n_actions"], AgentConfig(**config), seed=meta["seed"])
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        agent.q_network.load_state_dict(state_dict)
        agent.target_q_network.load_state_dict(state_dict)
        agent.epsilon = 0.0
        return agent


class EnsembleAgent:
    """Ensemble de DQN entraînés avec des seeds différents : action = argmax de la moyenne des Q.

    Évite de choisir un seed (ou un checkpoint) sur une fenêtre de validation bruitée."""

    def __init__(self, agents: list[DQNAgent]):
        if not agents:
            raise ValueError("EnsembleAgent needs at least one agent")
        self.agents = agents

    def q_values(self, state) -> np.ndarray:
        return np.mean([agent.q_values(state) for agent in self.agents], axis=0)

    def choose_action_eval(self, state) -> int:
        return int(np.argmax(self.q_values(state)))

    @classmethod
    def load(cls, paths: list[Path]) -> EnsembleAgent:
        return cls([DQNAgent.load(path) for path in paths])
