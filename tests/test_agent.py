import numpy as np
import pytest
import torch

from reinforcement_learning.agent import DQNAgent, QNetwork, ReplayBuffer
from reinforcement_learning.config import AgentConfig


def test_qnetwork_output_shape():
    net = QNetwork(7, 5, (16, 16))
    assert net(torch.zeros(3, 7)).shape == (3, 5)


def test_replay_buffer_copies_observations():
    """TradingEnv renvoie des vues mutables : le buffer doit stocker des copies."""
    buffer = ReplayBuffer(10, 3, np.random.default_rng(0))
    state = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    buffer.add(state, 1, 0.5, state, False)
    state[:] = -1
    np.testing.assert_array_equal(buffer.states[0], [1, 2, 3])


def test_replay_buffer_is_circular_and_samples_without_replacement():
    buffer = ReplayBuffer(5, 2, np.random.default_rng(0))
    for i in range(8):
        buffer.add(np.full(2, i), i % 3, float(i), np.full(2, i + 1), False)
    assert len(buffer) == 5
    assert sorted(buffer.rewards.tolist()) == [3, 4, 5, 6, 7]
    states, actions, rewards, _, dones = buffer.sample(5)
    assert states.shape == (5, 2) and actions.shape == rewards.shape == dones.shape == (5,)
    assert len(set(rewards.tolist())) == 5


def test_same_seed_gives_same_agent():
    a, b = DQNAgent(4, 3, seed=7), DQNAgent(4, 3, seed=7)
    for pa, pb in zip(a.q_network.parameters(), b.q_network.parameters(), strict=True):
        assert torch.equal(pa, pb)
    states = np.random.default_rng(0).normal(size=(20, 4))
    assert [a.choose_action(s) for s in states] == [b.choose_action(s) for s in states]


def test_choose_action_eval_is_greedy():
    agent = DQNAgent(4, 3, seed=0)
    state = np.ones(4, dtype=np.float32)
    assert agent.choose_action_eval(state) == int(np.argmax(agent.q_values(state)))
    agent.epsilon = 1.0  # l'exploration ne doit pas affecter l'évaluation
    assert len({agent.choose_action_eval(state) for _ in range(20)}) == 1


def test_epsilon_decay_has_floor():
    agent = DQNAgent(2, 2, AgentConfig(epsilon_decay=0.5, epsilon_min=0.1))
    for _ in range(10):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.1)


def _set_linear_q(agent: DQNAgent, online: np.ndarray, target: np.ndarray) -> None:
    """Réseaux à une couche linéaire Q(s) = W s, pour vérifier les cibles à la main."""
    agent.q_network = QNetwork(2, 2, ())
    agent.target_q_network = QNetwork(2, 2, ())
    with torch.no_grad():
        for net, w in ((agent.q_network, online), (agent.target_q_network, target)):
            net.net[0].weight.copy_(torch.tensor(w, dtype=torch.float32))
            net.net[0].bias.zero_()


def test_dqn_and_double_dqn_targets():
    next_state = torch.tensor([[1.0, 0.0]])
    reward, done = torch.tensor([1.0]), torch.tensor([0.0])
    online = np.array([[1.0, 0.0], [2.0, 0.0]])  # le réseau en ligne préfère l'action 1
    target = np.array([[5.0, 0.0], [3.0, 0.0]])  # le réseau cible préfère l'action 0
    dqn = DQNAgent(2, 2, AgentConfig(gamma=0.5))
    _set_linear_q(dqn, online, target)
    assert dqn.compute_targets(reward, next_state, done).item() == pytest.approx(1 + 0.5 * 5)
    ddqn = DQNAgent(2, 2, AgentConfig(gamma=0.5, double_dqn=True))
    _set_linear_q(ddqn, online, target)
    assert ddqn.compute_targets(reward, next_state, done).item() == pytest.approx(1 + 0.5 * 3)
    # État terminal : pas de bootstrap.
    assert dqn.compute_targets(reward, next_state, torch.tensor([1.0])).item() == pytest.approx(1.0)


def test_train_step_updates_and_syncs_target():
    cfg = AgentConfig(batch_size=8, learning_starts=8, target_update_freq=3, reward_scale=100.0)
    agent = DQNAgent(3, 2, cfg, seed=0)
    rng = np.random.default_rng(0)
    assert agent.train_step() is None  # buffer vide
    for _ in range(16):
        agent.store_experience(rng.normal(size=3), int(rng.integers(2)), 0.01, rng.normal(size=3), False)
    assert agent.replay_buffer.rewards[0] == pytest.approx(1.0)  # récompense x100
    before = [p.clone() for p in agent.q_network.parameters()]
    for _ in range(3):
        loss, q_mean = agent.train_step()
        assert np.isfinite(loss) and np.isfinite(q_mean)
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.q_network.parameters(), strict=True))
    for p_online, p_target in zip(agent.q_network.parameters(), agent.target_q_network.parameters(), strict=True):
        assert torch.equal(p_online, p_target)  # synchronisé après 3 mises à jour


def test_save_and_load_roundtrip(tmp_path):
    agent = DQNAgent(4, 3, AgentConfig(hidden_sizes=(8,), double_dqn=True), seed=3)
    agent.save(tmp_path / "m.pt")
    loaded = DQNAgent.load(tmp_path / "m.pt")
    state = np.arange(4, dtype=np.float32)
    np.testing.assert_allclose(agent.q_values(state), loaded.q_values(state))
    assert loaded.config == agent.config and loaded.epsilon == 0.0
