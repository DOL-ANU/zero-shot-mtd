"""
train_ppo.py - Step 4: sanity check. Train a plain flat-MLP PPO agent (Stable-Baselines3)
on ONE fixed graph and compare it with the baselines from mtd_sim.py.

This is NOT the GNN agent. It only checks that the environment and reward are learnable.
If PPO cannot beat the static baseline here, fix the simulator before building the GNN.

Install:  pip install gymnasium stable-baselines3 torch
Run:      python train_ppo.py

NOTE: written without being able to run Stable-Baselines3 in my environment, so treat it
as untested. If it errors, paste the traceback and it can be fixed quickly.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from mtd_sim import MTDEnv, make_graph, evaluate, BASELINES

ATTACKER = "staged"
GRAPH = make_graph("enterprise", 20, seed=1)      # one fixed training graph
TEST_GRAPHS = [make_graph("enterprise", 20, seed=s) for s in (900, 901, 902)]  # same size, different graphs


class FlatMTDEnv(gym.Env):
    """Flattens the graph observation so a plain MLP can use it. Fixed number of hosts only."""

    def __init__(self, graph, attacker):
        super().__init__()
        self.env = MTDEnv(graph, attacker)
        n = self.env.n
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n * 4,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.env.n_actions)
        self._mask = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed)
        self._mask = info["action_mask"]
        return obs["x"].flatten(), {}

    def step(self, action):
        a = int(action)
        if not self._mask[a]:          # masked (too-recent) action is treated as no-op
            a = 0
        obs, r, done, trunc, info = self.env.step(a)
        self._mask = info["action_mask"]
        return obs["x"].flatten(), float(r), done, trunc, {}


def ppo_policy(model):
    """Wrap the trained model so it can be scored by evaluate() like the baselines."""
    def pol(obs, info, env, rng):
        a, _ = model.predict(obs["x"].flatten(), deterministic=True)
        a = int(a)
        return a if info["action_mask"][a] else 0
    return pol


if __name__ == "__main__":
    env = FlatMTDEnv(GRAPH, ATTACKER)
    model = PPO("MlpPolicy", env, learning_rate=3e-4, gamma=0.99, n_steps=1024,
                batch_size=128, n_epochs=4, verbose=1, seed=0)
    model.learn(total_timesteps=200_000)

    seeds = range(5)
    print(f"\nAttacker: {ATTACKER}. Training graph: enterprise n=20. Test: 3 unseen graphs, same size")
    for name, pol in list(BASELINES.items()) + [("ppo_flat", ppo_policy(model))]:
        r = evaluate(pol, TEST_GRAPHS, ATTACKER, seeds)
        # mtd_sim.py reports total episode movement cost per host.  The
        # newer simulator variant reports cost_per_host_step and budget_ok,
        # but those fields are not present in the current mtd_sim.py.
        print(f"{name:<10} return {r['return'][0]:>9.1f} +/- {r['return'][1]:>6.1f}   "
            f"cost/host {r['cost_per_host'][0]:.4f} +/- {r['cost_per_host'][1]:.4f}")
