"""
Compara o DQN com políticas de referência.  Uso:  py evaluate.py

Uma política é uma função (env, obs) -> ação.
"""
import os
import random

import numpy as np

from config.towers import TOWERS
from config.waves import WAVES
from dqn import Agent
from env import BloonsEnv

MODEL = "runs/dqn_best.pt"
RANDOM_EPISODES = 30        # só o aleatório varia; o resto é determinístico


def random_policy(env, obs):
    """Ação válida qualquer."""
    return int(random.choice(np.flatnonzero(env.valid_action_mask())))


def first_free(env, obs):
    """Heurística: coloca a primeira torre da lista (Dart) na primeira posição livre."""
    mask = env.valid_action_mask()
    for k in range(env.K):
        if mask[env.encode(0, k)]:
            return env.encode(0, k)
    return 0


def dqn_policy(model_path=MODEL):
    env = BloonsEnv()
    agent = Agent(env.observation_space.shape[0], env.action_space.n)
    agent.load(model_path)
    return lambda env, obs: agent.act(obs, env.valid_action_mask())


def play(policy, seed=0):
    """Joga uma partida. Devolve (env no estado final, recompensa total, info)."""
    random.seed(seed)
    env = BloonsEnv()
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, done, _, info = env.step(policy(env, obs))
        total += r
    return env, total, info


def policies():
    pols = {"Aleatório": random_policy, "Primeiro livre": first_free}
    if os.path.exists(MODEL):
        pols["DQN"] = dqn_policy()
    else:
        print(f"{MODEL} não encontrado (rode py train.py): avaliando só as referências.")
    return pols


def main():
    print(f"{'Política':15s} | {'Recompensa':>10s} | {'Waves':>5s} | {'Vidas':>5s} | "
          f"{'Vitórias':>8s} | torres")
    print("-" * 75)
    for name, policy in policies().items():
        n = RANDOM_EPISODES if policy is random_policy else 1
        games = [play(policy, seed) for seed in range(n)]
        rewards = [g[1] for g in games]
        lives = [g[2]["lives"] for g in games]
        waves = [len(WAVES) if g[2]["won"] else g[2]["wave"] - 1 for g in games]
        wins = [g[2]["won"] for g in games]
        env = games[0][0]
        towers = ", ".join(f"{TOWERS[t.kind].name}@{t.cand + 1}" for t in env.towers)
        print(f"{name:15s} | {np.mean(rewards):10.3f} | {np.mean(waves):5.1f} | "
              f"{np.mean(lives):5.1f} | {np.mean(wins):8.0%} | {towers}")


if __name__ == "__main__":
    main()
