"""
Compara o DQN e o PPO com políticas de referência.  Uso:  py evaluate.py

Uma política é uma função (env, obs) -> ação.
"""
import os
import random

import numpy as np

from config.upgrades import upgrade_cost
from config.waves import WAVES
from dqn import Agent
from ppo import Agent as PPOAgent
from env import BloonsEnv

MODEL = "runs/dqn_best.pt"
PPO_MODEL = "runs/ppo_best.pt"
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


def first_free_upgrades(env, obs):
    """Heurística: Dart na primeira posição livre; sem espaço, compra a evolução
    válida mais barata. Mostra o que as evoluções valem sem aprendizado."""
    action = first_free(env, obs)
    if action:
        return action
    mask = env.valid_action_mask()
    ups = [a for a in np.flatnonzero(mask) if a >= env.upgrade_offset]
    if not ups:
        return 0
    def cost(a):
        k, p = env.decode_upgrade(a)
        tower = env.at[k]
        return upgrade_cost(tower.base.name, tower.levels, p)
    return int(min(ups, key=cost))


def dqn_policy(model_path=MODEL):
    env = BloonsEnv()
    agent = Agent(env.observation_space.shape[0], env.action_space.n)
    agent.load(model_path)
    return lambda env, obs: agent.act(obs, env.valid_action_mask())


def ppo_policy(model_path=PPO_MODEL):
    env = BloonsEnv()
    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n)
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
        try:
            pols["DQN"] = dqn_policy()
        except RuntimeError:        # rede treinada com outro tamanho de estado/ações
            print(f"{MODEL} é de uma versão antiga do ambiente (sem evoluções): "
                  f"retreine com py train.py.")
    else:
        print(f"{MODEL} não encontrado (rode py train.py): avaliando só as referências.")
    if os.path.exists(PPO_MODEL):
        pols["PPO"] = ppo_policy()
    else:
        print(f"{PPO_MODEL} não encontrado (rode py train_ppo.py).")
    pols["Livre + evoluções"] = first_free_upgrades
    return pols


def main():
    print(f"{'Política':18s} | {'Recompensa':>10s} | {'Waves':>5s} | {'Vidas':>5s} | "
          f"{'Vitórias':>8s} | torres")
    print("-" * 90)
    for name, policy in policies().items():
        n = RANDOM_EPISODES if policy is random_policy else 1
        games = [play(policy, seed) for seed in range(n)]
        rewards = [g[1] for g in games]
        lives = [g[2]["lives"] for g in games]
        waves = [len(WAVES) if g[2]["won"] else g[2]["wave"] - 1 for g in games]
        wins = [g[2]["won"] for g in games]
        env = games[0][0]
        towers = ", ".join(f"{t.base.name} {'-'.join(map(str, t.levels))}@{t.cand + 1}"
                           for t in env.towers)
        print(f"{name:18s} | {np.mean(rewards):10.3f} | {np.mean(waves):5.1f} | "
              f"{np.mean(lives):5.1f} | {np.mean(wins):8.0%} | {towers}")


if __name__ == "__main__":
    main()
