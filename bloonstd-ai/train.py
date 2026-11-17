"""
Treina o DQN.  Uso:  py train.py

O ciclo de cada passo:
    1. o agente olha o estado e escolhe uma ação (ε-greedy)
    2. o ambiente executa e devolve recompensa e próximo estado
    3. a transição vai para o replay buffer
    4. a cada TRAIN_EVERY passos, a rede treina com um lote aleatório do buffer
    5. a cada TARGET_UPDATE passos, a rede-alvo recebe uma cópia da rede

Saídas em runs/:
    log.csv        uma linha por episódio (curva de aprendizado)
    dqn_best.pt    rede que foi melhor nas avaliações periódicas
    dqn_final.pt   rede no fim do treino
"""
import csv
import os
import random

import numpy as np
import torch

from dqn import Agent, ReplayBuffer
from env import BloonsEnv

TOTAL_STEPS = 100_000
LR = 1e-3
GAMMA = 0.99                # quanto o futuro vale (0.99: quase tanto quanto o presente)
BATCH_SIZE = 64
BUFFER_SIZE = 50_000
LEARNING_STARTS = 1_000     # passos só coletando experiência antes de treinar
TRAIN_EVERY = 4
TARGET_UPDATE = 500
EPS_START, EPS_END = 1.0, 0.05
EPS_DECAY_STEPS = 30_000    # ε cai linearmente de EPS_START a EPS_END nesses passos
EVAL_EVERY = 50             # episódios entre avaliações (sem exploração)
SEED = 0


def epsilon_at(step):
    frac = min(step / EPS_DECAY_STEPS, 1.0)
    return EPS_START + frac * (EPS_END - EPS_START)


def play_greedy(agent, env):
    """Uma partida sem exploração. O jogo é determinístico, então 1 basta."""
    obs, info = env.reset()
    total, done = 0.0, False
    while not done:
        obs, r, done, _, info = env.step(agent.act(obs, env.valid_action_mask()))
        total += r
    return total, info


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    os.makedirs("runs", exist_ok=True)

    env, eval_env = BloonsEnv(), BloonsEnv()
    agent = Agent(env.observation_space.shape[0], env.action_space.n, LR, GAMMA)
    buffer = ReplayBuffer(BUFFER_SIZE)
    print(f"estado: {env.observation_space.shape[0]} valores | ações: {env.action_space.n} "
          f"({env.T} torres x {env.K} posições + iniciar wave)")

    log = open("runs/log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "step", "reward", "lives", "waves", "won", "epsilon"])

    step, episode, best = 0, 0, -np.inf
    while step < TOTAL_STEPS:
        obs, info = env.reset()
        mask = env.valid_action_mask()
        total, done = 0.0, False

        while not done:
            eps = epsilon_at(step)
            action = agent.act(obs, mask, eps)                          # 1
            next_obs, reward, done, _, info = env.step(action)          # 2
            next_mask = env.valid_action_mask()
            buffer.push(obs, action, reward, next_obs, next_mask, done) # 3
            obs, mask = next_obs, next_mask
            total += reward
            step += 1

            if step >= LEARNING_STARTS and step % TRAIN_EVERY == 0:    # 4
                agent.learn(buffer.sample(BATCH_SIZE))
            if step % TARGET_UPDATE == 0:                               # 5
                agent.sync_target()

        episode += 1
        writer.writerow([episode, step, round(total, 4), info["lives"], info["wave"],
                         int(info["won"]), round(eps, 3)])

        if episode % EVAL_EVERY == 0:
            score, ev = play_greedy(agent, eval_env)
            if score > best:
                best = score
                agent.save("runs/dqn_best.pt")
            print(f"ep {episode:5d} | passo {step:6d} | ε {eps:.2f} | avaliação: "
                  f"recompensa {score:+.3f}, vidas {ev['lives']:3d}, "
                  f"{'venceu' if ev['won'] else 'perdeu na wave ' + str(ev['wave'])}"
                  f"{'  <- melhor' if score == best else ''}")
            log.flush()

    agent.save("runs/dqn_final.pt")
    log.close()
    print("Treino concluído: runs/dqn_best.pt, runs/dqn_final.pt, runs/log.csv")


if __name__ == "__main__":
    main()
