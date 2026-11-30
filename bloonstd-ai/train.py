"""
Treina o DQN.  Uso:  py train.py [seed]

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
    dqn_step<N>.pt checkpoints a cada CHECKPOINT_EVERY passos (para a análise)
"""
import csv
import os
import random
import sys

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
CHECKPOINT_EVERY = 10_000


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


def kind_of(env, action):
    if action == 0:
        return "start"
    return "upgrade" if action >= env.upgrade_offset else "place"


def main(seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.makedirs("runs", exist_ok=True)
    tag = "" if seed == 0 else f"_seed{seed}"

    env, eval_env = BloonsEnv(), BloonsEnv()
    agent = Agent(env.observation_space.shape[0], env.action_space.n, LR, GAMMA)
    buffer = ReplayBuffer(BUFFER_SIZE)
    print(f"estado: {env.observation_space.shape[0]} valores | ações: {env.action_space.n} "
          f"(iniciar wave + {env.T} torres x {env.K} posições + 3 caminhos x {env.K} evoluções)")

    log = open(f"runs/log{tag}.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "step", "reward", "lives", "waves", "won", "epsilon",
                     "n_place", "n_upgrade", "n_start", "cash", "loss"])
    agent.save(f"runs/dqn_step0{tag}.pt")

    step, episode, best = 0, 0, -np.inf
    while step < TOTAL_STEPS:
        obs, info = env.reset(seed=seed if episode == 0 else None)
        mask = env.valid_action_mask()
        total, done = 0.0, False
        counts, losses = {"place": 0, "upgrade": 0, "start": 0}, []

        while not done:
            eps = epsilon_at(step)
            action = agent.act(obs, mask, eps)                          # 1
            next_obs, reward, done, _, info = env.step(action)          # 2
            next_mask = env.valid_action_mask()
            buffer.push(obs, action, reward, next_obs, next_mask, done) # 3
            obs, mask = next_obs, next_mask
            total += reward
            step += 1
            counts[kind_of(env, action)] += 1

            if step >= LEARNING_STARTS and step % TRAIN_EVERY == 0:    # 4
                losses.append(agent.learn(buffer.sample(BATCH_SIZE)))
            if step % TARGET_UPDATE == 0:                               # 5
                agent.sync_target()
            if step % CHECKPOINT_EVERY == 0:
                agent.save(f"runs/dqn_step{step}{tag}.pt")

        episode += 1
        writer.writerow([episode, step, round(total, 4), info["lives"], info["wave"],
                         int(info["won"]), round(eps, 3), counts["place"], counts["upgrade"],
                         counts["start"], info["cash"],
                         round(float(np.mean(losses)), 6) if losses else ""])

        if episode % EVAL_EVERY == 0:
            score, ev = play_greedy(agent, eval_env)
            if score > best:
                best = score
                agent.save(f"runs/dqn_best{tag}.pt")
            print(f"ep {episode:5d} | passo {step:6d} | ε {eps:.2f} | avaliação: "
                  f"recompensa {score:+.3f}, vidas {ev['lives']:3d}, "
                  f"{'venceu' if ev['won'] else 'perdeu na wave ' + str(ev['wave'])}"
                  f"{'  <- melhor' if score == best else ''}")
            log.flush()

    agent.save(f"runs/dqn_final{tag}.pt")
    log.close()
    print(f"Treino concluído: runs/dqn_best{tag}.pt, runs/dqn_final{tag}.pt, runs/log{tag}.csv")


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
