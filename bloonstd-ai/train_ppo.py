"""
Treina o PPO.  Uso:  py train_ppo.py [seed]

O ciclo:
    1. coletar N_STEPS passos sorteando ações da política atual
    2. quando o rollout enche: GAE + EPOCHS épocas de minibatches (agent.update)
    3. esvaziar o rollout e voltar ao 1

Saídas em runs/ (mesmo formato do DQN, para comparar no mesmo gráfico):
    ppo_log.csv          uma linha por episódio
    ppo_updates.csv      uma linha por atualização (KL, clip, entropia, ...)
    ppo_best.pt          melhor rede nas avaliações periódicas
    ppo_final.pt         rede no fim
    ppo_step<N>.pt       checkpoints a cada CHECKPOINT_EVERY passos

Regra de ouro da comparação: o eixo x é o NÚMERO DE PASSOS NO AMBIENTE,
o orçamento que os dois algoritmos gastam igual.
"""
import csv
import os
import random
import sys

import numpy as np
import torch

from env import BloonsEnv
from ppo import Agent, RolloutBuffer

TOTAL_STEPS = 100_000       # o MESMO do train.py do DQN
N_STEPS = 2048              # passos por rollout (antes de cada atualização)
LR = 3e-4
GAMMA = 0.99
LAM = 0.95
CLIP = 0.2
EPOCHS = 4
MINIBATCH = 256
ENT_COEF = 0.01
EVAL_EVERY = 50             # episódios entre avaliações gulosas (igual ao DQN)
CHECKPOINT_EVERY = 10_000


def play_greedy(agent, env):
    """Uma partida sem sorteio. O jogo é determinístico, então 1 basta."""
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
    state_dim, action_dim = env.observation_space.shape[0], env.action_space.n
    agent = Agent(state_dim, action_dim, lr=LR, gamma=GAMMA, lam=LAM, clip=CLIP,
                  epochs=EPOCHS, minibatch=MINIBATCH, ent_coef=ENT_COEF)
    buf = RolloutBuffer(N_STEPS, state_dim, action_dim)

    log = open(f"runs/ppo_log{tag}.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "step", "reward", "lives", "waves", "won",
                     "n_place", "n_upgrade", "n_start", "cash"])
    ulog = open(f"runs/ppo_updates{tag}.csv", "w", newline="")
    uwriter = csv.writer(ulog)
    ucols = ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "explained_var"]
    uwriter.writerow(["update", "step"] + ucols)

    obs, info = env.reset(seed=seed)
    ep_reward, episode, best, n_updates = 0.0, 0, -np.inf, 0
    counts = {"place": 0, "upgrade": 0, "start": 0}
    agent.save(f"runs/ppo_step0{tag}.pt")

    for step in range(1, TOTAL_STEPS + 1):
        mask = env.valid_action_mask()
        action, logp, value = agent.step(obs, mask)                       # A
        next_obs, reward, term, trunc, info = env.step(action)            # B
        done = term or trunc
        # aqui o env nunca trunca; num env com limite de tempo, o certo seria
        # NÃO marcar done no trunc e fazer bootstrap com V(next_obs)
        buf.add(obs, mask, action, logp, reward, float(term), value)       # C
        ep_reward += reward
        counts[kind_of(env, action)] += 1

        if done:                                                           # D
            episode += 1
            writer.writerow([episode, step, round(ep_reward, 4), info["lives"], info["wave"],
                             int(info["won"]), counts["place"], counts["upgrade"],
                             counts["start"], info["cash"]])
            if episode % EVAL_EVERY == 0:
                score, ev = play_greedy(agent, eval_env)
                tagbest = ""
                if score > best:
                    best, tagbest = score, "  <- melhor"
                    agent.save(f"runs/ppo_best{tag}.pt")
                print(f"ep {episode:5d} | passo {step:6d} | avaliação: recompensa {score:+.3f}, "
                      f"vidas {ev['lives']:3d}, "
                      f"{'venceu' if ev['won'] else 'perdeu na wave ' + str(ev['wave'])}{tagbest}")
                log.flush()
            obs, info = env.reset()
            ep_reward = 0.0
            counts = {"place": 0, "upgrade": 0, "start": 0}
        else:
            obs = next_obs

        if buf.full():                                                     # E
            last_value = 0.0 if done else agent.value(obs)
            stats, _, _ = agent.update(buf, last_value)
            buf.clear()
            n_updates += 1
            uwriter.writerow([n_updates, step] + [round(stats[k], 5) for k in ucols])
            ulog.flush()
            print(f"   update {n_updates:3d} | KL {stats['approx_kl']:.4f} | clip "
                  f"{stats['clip_frac']:.2f} | entropia {stats['entropy']:.2f} | "
                  f"var. explicada {stats['explained_var']:+.2f}")

        if step % CHECKPOINT_EVERY == 0:
            agent.save(f"runs/ppo_step{step}{tag}.pt")

    agent.save(f"runs/ppo_final{tag}.pt")
    log.close(); ulog.close()
    print(f"Treino concluído: runs/ppo_best{tag}.pt, runs/ppo_final{tag}.pt, runs/ppo_log{tag}.csv")


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
