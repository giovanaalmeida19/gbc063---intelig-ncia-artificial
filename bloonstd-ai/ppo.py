"""
PPO (Proximal Policy Optimization) com máscara de ações.

Ideia em uma frase: em vez de aprender Q(s, a) e escolher o argmax (DQN),
o PPO aprende DIRETAMENTE a política π(a|s) e um crítico V(s), e atualiza a
política sem deixá-la mudar demais de uma vez (o "clip").

Ciclo do PPO (on-policy):
    1. coletar N passos com a política ATUAL       -> RolloutBuffer
    2. calcular vantagens com GAE                   -> compute_gae()
    3. fazer K épocas de minibatches nesses dados   -> Agent.update()
    4. jogar os dados fora (eles já são "velhos") e voltar ao 1

Interface igual à do Agent do DQN, para o evaluate.py funcionar igual:
    agent.act(obs, mask) -> ação gulosa (avaliação)
    agent.save(path) / agent.load(path)

Os comentários "TODO n" apontam para as lacunas do esqueleto e para os
slides da apresentação "DQN e PPO do zero".
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

MASK_VALUE = -1e9           # logit das ações inválidas (−inf daria NaN na entropia)


def layer(n_in, n_out, gain):
    """Linear com inicialização ortogonal (TODO 3)."""
    lin = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(lin.weight, gain)
    nn.init.zeros_(lin.bias)
    return lin


# --------------------------------------------------------------------------- #
#  Rede: ator (política) e crítico (valor)
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    """
    Duas redes pequenas, lado a lado:
        actor  -> logits (um número por ação, antes do softmax)
        critic -> V(s)   ("quanto de recompensa espero daqui")

    Separadas (e não com corpo compartilhado) porque a perda do crítico tem
    escala bem diferente da do ator neste jogo: as recompensas são minúsculas
    (−vidas/150) e um corpo compartilhado deixaria uma atrapalhar a outra.
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        g = np.sqrt(2)
        # TODO 1–3: corpos com Tanh, cabeças com ganhos 0.01 (ator) e 1 (crítico)
        self.actor = nn.Sequential(
            layer(state_dim, hidden_dim, g), nn.Tanh(),
            layer(hidden_dim, hidden_dim, g), nn.Tanh(),
            layer(hidden_dim, action_dim, 0.01))        # política começa quase uniforme
        self.critic = nn.Sequential(
            layer(state_dim, hidden_dim, g), nn.Tanh(),
            layer(hidden_dim, hidden_dim, g), nn.Tanh(),
            layer(hidden_dim, 1, 1.0))

    def forward(self, x):
        return self.actor(x), self.critic(x).squeeze(-1)

    def dist(self, obs, mask):
        """Distribuição só sobre as ações VÁLIDAS (TODO 4–5)."""
        logits, value = self(obs)
        logits = logits.masked_fill(~mask, MASK_VALUE)
        return Categorical(logits=logits), value


# --------------------------------------------------------------------------- #
#  Buffer de um rollout
# --------------------------------------------------------------------------- #
class RolloutBuffer:
    """
    Guarda N passos seguidos. Diferente do ReplayBuffer do DQN:
        - tamanho fixo, enche e esvazia a cada atualização (on-policy)
        - guarda log π_old(a|s) e V(s) do momento da coleta
        - guarda a MÁSCARA: na atualização a distribuição é recalculada com a
          mesma máscara, senão a razão π_new/π_old fica errada
    """
    def __init__(self, n_steps, state_dim, action_dim):
        self.obs = np.zeros((n_steps, state_dim), dtype=np.float32)
        self.masks = np.zeros((n_steps, action_dim), dtype=bool)
        self.actions = np.zeros(n_steps, dtype=np.int64)
        self.logprobs = np.zeros(n_steps, dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.dones = np.zeros(n_steps, dtype=np.float32)    # 1 se o episódio acabou NESTE passo
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.i = 0

    def add(self, obs, mask, action, logprob, reward, done, value):   # TODO 6
        i = self.i
        self.obs[i], self.masks[i], self.actions[i] = obs, mask, action
        self.logprobs[i], self.rewards[i], self.dones[i], self.values[i] = logprob, reward, done, value
        self.i += 1

    def full(self):
        return self.i == len(self.rewards)

    def clear(self):
        self.i = 0


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """
    GAE — Generalized Advantage Estimation (TODO 7–8).

        δ_t = r_t + γ · V(s_{t+1}) · (1 - done_t) - V(s_t)       surpresa de 1 passo
        A_t = δ_t + γλ · (1 - done_t) · A_{t+1}                  de trás para frente
        R_t = A_t + V(s_t)                                       alvo do crítico

    (1 - done_t) corta o futuro quando a partida acabou: depois de perder ou
    vencer não há "próximo estado", e a culpa não vaza para a partida seguinte
    que está no mesmo rollout.
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


# --------------------------------------------------------------------------- #
#  Agente
# --------------------------------------------------------------------------- #
class Agent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=4, minibatch=256, vf_coef=0.5, ent_coef=0.01,
                 max_grad_norm=0.5):
        self.net = ActorCritic(state_dim, action_dim)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatch = epochs, minibatch
        self.vf_coef, self.ent_coef, self.max_grad_norm = vf_coef, ent_coef, max_grad_norm

    @staticmethod
    def _t(obs, mask):
        return (torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0))

    @torch.no_grad()
    def step(self, obs, mask):
        """COLETA: sorteia uma ação (a exploração do PPO vem daqui) (TODO 9).
        Devolve (ação, log π(a|s), V(s))."""
        dist, value = self.net.dist(*self._t(obs, mask))
        a = dist.sample()
        return a.item(), dist.log_prob(a).item(), value.item()

    @torch.no_grad()
    def act(self, obs, mask):
        """AVALIAÇÃO: a ação mais provável (TODO 10)."""
        dist, _ = self.net.dist(*self._t(obs, mask))
        return int(dist.probs.argmax())

    @torch.no_grad()
    def probs_and_value(self, obs, mask):
        """Para análise: π(·|s) e V(s)."""
        dist, value = self.net.dist(*self._t(obs, mask))
        return dist.probs.squeeze(0).numpy(), value.item()

    @torch.no_grad()
    def value(self, obs):
        return self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[1].item()

    def update(self, buf, last_value):
        """
            ratio   = exp(logp_new - logp_old)
            L_clip  = -mean( min(ratio · A, clip(ratio, 1-ε, 1+ε) · A) )
            L_value = mean( (V(s) - R)^2 )
            L_ent   = -mean( entropia )
            loss    = L_clip + vf_coef · L_value + ent_coef · L_ent
        Devolve as estatísticas médias da atualização (TODO 15).
        """
        adv, ret = compute_gae(buf.rewards, buf.values, buf.dones, last_value,
                               self.gamma, self.lam)
        obs = torch.as_tensor(buf.obs)
        masks = torch.as_tensor(buf.masks)
        actions = torch.as_tensor(buf.actions)
        old_logp = torch.as_tensor(buf.logprobs)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)

        stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
        n = len(actions)
        for _ in range(self.epochs):
            for idx in torch.randperm(n).split(self.minibatch):
                a = adv_t[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)                       # TODO 11
                dist, value = self.net.dist(obs[idx], masks[idx])          # TODO 12
                logp = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(logp - old_logp[idx])                    # TODO 13
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((value - ret_t[idx]) ** 2).mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.opt.zero_grad()                                       # TODO 14
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():                                      # TODO 15
                    stats["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > self.clip).float().mean().item())
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())

        out = {k: float(np.mean(v)) for k, v in stats.items()}
        # variância explicada: 1 = o crítico prevê o retorno perfeitamente; ≤ 0 = inútil
        var = np.var(ret)
        out["explained_var"] = float(1 - np.var(ret - buf.values) / var) if var > 1e-12 else 0.0
        return out, adv, ret

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
