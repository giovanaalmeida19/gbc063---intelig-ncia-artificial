"""
DQN em PyTorch: a rede, o replay buffer e o agente.

Ideia: a rede aprende Q(s, a) = recompensa total esperada se, no estado s,
eu fizer a ação a e depois jogar bem. Para jogar, basta escolher argmax_a Q(s, a).

Ela aprende com a equação de Bellman:
    Q(s, a)  ≈  r + γ · Q(s', melhor ação em s')
o lado direito é o "alvo" (o que Q deveria valer) e o erro entre os dois é a loss.
"""
import random
from collections import deque

import numpy as np
import torch
from torch import nn


class DQN(nn.Module):
    """Rede: estado -> um valor Q para cada ação."""

    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = nn.functional.relu(self.fc1(x))
        return self.fc2(x)


class ReplayBuffer:
    """Guarda as últimas transições (s, a, r, s', máscara de s', fim?).
    Treinar com amostras aleatórias daqui quebra a correlação entre passos
    seguidos da mesma partida."""

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, next_mask, done):
        self.memory.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, batch_size):
        obs, actions, rewards, next_obs, next_masks, dones = zip(*random.sample(self.memory, batch_size))
        return (torch.tensor(np.array(obs)),
                torch.tensor(actions),
                torch.tensor(rewards, dtype=torch.float32),
                torch.tensor(np.array(next_obs)),
                torch.tensor(np.array(next_masks)),
                torch.tensor(dones, dtype=torch.float32))

    def __len__(self):
        return len(self.memory)


class Agent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99):
        self.gamma = gamma
        self.q = DQN(state_dim, action_dim)          # rede que treina
        self.target = DQN(state_dim, action_dim)     # cópia "congelada" usada no alvo
        self.sync_target()
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)

    def act(self, obs, mask, epsilon=0.0):
        """ε-greedy, escolhendo só entre ações válidas (mask)."""
        if random.random() < epsilon:
            return int(random.choice(np.flatnonzero(mask)))      # explora
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs))
        q[~torch.as_tensor(mask)] = -float("inf")                 # ignora inválidas
        return int(q.argmax())                                   # explota

    def learn(self, batch):
        obs, actions, rewards, next_obs, next_masks, dones = batch

        # Q(s, a) da ação que foi realmente tomada
        q_pred = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # alvo: r + γ · Q(s', a*)   (se o jogo acabou, só r)
        with torch.no_grad():
            # Double DQN: a rede que treina ESCOLHE a* (só entre ações válidas)...
            next_q = self.q(next_obs).masked_fill(~next_masks, -float("inf"))
            best = next_q.argmax(dim=1, keepdim=True)
            # ...e a rede-alvo AVALIA. Usar a mesma rede para as duas coisas
            # superestima Q (o max de estimativas com ruído é tendencioso para cima).
            q_next = self.target(next_obs).gather(1, best).squeeze(1)
            target = rewards + self.gamma * q_next * (1 - dones)

        loss = nn.functional.smooth_l1_loss(q_pred, target)      # Huber: robusta a outliers
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path))
        self.sync_target()
