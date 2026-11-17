"""
BloonsEnv — o jogo (game.py) visto como um MDP para o agente.

Estado (vetor em [0, 1]):
    dinheiro, vidas, wave, torres usadas,
    "pode comprar?" para cada tipo de torre,
    grid[t, k] = 1 se há uma torre do tipo t na posição k

Ações (1 + T*K):
    0              -> iniciar a próxima wave
    1 + t*K + k    -> colocar uma torre do tipo t na posição k

Recompensa:
    ao fim de cada wave: -(vidas perdidas / vidas iniciais)
    ao vencer:           +WIN_REWARD
    colocar torre:       0  (o valor dela aparece nas waves seguintes)

Ações inválidas (posição ocupada, sem dinheiro, limite de torres) não são
permitidas: o agente escolhe só entre as ações de valid_action_mask().
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config.rules import MAX_TOWERS, START_CASH, START_LIVES, WAVE_BONUS, WIN_REWARD
from config.towers import TOWERS
from config.waves import WAVES
from game import CANDIDATES, Tower, simulate_wave


class BloonsEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.K = len(CANDIDATES)        # posições candidatas
        self.T = len(TOWERS)            # tipos de torre
        self.action_space = spaces.Discrete(1 + self.T * self.K)
        n_obs = 4 + self.T + self.T * self.K
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_obs,), dtype=np.float32)

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.cash = START_CASH
        self.lives = START_LIVES
        self.wave = 0                                   # waves já jogadas
        self.towers = []
        self.grid = np.zeros((self.T, self.K), dtype=bool)
        return self._obs(), self._info()

    def step(self, action):
        if action == 0:
            return self._play_wave()

        t, k = self.decode(action)
        assert self.valid_action_mask()[action], f"ação inválida: {TOWERS[t].name}@{k}"
        self.cash -= TOWERS[t].cost
        self.grid[t, k] = True
        self.towers.append(Tower(t, TOWERS[t], k, CANDIDATES[k]))
        return self._obs(), 0.0, False, False, self._info()

    def _play_wave(self):
        leaked, popped = simulate_wave(WAVES[self.wave], self.towers)
        lost = min(leaked, self.lives)
        self.lives -= lost
        self.wave += 1
        self.cash += popped + WAVE_BONUS + self.wave    # $1 por camada + bônus

        reward = -lost / START_LIVES
        won = self.wave == len(WAVES) and self.lives > 0
        if won:
            reward += WIN_REWARD
        terminated = self.lives == 0 or self.wave == len(WAVES)
        return self._obs(), reward, terminated, False, self._info(leaked=leaked)

    # ------------------------------------------------------------------ #
    def decode(self, action):
        """Ação > 0 -> (tipo de torre, posição)."""
        return divmod(action - 1, self.K)

    def encode(self, t, k):
        return 1 + t * self.K + k

    def valid_action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True                                  # iniciar a wave: sempre pode
        if len(self.towers) < MAX_TOWERS:
            free = ~self.grid.any(axis=0)               # posição sem nenhuma torre
            for t, tower in enumerate(TOWERS):
                if self.cash >= tower.cost:
                    mask[1 + t * self.K: 1 + (t + 1) * self.K] = free
        return mask

    def _obs(self):
        glob = [min(self.cash / 2000, 1.0), self.lives / START_LIVES,
                self.wave / len(WAVES), len(self.towers) / MAX_TOWERS]
        can_buy = [float(self.cash >= t.cost) for t in TOWERS]
        return np.concatenate([glob, can_buy, self.grid.ravel()]).astype(np.float32)

    def _info(self, **extra):
        return {"cash": self.cash, "lives": self.lives, "wave": self.wave,
                "won": self.wave == len(WAVES) and self.lives > 0, **extra}
