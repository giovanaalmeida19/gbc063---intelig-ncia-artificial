"""
BloonsEnv — o jogo (game.py) visto como um MDP para o agente.

Estado (vetor em [0, 1]):
    dinheiro (linear e log), vidas, wave, torres usadas,
    "pode comprar?" para cada tipo de torre,
    grid[t, k]   = 1 se há uma torre do tipo t na posição k
    levels[k, p] = tier do caminho p da torre na posição k (/5)
    up_ok[k, p]  = 1 se dá para evoluir esse caminho agora (crosspath e dinheiro)

Ações (1 + T*K + 3*K):
    0                  -> iniciar a próxima wave
    1 + t*K + k        -> colocar uma torre do tipo t na posição k
    1 + T*K + 3*k + p  -> evoluir o caminho p (0, 1, 2) da torre na posição k

Recompensa:
    ao fim de cada wave: -(vidas perdidas / vidas iniciais)
    ao vencer:           +WIN_REWARD
    colocar/evoluir:     0  (o valor aparece nas waves seguintes)

Ações inválidas (posição ocupada, sem dinheiro, limite de torres, crosspath
proibido, tier 5 já comprado) não são permitidas: o agente escolhe só entre
as ações de valid_action_mask().
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config.rules import MAX_TOWERS, START_CASH, START_LIVES, WAVE_BONUS, WIN_REWARD
from config.towers import TOWERS
from config.upgrades import MAX_TIER, can_upgrade, upgrade_cost
from config.waves import WAVES
from game import CANDIDATES, Tower, simulate_wave

N_PATHS = 3
CASH_LOG_SCALE = np.log1p(60_000)       # ~ preço de um tier 5


class BloonsEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.K = len(CANDIDATES)        # posições candidatas
        self.T = len(TOWERS)            # tipos de torre
        self.upgrade_offset = 1 + self.T * self.K
        self.action_space = spaces.Discrete(self.upgrade_offset + N_PATHS * self.K)
        n_obs = 5 + self.T + self.T * self.K + 2 * N_PATHS * self.K
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_obs,), dtype=np.float32)

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.cash = START_CASH
        self.lives = START_LIVES
        self.wave = 0                                   # waves já jogadas
        self.towers = []
        self.at = {}                                    # posição -> Tower
        self.grid = np.zeros((self.T, self.K), dtype=bool)
        return self._obs(), self._info()

    def step(self, action):
        if action == 0:
            return self._play_wave()

        assert self.valid_action_mask()[action], f"ação inválida: {self.describe_action(action)}"
        if action >= self.upgrade_offset:
            k, p = self.decode_upgrade(action)
            tower = self.at[k]
            self.cash -= upgrade_cost(tower.base.name, tower.levels, p)
            tower.upgrade(p)
        else:
            t, k = self.decode(action)
            self.cash -= TOWERS[t].cost
            self.grid[t, k] = True
            tower = Tower(t, TOWERS[t], k, CANDIDATES[k])
            self.towers.append(tower)
            self.at[k] = tower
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
        """Ação de colocar -> (tipo de torre, posição)."""
        return divmod(action - 1, self.K)

    def encode(self, t, k):
        return 1 + t * self.K + k

    def decode_upgrade(self, action):
        """Ação de evoluir -> (posição, caminho)."""
        return divmod(action - self.upgrade_offset, N_PATHS)

    def encode_upgrade(self, k, p):
        return self.upgrade_offset + N_PATHS * k + p

    def describe_action(self, action):
        if action == 0:
            return "iniciar wave"
        if action >= self.upgrade_offset:
            k, p = self.decode_upgrade(action)
            return f"evoluir caminho {p + 1} da posição {k + 1}"
        t, k = self.decode(action)
        return f"colocar {TOWERS[t].name} na posição {k + 1}"

    def _upgrade_ok(self):
        ok = np.zeros((self.K, N_PATHS), dtype=bool)
        for k, tower in self.at.items():
            for p in range(N_PATHS):
                if can_upgrade(tower.levels, p):
                    ok[k, p] = self.cash >= upgrade_cost(tower.base.name, tower.levels, p)
        return ok

    def valid_action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True                                  # iniciar a wave: sempre pode
        if len(self.towers) < MAX_TOWERS:
            free = ~self.grid.any(axis=0)               # posição sem nenhuma torre
            for t, tower in enumerate(TOWERS):
                if self.cash >= tower.cost:
                    mask[1 + t * self.K: 1 + (t + 1) * self.K] = free
        mask[self.upgrade_offset:] = self._upgrade_ok().ravel()
        return mask

    def _obs(self):
        levels = np.zeros((self.K, N_PATHS), dtype=np.float32)
        for k, tower in self.at.items():
            levels[k] = np.array(tower.levels) / MAX_TIER
        glob = [min(self.cash / 2000, 1.0), min(np.log1p(self.cash) / CASH_LOG_SCALE, 1.0),
                self.lives / START_LIVES, self.wave / len(WAVES), len(self.towers) / MAX_TOWERS]
        can_buy = [float(self.cash >= t.cost) for t in TOWERS]
        return np.concatenate([glob, can_buy, self.grid.ravel(), levels.ravel(),
                               self._upgrade_ok().ravel()]).astype(np.float32)

    def _info(self, **extra):
        return {"cash": self.cash, "lives": self.lives, "wave": self.wave,
                "won": self.wave == len(WAVES) and self.lives > 0, **extra}
