"""Regras da partida, recompensa e posições candidatas para torres."""

START_CASH = 650
START_LIVES = 150
WAVE_BONUS = 100            # dinheiro ao fim de cada wave (+ número da wave)
SPAWN_INTERVAL = 8          # ticks entre balões consecutivos
MAX_TICKS_PER_WAVE = 20_000 # trava de segurança contra laço infinito
MAX_TOWERS = 6
TOWER_RADIUS = 0.025        # "tamanho" da torre (evita sobreposição)

# Recompensa: -(vidas perdidas na wave / START_LIVES) e +WIN_REWARD se vencer.
# Perder todas as vidas custa -1 no total, o mesmo peso da vitória.
WIN_REWARD = 1.0

# Posições candidatas: amostras dos dois lados do caminho
CANDIDATES_ALONG = 30       # amostras ao longo do caminho (antes do filtro)
CANDIDATE_OFFSET = 0.07     # distância do centro da estrada
