"""
Mapa Monkey Meadow.

Waypoints em frações do print do jogo: x = fração da LARGURA, y = fração da ALTURA.
Confira em resultados.png (painel do mapa) ou desenhe sobre um print em plots.py.
"""

WAYPOINTS = [
    (0.00, 0.45), (0.55, 0.45), (0.55, 0.25), (0.35, 0.25), (0.35, 0.75),
    (0.15, 0.75), (0.15, 0.55), (0.70, 0.55), (0.70, 0.28), (0.80, 0.28),
    (0.80, 0.70), (0.50, 0.70), (0.50, 1.00),
]
ASPECT = 1.0                # altura / largura do print (ex.: 1000 / 1437)
TRACK_HALF_WIDTH = 0.035    # meia largura da estrada (fração da largura)

# --- calibração: converter unidades do jogo para fração do mapa e ticks ---
# No print, o alcance do Dart (raio 32 na wiki) mediu 458 px de diâmetro
# num mapa de 1437 px de largura -> o mapa tem ~200.8 unidades de largura.
MAP_WIDTH_UNITS = 1437 / (458 / 2 / 32)
RED_CROSS_SECONDS = 33.2    # tempo do vermelho para atravessar o mapa (Medium)
