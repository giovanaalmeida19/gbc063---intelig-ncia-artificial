"""
Balões. Cada balão é uma pilha de CAMADAS: estourar uma camada troca o balão
pelos seus filhos (azul -> vermelho; preto -> 2 rosas).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    name: str
    speed: float            # velocidade relativa ao vermelho
    rbe: int                # vidas perdidas se o balão vazar
    child: int | None = None  # índice da camada de baixo (None = estoura de vez)
    n_children: int = 1
    immune_to: tuple = ()   # tipos de dano que não estouram esta camada


VERMELHO, AZUL, VERDE, AMARELO, ROSA, PRETO = range(6)

LAYERS = [
    Layer("vermelho", speed=1.0, rbe=1),
    Layer("azul",     speed=1.4, rbe=2,  child=VERMELHO),
    Layer("verde",    speed=1.8, rbe=3,  child=AZUL),
    Layer("amarelo",  speed=3.2, rbe=4,  child=VERDE),
    Layer("rosa",     speed=3.5, rbe=5,  child=AMARELO),
    Layer("preto",    speed=1.8, rbe=11, child=ROSA, n_children=2, immune_to=("explosion",)),
]

# nome usado nas waves -> (camada inicial, regenerativo?)
BLOON_TYPES = {
    "vermelho": (VERMELHO, False), "azul": (AZUL, False), "verde": (VERDE, False),
    "amarelo": (AMARELO, False), "rosa": (ROSA, False), "preto": (PRETO, False),
    "amarelo_regen": (AMARELO, True),
}

BASE_SPEED = 0.004      # distância por tick do vermelho (em larguras de mapa)
REGEN_INTERVAL = 60     # ticks para um regenerativo recuperar 1 camada
CHILD_SPACING = 0.01    # distância entre filhos quando um balão vira vários
