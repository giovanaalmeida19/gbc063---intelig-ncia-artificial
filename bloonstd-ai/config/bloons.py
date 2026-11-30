"""
Balões. Cada balão é uma pilha de CAMADAS: estourar uma camada troca o balão
pelos seus filhos (blue -> red; black -> 2 pinks).

Camadas com `hp > 1` (cerâmica, MOAB) aguentam vários pontos de dano antes de
estourar; o dano que sobra passa para o primeiro filho.

Imunidades seguem o BTD6: cada camada tem PROPRIEDADES (lead, black, white,
purple) e cada tipo de dano não fere certas propriedades (DAMAGE_TYPES).
"frozen" é uma propriedade temporária, dada pelo efeito de congelar.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    name: str
    speed: float            # velocidade relativa ao red
    rbe: int                # vidas perdidas se o balão vazar
    child: int | None = None  # índice da camada de baixo (None = estoura de vez)
    n_children: int = 1
    props: tuple = ()       # propriedades do BTD6: "lead", "black", "white", "purple"
    hp: int = 1             # dano para estourar a camada
    moab: bool = False      # classe MOAB (não congela/cola sem upgrade específico)
    fortify: int = 0        # multiplicador de HP se Fortified (0 = não pode ser Fortified)


RED, BLUE, GREEN, YELLOW, PINK, BLACK, WHITE, PURPLE, LEAD, ZEBRA, RAINBOW, CERAMIC, MOAB, BFB, ZOMG = range(15)

LAYERS = [
    Layer("red",        speed=1.0, rbe=1),
    Layer("blue",       speed=1.4, rbe=2,  child=RED),
    Layer("green",      speed=1.8, rbe=3,  child=BLUE),
    Layer("yellow",     speed=3.2, rbe=4,  child=GREEN),
    Layer("pink",       speed=3.5, rbe=5,  child=YELLOW),
    Layer("black",      speed=1.8, rbe=11, child=PINK, n_children=2, props=("black",)),
    Layer("white",      speed=2.0, rbe=11, child=PINK, n_children=2, props=("white",)),
    Layer("purple",     speed=3.0, rbe=11, child=PINK, n_children=2, props=("purple",)),
    Layer("lead",       speed=1.0, rbe=23, child=BLACK, n_children=2, props=("lead",), fortify=4),
    Layer("zebra",      speed=1.8, rbe=23, child=BLACK, n_children=2, props=("black", "white")),
    Layer("rainbow",    speed=2.2, rbe=47, child=ZEBRA, n_children=2),
    Layer("ceramic",    speed=2.5, rbe=104, child=RAINBOW, n_children=2, hp=10, fortify=2),
    Layer("moab",       speed=1.0,  rbe=616,   child=CERAMIC, n_children=4, hp=200,  moab=True, fortify=2),
    Layer("bfb",        speed=0.25, rbe=3164,  child=MOAB,    n_children=4, hp=700,  moab=True, fortify=2),
    Layer("zomg",       speed=0.18, rbe=16656, child=BFB,     n_children=4, hp=4000, moab=True, fortify=2),
]

# Tipo de dano -> propriedades que ele NÃO fere (bit flags internos do BTD6:
# Lead 1, Black 2, White 4, Purple 8, Frozen 16; "glass" não existe aqui).
DAMAGE_TYPES = {
    "normal":    (),
    "acid":      (),
    "shatter":   ("lead",),
    "explosion": ("black",),
    "glacier":   ("white",),
    "cold":      ("lead", "white"),
    "fire":      ("purple",),
    "frigid":    ("purple", "white"),
    "sharp":     ("lead", "frozen"),
    "plasma":    ("purple",),
    "energy":    ("lead", "purple"),
}

# Fortified (BTD6): Lead com 4x HP, Ceramic e classe MOAB com 2x. Um MOAB-class
# Fortified solta filhos Fortified; Lead e Ceramic Fortified soltam filhos normais.

# nome usado nas waves -> (camada inicial, regenerativo, camuflagem, fortified)
# Todos os combos: [camo_][regen_][fortified_]<nome>, ex.: "camo_regen_fortified_ceramic".
# (fortified_ só existe para lead, ceramic, moab, bfb e zomg)
BLOON_TYPES = {}
for _i, _layer in enumerate(LAYERS):
    for _camo in (False, True):
        for _regen in (False, True):
            for _fort in ((False, True) if _layer.fortify else (False,)):
                _name = ("camo_" * _camo + "regen_" * _regen + "fortified_" * _fort + _layer.name)
                BLOON_TYPES[_name] = (_i, _regen, _camo, _fort)

BASE_SPEED = 0.004      # distância por tick do red (em larguras de mapa)
REGEN_INTERVAL = 60     # ticks para um regenerativo recuperar 1 camada
CHILD_SPACING = 0.01    # distância entre filhos quando um balão vira vários
