"""
Torres — valores da wiki do BTD6 (Medium, 0-0-0), em UNIDADES DO JOGO.
game.py converte para as unidades da simulação (fração do mapa e ticks).
As evoluções (3 caminhos x 5 tiers) estão em config/upgrades.py.

Um acerto de torre faz duas coisas:
    1. dano   -> tira `damage` de HP (+ bônus contra cerâmica, MOAB, ...)
    2. efeito -> aplica status no balão que sobrou (congelar, colar, ...)

O agente treina com TODAS as torres desta lista. Para adicionar uma torre,
crie a constante, coloque em TOWERS e registre os caminhos em upgrades.py.
"""
from dataclasses import dataclass

INF = 10 ** 6               # "infinito" para camadas e durações


@dataclass(frozen=True)
class Effect:
    name: str               # mesmo nome não acumula (só troca por um de `level` maior)
    duration: float         # segundos
    speed_mult: float = 1.0 # 0 = parado, 0.5 = metade da velocidade
    layers: int = 1         # por quantas camadas o efeito passa quando o balão estoura
    level: int = 1          # cola mais forte substitui a mais fraca
    frozen: bool = False    # dá a propriedade "frozen" (sharp não fere congelados)
    moab_speed_mult: float | None = None  # None: não pega em MOAB
    moab_duration: float | None = None    # None: mesma duração
    vulnerable: int = 0     # dano extra que o balão recebe de qualquer fonte
    strip_immunity: bool = False          # qualquer tipo de dano fere (Embrittlement)
    dot_damage: int = 0     # dano ao longo do tempo (Corrosive Glue)
    dot_interval: float = 0.0
    dot_bonus: tuple = ()   # (("ceramic", 2), ("moab", 4))
    stun_on_pop: tuple | None = None      # (pierce, segundos, raio): Relentless Glue


@dataclass(frozen=True)
class Attack:
    """Ataque secundário disparado junto com o principal (frag, cluster, shards).
    Usa o alcance da torre, ou o mapa inteiro se `global_range`."""
    pierce: int = 1
    damage: int = 1
    damage_type: str = "sharp"
    bonus: tuple = ()       # dano extra por tag: "ceramic", "moab", "lead", "frozen"
    effects: tuple = ()
    every: int = 1          # dispara 1 a cada `every` ataques (Icicles: 25%)
    global_range: bool = False
    camo_detection: bool = False
    hits_moab: bool = True
    hits_frozen: bool = True
    decamo: bool = False    # tira camo e regen de quem acerta
    projectiles: int = 1
    shots: int = 1


@dataclass(frozen=True)
class Ability:
    """Habilidade ativada automaticamente quando fica pronta e tem alvo.
        global    -> `attack` em todos os balões do mapa (Snowstorm, Glue Strike);
                     com `repeat` > 0, repete a cada `repeat` s por `duration` s
        assassin  -> `damage` no MOAB mais forte (MOAB Assassin/Eliminator)
        transform -> esta e até `count`-1 Dart Monkeys viram Super Monkeys
                     por `duration` s (Super/Plasma Monkey Fan Club)
        blitz     -> quando balões vazariam, estoura tudo (Bomb Blitz)"""
    name: str
    kind: str
    cooldown: float
    attack: Attack | None = None
    damage: int = 0
    duration: float = 0.0
    repeat: float = 0.0
    count: int = 1
    super_cooldown: float = 0.06
    super_range: float = 40
    super_damage: int = 1
    super_pierce: int = 2
    super_type: str = "sharp"


@dataclass(frozen=True)
class Tower:
    name: str
    cost: int
    range: float            # raio do alcance (unidades do jogo)
    attack_speed: float     # segundos entre ataques
    projectiles: int = 1    # >1: projéteis espalhados em 360°, cada um numa "fatia"
    shots: int = 1          # projéteis seguidos no mesmo alvo (Triple Shot)
    pierce: int = 1         # balões atingidos por projétil
    damage: int = 1         # dano por acerto
    damage_type: str = "sharp"
    bonus: tuple = ()       # (("ceramic", 3), ("moab", 15), ...)
    effects: tuple = ()     # Effect aplicados em quem é atingido
    camo_detection: bool = False
    hits_moab: bool = True
    hits_frozen: bool = True
    decamo: bool = False
    crit_every: int = 0     # a cada N ataques, o dano vira `crit_damage`
    crit_damage: int = 0
    extra: tuple = ()       # Attack secundários
    aura: tuple | None = None   # (raio, mult, mult em MOAB ou None, pega camo?)
    ability: Ability | None = None


DART = Tower("dart", cost=200, range=32, attack_speed=0.95, pierce=2)

BOMB = Tower("bomb_shooter", cost=375, range=40, attack_speed=1.5, damage=1, pierce=22,
             damage_type="explosion")

# Ice: dano "cold" (não fere lead/white) e não mira congelados nem MOABs
ICE = Tower("ice", cost=400, range=20, attack_speed=2.4, pierce=40, damage_type="cold",
            hits_moab=False, hits_frozen=False,
            effects=(Effect("freeze", duration=1.5, speed_mult=0.0, layers=2, frozen=True),))

# Sem dano: deixa o balão a 50% da velocidade; a cola passa para 3 camadas
GLUE = Tower("glue", cost=225, range=46, attack_speed=1.0, damage=0, damage_type="acid",
             hits_moab=False,
             effects=(Effect("glue", duration=11.0, speed_mult=0.5, layers=3),))

TOWERS = [DART, BOMB, ICE, GLUE]
