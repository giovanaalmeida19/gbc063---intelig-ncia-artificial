"""
Evoluções das torres — BTD6 (Medium), 3 caminhos x 5 tiers.
Fontes: Blooncyclopedia (bloonswiki.com, Stats:<torre> (BTD6), v54–56) e
Bloons Wiki (Fandom) onde a primeira não tinha o número.

Cada evolução é uma função  Tower -> Tower.  build_spec() monta a torre
a partir dos níveis (a, b, c):

    1. aplica o caminho PRINCIPAL (o de maior tier) do tier 1 ao topo;
       tiers 3+ costumam FIXAR valores (são o total da wiki para x-0-0);
    2. aplica os outros caminhos (tier <= 2), que só SOMAM/MULTIPLICAM
       por cima — é assim que o crosspath funciona no jogo.

Regra de crosspath do BTD6: no máximo dois caminhos com upgrade, e só um
deles passa do tier 2 (ex.: 5-2-0, 0-2-4; nunca 3-3-0 ou 1-1-1).

Simplificações (a simulação não tem projéteis, só "acerta os `pierce` balões
mais avançados no alcance"):
    - raio de explosão, velocidade de projétil, pushback e ricochete: ignorados
    - frags/clusters/shards/mini-juggernauts viram Attack secundários com
      pierce = quantidade x pierce de cada um
    - crítico do Sharp Shooter/Crossbow Master: exatamente a cada N tiros
    - Icicles (25%): a cada 4 ataques
    - habilidades: usadas automaticamente quando ficam prontas
"""
from dataclasses import dataclass, replace
from typing import Callable

from config.bloons import DAMAGE_TYPES
from config.towers import INF, Ability, Attack, Effect, Tower

MAX_TIER = 5


@dataclass(frozen=True)
class Upgrade:
    name: str
    cost: int
    apply: Callable[[Tower], Tower]


# --------------------------------------------------------------------------- #
#  Helpers para escrever as evoluções
# --------------------------------------------------------------------------- #
def chain(*fns):
    def f(s):
        for fn in fns:
            s = fn(s)
        return s
    return f


def S(**kw):
    """Fixa campos (valores absolutos)."""
    return lambda s: replace(s, **kw)


def A(**kw):
    """Soma aos campos."""
    return lambda s: replace(s, **{k: getattr(s, k) + v for k, v in kw.items()})


def M(**kw):
    """Multiplica os campos."""
    return lambda s: replace(s, **{k: getattr(s, k) * v for k, v in kw.items()})


def widen(dtype):
    """Troca o tipo de dano só se o novo não for pior (Re-Freeze não deve
    rebaixar o "normal" do Super Brittle para "cold")."""
    def f(s):
        if set(DAMAGE_TYPES[dtype]) <= set(DAMAGE_TYPES[s.damage_type]):
            return replace(s, damage_type=dtype)
        return s
    return f


def bonus(**kw):
    """Fixa dano bônus por tag (ceramic=3, moab=15, ...)."""
    def f(s):
        d = dict(s.bonus)
        d.update(kw)
        return replace(s, bonus=tuple(d.items()))
    return f


def eff(name, fn):
    """Modifica o efeito `name` da torre com `fn(Effect) -> Effect`."""
    return lambda s: replace(s, effects=tuple(fn(e) if e.name == name else e
                                              for e in s.effects))


def eff_set(name, **kw):
    return eff(name, lambda e: replace(e, **kw))


def eff_add(name, **kw):
    return eff(name, lambda e: replace(e, **{k: getattr(e, k) + v for k, v in kw.items()}))


def eff_level(name, level):
    return eff(name, lambda e: replace(e, level=max(e.level, level)))


def add_effect(effect):
    return lambda s: replace(s, effects=s.effects + (effect,))


def add_extra(attack):
    return lambda s: replace(s, extra=s.extra + (attack,))


def map_extra(fn):
    return lambda s: replace(s, extra=tuple(fn(a) for a in s.extra))


# --------------------------------------------------------------------------- #
#  Dart Monkey
# --------------------------------------------------------------------------- #
DART_PATHS = (
    (   # Caminho 1 — pierce / Spike-o-pult
        Upgrade("Sharp Shots", 140, A(pierce=1)),
        Upgrade("Razor Sharp Shots", 200, A(pierce=2)),
        Upgrade("Spike-o-pult", 320, S(damage=2, pierce=18, range=36.8, attack_speed=1.15,
                                       damage_type="shatter")),          # pops frozen
        Upgrade("Juggernaut", 1800, chain(S(pierce=60, attack_speed=1.0, damage_type="normal"),
                                          bonus(ceramic=3, fortified=2))),  # pops lead
        Upgrade("Ultra-Juggernaut", 15000, chain(
            S(damage=5, pierce=210), bonus(ceramic=8, lead=20, fortified=5),
            # divide duas vezes em 6 bolas menores: dano 2 (+3 cerâmica), pierce 50 cada
            add_extra(Attack(pierce=6 * 50, damage=2, damage_type="normal",
                             bonus=(("ceramic", 3), ("fortified", 2)))))),
    ),
    (   # Caminho 2 — velocidade
        Upgrade("Quick Shots", 100, M(attack_speed=0.85)),
        Upgrade("Very Quick Shots", 190, M(attack_speed=0.67 / 0.85)),
        Upgrade("Triple Shot", 450, chain(S(shots=3), M(attack_speed=0.75))),
        Upgrade("Super Monkey Fan Club", 7200, S(ability=Ability(
            "Super Monkey Fan Club", "transform", cooldown=50, duration=15, count=10,
            super_cooldown=0.06, super_range=40, super_damage=1, super_pierce=2,
            super_type="sharp"))),
        Upgrade("Plasma Monkey Fan Club", 45000, S(ability=Ability(
            "Plasma Monkey Fan Club", "transform", cooldown=50, duration=15, count=20,
            super_cooldown=0.03, super_range=40, super_damage=2, super_pierce=5,
            super_type="plasma"))),
    ),
    (   # Caminho 3 — alcance / Crossbow
        Upgrade("Long Range Darts", 90, A(range=8)),
        Upgrade("Enhanced Eyesight", 200, chain(A(range=8), S(camo_detection=True))),
        Upgrade("Crossbow", 575, S(damage=3, pierce=4, range=60)),
        Upgrade("Sharp Shooter", 2050, S(damage=6, attack_speed=0.475,
                                         crit_every=10, crit_damage=50)),
        Upgrade("Crossbow Master", 21500, S(damage=8, pierce=8, attack_speed=0.2375, range=80,
                                            crit_every=5, crit_damage=80,
                                            damage_type="normal")),
    ),
)

# --------------------------------------------------------------------------- #
#  Bomb Shooter
# --------------------------------------------------------------------------- #
FRAGS = Attack(pierce=8 * 1, damage=1, damage_type="sharp")             # 8 frags, pierce 1
CLUSTERS = Attack(pierce=8 * 8, damage=1, damage_type="explosion")      # 8 clusters, pierce 8

BOMB_PATHS = (
    (   # Caminho 1 — explosões maiores / stun
        Upgrade("Bigger Bombs", 250, A(pierce=6)),                       # 22 -> 28
        Upgrade("Heavy Bombs", 650, A(pierce=10, damage=1)),             # 38, dano 2
        Upgrade("Really Big Bombs", 1100, S(pierce=80, damage=4)),
        Upgrade("Bloon Impact", 2800, chain(
            A(range=3),
            add_effect(Effect("stun", duration=1.4, speed_mult=0.0)))),  # não pega MOAB
        Upgrade("Bloon Crush", 55000, chain(
            S(damage=24, damage_type="normal"),
            eff_set("stun", duration=2.0, moab_speed_mult=0.0))),
    ),
    (   # Caminho 2 — mísseis / anti-MOAB
        Upgrade("Faster Reload", 250, M(attack_speed=0.75)),             # 1.5 -> 1.125
        Upgrade("Missile Launcher", 400, chain(M(attack_speed=0.825 / 1.125), A(range=4))),
        Upgrade("MOAB Mauler", 1000, chain(A(range=5), bonus(moab=15))),
        Upgrade("MOAB Assassin", 3450, chain(A(range=5), bonus(moab=30), S(ability=Ability(
            "MOAB Assassin", "assassin", cooldown=30, damage=750)))),
        Upgrade("MOAB Eliminator", 26000, chain(bonus(moab=99), S(ability=Ability(
            "MOAB Eliminator", "assassin", cooldown=10, damage=4500)))),
    ),
    (   # Caminho 3 — frag / cluster
        Upgrade("Extra Range", 200, A(range=12)),
        Upgrade("Frag Bombs", 300, chain(A(range=2), add_extra(FRAGS))),
        Upgrade("Cluster Bombs", 700, add_extra(CLUSTERS)),
        Upgrade("Recursive Cluster", 2500, chain(
            S(pierce=18, damage=2),
            map_extra(lambda a: replace(a, damage=2) if a.damage_type == "explosion" else a),
            # cada cluster solta uma explosão secundária: pierce 24, dano 2
            add_extra(Attack(pierce=8 * 24, damage=2, damage_type="explosion")))),
        Upgrade("Bomb Blitz", 30000, chain(
            S(attack_speed=0.9, damage=5),
            map_extra(lambda a: replace(a, damage=5) if a.damage_type == "explosion" else a),
            S(ability=Ability("Bomb Storm", "blitz", cooldown=60)))),
    ),
)

# --------------------------------------------------------------------------- #
#  Ice Monkey
# --------------------------------------------------------------------------- #
def _ice_layers(n):
    return chain(eff_set("freeze", layers=n), eff_set("permafrost", layers=n),
                 eff_set("brittle", layers=n))


ICE_PATHS = (
    (   # Caminho 1 — permafrost / embrittlement
        Upgrade("Permafrost", 150, add_effect(
            Effect("permafrost", duration=INF, speed_mult=0.5, layers=2))),
        Upgrade("Cold Snap", 350, chain(widen("glacier"), S(camo_detection=True))),
        Upgrade("Ice Shards", 1500, chain(
            A(range=5), S(decamo=True),
            add_extra(Attack(pierce=3 * 3, damage=2, damage_type="shatter", decamo=True,
                             camo_detection=True)))),
        Upgrade("Embrittlement", 2300, chain(
            S(hits_moab=True, hits_frozen=True), _ice_layers(3),
            eff_set("permafrost", moab_speed_mult=0.75),
            add_effect(Effect("brittle", duration=2.0, layers=3, vulnerable=1,
                              strip_immunity=True, moab_speed_mult=1.0)))),
        Upgrade("Super Brittle", 28000, chain(
            S(attack_speed=1.2, damage=5, damage_type="normal"), bonus(ceramic=5),
            _ice_layers(6), eff_set("brittle", duration=3.0, vulnerable=5),
            map_extra(lambda a: replace(a, pierce=6 * 3, damage=5)))),
    ),
    (   # Caminho 2 — congelamento / Arctic Wind
        Upgrade("Enhanced Freeze", 200, chain(M(attack_speed=0.75),
                                              eff_add("freeze", duration=0.25))),
        Upgrade("Deep Freeze", 300, chain(A(pierce=5), eff_add("freeze", duration=0.45, layers=1))),
        Upgrade("Arctic Wind", 2750, S(aura=(25, 0.6, None, False))),
        Upgrade("Snowstorm", 4000, chain(
            A(range=10), eff_set("freeze", duration=3.0), S(aura=(35, 0.6, None, False)),
            S(ability=Ability("Snowstorm", "global", cooldown=30, attack=Attack(
                pierce=INF, damage=1, damage_type="sharp", global_range=True,
                camo_detection=True,
                effects=(Effect("freeze", 6.0, 0.0, layers=3, frozen=True, level=2,
                                moab_speed_mult=0.0),)))))),
        Upgrade("Absolute Zero", 21000, chain(
            A(range=10), S(pierce=300), eff_set("freeze", duration=3.0, layers=8),
            S(aura=(35, 0.4, 0.7, True)),
            # todo ataque também acerta o mapa inteiro (congela 0,6 s)
            add_extra(Attack(pierce=999, damage=1, damage_type="cold", global_range=True,
                             bonus=(("ceramic", 3),), hits_moab=False, hits_frozen=False,
                             effects=(Effect("freeze", 0.6, 0.0, layers=1, frozen=True),))),
            S(ability=Ability("Absolute Zero", "global", cooldown=25, attack=Attack(
                pierce=INF, damage=1, damage_type="normal", bonus=(("frozen", 4),),
                global_range=True, camo_detection=True,
                effects=(Effect("freeze", 10.0, 0.0, layers=8, frozen=True, level=3,
                                moab_speed_mult=0.0),)))))),
    ),
    (   # Caminho 3 — alcance / Cryo Cannon / Icicles
        Upgrade("Larger Radius", 150, A(range=7)),
        Upgrade("Re-Freeze", 200, S(hits_frozen=True)),
        Upgrade("Cryo Cannon", 1900, chain(S(range=46, attack_speed=1.2),
                                           eff_set("freeze", layers=3))),
        Upgrade("Icicles", 2750, chain(
            S(attack_speed=0.75, damage=2, hits_moab=True), bonus(moab=8),
            add_extra(Attack(pierce=6, damage=6, damage_type="shatter", every=4,
                             hits_frozen=False)))),
        Upgrade("Icicle Impale", 30000, chain(
            S(damage_type="shatter"), bonus(moab=48),
            eff_set("freeze", moab_speed_mult=0.0))),
    ),
)

# --------------------------------------------------------------------------- #
#  Glue Gunner
# --------------------------------------------------------------------------- #
def _corrosive(s):
    """Corrosive Glue: cola dá 1 de dano a cada 2 s e pega MOAB (sem desacelerar,
    metade da duração) — sem desfazer MOAB Glue se vier no crosspath."""
    def f(e):
        moab = e.moab_speed_mult if e.moab_speed_mult is not None else 1.0
        dur = e.moab_duration if e.moab_duration is not None else e.duration / 2
        return replace(e, dot_damage=1, dot_interval=2.0, moab_speed_mult=moab,
                       moab_duration=dur, level=max(e.level, 2))
    return replace(eff("glue", f)(s), hits_moab=True)


def _dot(interval, level, **bonus_kw):
    return eff("glue", lambda e: replace(e, dot_interval=interval, level=max(e.level, level),
                                         dot_bonus=tuple(bonus_kw.items()) or e.dot_bonus))


GLUE_PATHS = (
    (   # Caminho 1 — corrosão
        Upgrade("Glue Soak", 200, eff_set("glue", layers=INF)),
        Upgrade("Corrosive Glue", 300, _corrosive),
        Upgrade("Bloon Dissolver", 2000, chain(S(attack_speed=0.5),
                                               _dot(0.5, 3, ceramic=2))),
        Upgrade("Bloon Liquefier", 5000, _dot(0.1, 4)),
        Upgrade("The Bloon Solver", 22500, chain(
            S(attack_speed=0.25, shots=2, pierce=5),
            _dot(0.1, 6, ceramic=8, moab=4))),
    ),
    (   # Caminho 2 — pierce / velocidade / habilidades
        Upgrade("Bigger Globs", 100, A(pierce=1)),
        Upgrade("Glue Splatter", 970, A(pierce=3)),                       # até 5 balões
        Upgrade("Glue Hose", 1950, chain(M(attack_speed=0.34), A(range=12))),
        Upgrade("Glue Strike", 4000, S(ability=Ability(
            "Glue Strike", "global", cooldown=40, attack=Attack(
                pierce=INF, damage=0, damage_type="acid", global_range=True,
                camo_detection=True,
                effects=(Effect("glue_strike", 11.0, 0.5, layers=5, vulnerable=2,
                                moab_speed_mult=1.0),))))),
        Upgrade("Glue Storm", 16000, S(ability=Ability(
            "Glue Storm", "global", cooldown=40, duration=20, repeat=1.0, attack=Attack(
                pierce=INF, damage=0, damage_type="acid", global_range=True,
                camo_detection=True, hits_moab=False,
                effects=(Effect("glue_strike", 11.0, 0.5, layers=5, vulnerable=2),))))),
    ),
    (   # Caminho 3 — cola mais forte
        Upgrade("Stickier Glue", 280, eff_set("glue", duration=24.0)),
        Upgrade("Stronger Glue", 400, eff_set("glue", speed_mult=0.25)),
        Upgrade("MOAB Glue", 3600, chain(
            S(hits_moab=True), eff_level("glue", 5),
            eff_set("glue", moab_speed_mult=0.25 * 2.5, moab_duration=9.0))),
        Upgrade("Relentless Glue", 4000, chain(
            eff_level("glue", 7),
            eff_set("glue", moab_duration=12.0, stun_on_pop=(6, 1.0, 12)))),
        Upgrade("Super Glue", 24000, chain(
            eff_level("glue", 9), eff_set("glue", moab_duration=18.0),
            add_effect(Effect("super_glue", 24.0, 0.0, layers=3, level=9,
                              moab_speed_mult=0.0, moab_duration=5.0)))),
    ),
)

UPGRADES = {"dart": DART_PATHS, "bomb_shooter": BOMB_PATHS, "ice": ICE_PATHS, "glue": GLUE_PATHS}


# --------------------------------------------------------------------------- #
#  Regras
# --------------------------------------------------------------------------- #
def can_upgrade(levels, path):
    """Pode subir `path` um tier respeitando o crosspath do BTD6?"""
    new = list(levels)
    new[path] += 1
    if new[path] > MAX_TIER:
        return False
    used = [lv for lv in new if lv > 0]
    return len(used) <= 2 and sum(lv > 2 for lv in new) <= 1


def upgrade_cost(tower_name, levels, path):
    return UPGRADES[tower_name][path][levels[path]].cost


def build_spec(base, levels):
    """Torre base + evoluções (a, b, c)."""
    paths = UPGRADES[base.name]
    order = sorted(range(3), key=lambda p: -levels[p])      # principal primeiro
    spec = base
    for p in order:
        for tier in range(levels[p]):
            spec = paths[p][tier].apply(spec)
    return spec


def describe(tower_name, levels):
    """'dart 2-0-3 (Crossbow)'."""
    tag = "-".join(map(str, levels))
    top = max(range(3), key=lambda p: levels[p])
    name = UPGRADES[tower_name][top][levels[top] - 1].name if levels[top] else "base"
    return f"{tower_name} {tag} ({name})"
