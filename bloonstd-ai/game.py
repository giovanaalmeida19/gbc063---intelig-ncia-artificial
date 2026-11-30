"""
Simulação do jogo: caminho, balões, torres e uma wave tick a tick.
Não sabe nada de RL — o env.py usa estas peças para montar o MDP.

Unidades da simulação:
    distância -> fração da largura do mapa (o mapa vai de x = 0 a 1)
    tempo     -> ticks (o vermelho anda BASE_SPEED por tick)
"""
from dataclasses import dataclass, field, replace

import numpy as np

from config.bloons import (BASE_SPEED, BLOON_TYPES, CHILD_SPACING, DAMAGE_TYPES, LAYERS,
                           REGEN_INTERVAL)
from config.maps import ASPECT, MAP_WIDTH_UNITS, RED_CROSS_SECONDS, TRACK_HALF_WIDTH, WAYPOINTS
from config.rules import (CANDIDATE_OFFSET, CANDIDATES_ALONG, MAX_TICKS_PER_WAVE,
                          SPAWN_INTERVAL, TOWER_RADIUS)
from config.towers import Effect
from config.upgrades import build_spec, describe


# =========================================================================== #
#  Caminho
# =========================================================================== #
class Path:
    """Polilinha percorrida pelos balões. Um balão é só uma distância d nela."""

    def __init__(self, waypoints, n_samples=2000):
        self.pts = np.array(waypoints, dtype=np.float64)
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.seg_dir = seg / self.seg_len[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = self.cum[-1]
        # o caminho amostrado em 2000 pontos: um balão em d está na amostra s(d)
        self.n_samples = n_samples
        self.samples = np.array([self.point_at(d)
                                 for d in np.linspace(0, self.length, n_samples)])

    def point_at(self, d):
        d = np.clip(d, 0.0, self.length)
        i = min(np.searchsorted(self.cum, d, side="right") - 1, len(self.seg_len) - 1)
        return self.pts[i] + self.seg_dir[i] * (d - self.cum[i])

    def normal_at(self, d):
        i = min(np.searchsorted(self.cum, d, side="right") - 1, len(self.seg_len) - 1)
        dx, dy = self.seg_dir[i]
        return np.array([-dy, dx])

    def sample_index(self, d):
        return min(int(d * (self.n_samples - 1) / self.length), self.n_samples - 1)

    def distance_to(self, p):
        best = np.inf
        for a, u, L in zip(self.pts[:-1], self.seg_dir, self.seg_len):
            t = np.clip(np.dot(p - a, u), 0.0, L)
            best = min(best, np.linalg.norm(p - (a + u * t)))
        return best

    def coverage(self, center, radius, n_sectors):
        """Para cada amostra do caminho: -1 se fora do alcance; senão o setor
        (projétil) que a atinge. A torre não se move, então isso é calculado
        uma vez; na wave, basta olhar cover[b.s]."""
        delta = self.samples - center
        inside = np.linalg.norm(delta, axis=1) <= radius
        if n_sectors == 1:
            sector = np.zeros(self.n_samples, dtype=int)
        else:
            angle = np.arctan2(delta[:, 1], delta[:, 0]) % (2 * np.pi)
            sector = np.floor(angle / (2 * np.pi / n_sectors) + 0.5).astype(int) % n_sectors
        return np.where(inside, sector, -1)


def build_candidates(path):
    """Posições onde o agente pode colocar torres: pontos dos dois lados do
    caminho, sem sair do mapa, sem ficar na estrada e sem encostar uns nos outros."""
    cands = []
    for t in np.linspace(0.03, 0.97, CANDIDATES_ALONG):
        d = t * path.length
        for side in (+1, -1):
            p = path.point_at(d) + side * CANDIDATE_OFFSET * path.normal_at(d)
            if not (0.02 <= p[0] <= 0.98 and 0.02 <= p[1] <= ASPECT - 0.02):
                continue
            if path.distance_to(p) < TRACK_HALF_WIDTH + TOWER_RADIUS:
                continue
            if any(np.linalg.norm(p - q) < 2 * TOWER_RADIUS for q in cands):
                continue
            cands.append(p)
    return np.array(cands)


PATH = Path([(x, y * ASPECT) for x, y in WAYPOINTS])
CANDIDATES = build_candidates(PATH)

# Conversão de unidades: quanto tempo real vale um tick
TICK_SECONDS = RED_CROSS_SECONDS / (PATH.length / BASE_SPEED)


def to_map(game_units):
    return game_units / MAP_WIDTH_UNITS


def to_ticks(seconds):
    return max(1, round(seconds / TICK_SECONDS))


def child_fortified(layer, fortified):
    """Só a classe MOAB passa o Fortified para os filhos (que também possam tê-lo)."""
    L = LAYERS[layer]
    return fortified and L.moab and LAYERS[L.child].fortify > 0


def max_hp(layer, fortified):
    L = LAYERS[layer]
    return L.hp * L.fortify if fortified and L.fortify else L.hp


def bloon_rbe(layer, fortified=False):
    """Vidas perdidas se vazar (conta o HP extra do Fortified)."""
    L = LAYERS[layer]
    if not fortified or not L.fortify:
        return L.rbe
    extra = max_hp(layer, True) - L.hp
    if L.child is not None and child_fortified(layer, True):
        extra += L.n_children * (bloon_rbe(L.child, True) - LAYERS[L.child].rbe)
    return L.rbe + extra


def layer_pops(layer):
    """Camadas estouradas para destruir um balão desta camada por inteiro."""
    L = LAYERS[layer]
    return 1 if L.child is None else 1 + L.n_children * layer_pops(L.child)


# =========================================================================== #
#  Balões
# =========================================================================== #
@dataclass
class ActiveEffect:
    effect: object          # config.towers.Effect
    ticks: int              # ticks restantes
    layers: int             # camadas restantes
    source: object = None   # torre que aplicou (recebe os pops do DoT)
    dot_timer: int = 0      # ticks até o próximo dano do DoT


@dataclass
class Bloon:
    layer: int
    regen: bool = False
    camo: bool = False
    max_layer: int = 0      # até onde um regenerativo pode voltar
    d: float = 0.0          # distância percorrida no caminho
    s: int = 0              # índice da amostra do caminho onde ele está
    effects: dict = field(default_factory=dict)   # nome do efeito -> ActiveEffect
    hp: int = 0             # HP restante da camada atual (0 = cheio)
    aura: float = 1.0       # multiplicador de velocidade de auras (Arctic Wind)
    fortified: bool = False

    def __post_init__(self):
        if self.fortified and not LAYERS[self.layer].fortify:
            self.fortified = False
        if self.hp <= 0:
            self.hp = max_hp(self.layer, self.fortified)

    @property
    def moab(self):
        return LAYERS[self.layer].moab

    def frozen(self):
        return any(e.effect.frozen for e in self.effects.values())

    def tags(self):
        """Tags para dano bônus: nome da camada, propriedades, moab, frozen."""
        L = LAYERS[self.layer]
        t = {L.name, *L.props}
        if L.moab:
            t.add("moab")
        if self.fortified:
            t.add("fortified")
        if self.frozen():
            t.add("frozen")
        return t

    def speed(self):
        v = LAYERS[self.layer].speed * BASE_SPEED
        m = self.aura
        moab = self.moab
        for e in self.effects.values():  # o efeito mais forte vence (freeze 0.0 > glue 0.5)
            mult = e.effect.moab_speed_mult if moab else e.effect.speed_mult
            if mult is not None and mult < m:
                m = mult
        return v * m

    def immune(self, damage_type):
        if any(e.effect.strip_immunity for e in self.effects.values()):
            return False
        blocked = DAMAGE_TYPES[damage_type]
        if not blocked:
            return False
        props = LAYERS[self.layer].props
        return any(p in blocked for p in props) or ("frozen" in blocked and self.frozen())

    def vulnerability(self):
        return sum(e.effect.vulnerable for e in self.effects.values())

    def pop(self):
        """Estoura a camada atual e devolve os balões que ficam no lugar."""
        layer = LAYERS[self.layer]
        if layer.child is None:
            return []
        # efeitos passam para a camada de baixo se ainda tiverem camadas
        effects = {n: replace(e, layers=e.layers - 1)
                   for n, e in self.effects.items() if e.layers > 1}
        fort = child_fortified(self.layer, self.fortified)
        if layer.n_children == 1:
            return [Bloon(layer.child, self.regen, self.camo, self.max_layer, self.d, self.s,
                          effects, fortified=fort)]
        return [Bloon(layer.child, self.regen, self.camo, layer.child, self.d - i * CHILD_SPACING,
                      self.s, {n: replace(e) for n, e in effects.items()}, fortified=fort)
                for i in range(layer.n_children)]

    def hit(self, damage):
        """Aplica `damage` de HP. Devolve (balões resultantes, camadas estouradas)."""
        if damage <= 0:
            return [self], 0
        if damage < self.hp:
            self.hp -= damage
            return [self], 0
        rest = damage - self.hp
        children = self.pop()
        if rest == 0 or not children:
            return children, 1
        # o dano que sobra vai para o primeiro filho (preto -> rosa, rosa)
        out, n = children[0].hit(rest)
        return out + children[1:], 1 + n


def apply_effect(b, eff, source=None, refresh=False):
    """Aplica `eff` em `b`. Não acumula: só troca por um de nível maior
    (ou renova a duração se `refresh`, como no Re-Freeze)."""
    moab = b.moab
    if moab and eff.moab_speed_mult is None:
        return False
    dur = eff.moab_duration if (moab and eff.moab_duration is not None) else eff.duration
    if dur <= 0:
        return False
    cur = b.effects.get(eff.name)
    ticks = to_ticks(dur)
    if cur is not None:
        if cur.effect.level > eff.level or (cur.effect.level == eff.level and not refresh):
            return False
        if cur.effect.level == eff.level and cur.ticks >= ticks:
            return False
    dot = to_ticks(eff.dot_interval) if eff.dot_damage else 0
    b.effects[eff.name] = ActiveEffect(eff, ticks, eff.layers, source, dot)
    return True


def effect_is_new(b, eff, refresh=False):
    if b.moab and eff.moab_speed_mult is None:
        return False
    cur = b.effects.get(eff.name)
    return cur is None or cur.effect.level < eff.level or (refresh and cur.effect.level == eff.level)


def bonus_damage(bonus, tags):
    return sum(v for tag, v in bonus if tag in tags)


def stun_near(bloons, d, pierce, seconds, radius):
    """Relentless Glue: estoura um balão colado -> atordoa os vizinhos."""
    r = to_map(radius)
    near = sorted((b for b in bloons if abs(b.d - d) <= r), key=lambda b: abs(b.d - d))
    for b in near[:pierce]:
        apply_effect(b, Effect("glue_stun", seconds, 0.0, moab_speed_mult=0.0,
                               moab_duration=0.25))


# =========================================================================== #
#  Torres
# =========================================================================== #
def make_super(spec, ab):
    """Dart Monkey convertida pelo (Super|Plasma) Monkey Fan Club."""
    return replace(spec, attack_speed=ab.super_cooldown, range=max(spec.range, ab.super_range),
                   damage=max(spec.damage, ab.super_damage),
                   pierce=max(spec.pierce, ab.super_pierce), damage_type=ab.super_type,
                   shots=1, projectiles=1, extra=(), crit_every=0, bonus=(), ability=None)


class Tower:
    def __init__(self, kind, spec, cand, pos, levels=(0, 0, 0)):
        self.kind = kind                    # índice em config.towers.TOWERS
        self.base = spec                    # torre 0-0-0
        self.cand = cand                    # índice da posição candidata
        self.pos = pos
        self.levels = list(levels)          # tiers dos 3 caminhos
        self.cooldown = 0
        self.pops = 0                       # camadas estouradas na partida
        self.hits = 0                       # balões atingidos (conta a Glue, que não estoura)
        self.n_attacks = 0                  # para crítico e Icicles
        self.ability_cd = None              # ticks até a habilidade ficar pronta
        self.storm_ticks = 0                # Glue Storm ativa
        self.storm_timer = 0
        self.super_ticks = 0                # convertida em Super Monkey
        self.super_spec = None
        self.super_cover = None
        self._build()

    def _build(self):
        self.spec = spec = build_spec(self.base, self.levels)
        self.range = to_map(spec.range)
        self.cooldown_ticks = to_ticks(spec.attack_speed)
        self.cover = PATH.coverage(self.pos, self.range, spec.projectiles)
        self.in_range = np.where(self.cover >= 0, 0, -1)       # um setor só (ataques extras)
        self.aura_cover = (PATH.coverage(self.pos, to_map(spec.aura[0]), 1) >= 0
                           if spec.aura else None)
        if spec.ability and self.ability_cd is None:
            self.ability_cd = to_ticks(spec.ability.cooldown / 3)   # recarga inicial

    def upgrade(self, path):
        self.levels[path] += 1
        self._build()

    @property
    def name(self):
        return describe(self.base.name, self.levels)

    # ------------------------------------------------------------------ #
    def _can_affect(self, atk, b, camo):
        """Vale gastar pierce neste balão? Só se causar dano ou aplicar efeito novo."""
        if b.camo and not camo:
            return False
        if b.moab and not atk.hits_moab:
            return False
        if not atk.hits_frozen and b.frozen():
            return False
        if b.immune(atk.damage_type):
            return False
        if atk.damage > 0:
            return True
        return any(effect_is_new(b, e) for e in atk.effects)

    def _strike(self, bloons, atk, cover, damage, camo):
        """Um projétil: em cada setor, atinge os `pierce` balões mais avançados.
        cover=None -> mapa inteiro. Devolve (balões, pops, atingidos, stuns)."""
        by_sector = {}
        for b in bloons:
            sec = 0 if cover is None else cover[b.s]
            if sec >= 0 and self._can_affect(atk, b, camo):
                by_sector.setdefault(sec, []).append(b)
        targets = set()
        for group in by_sector.values():
            group.sort(key=lambda b: b.d, reverse=True)
            targets.update(id(b) for b in group[:atk.pierce])
        if not targets:
            return bloons, 0, 0, []

        refresh = atk.hits_frozen
        result, popped, stuns = [], 0, []
        for b in bloons:
            if id(b) not in targets:
                result.append(b)
                continue
            dmg = 0
            if damage > 0:
                dmg = damage + bonus_damage(atk.bonus, b.tags()) + b.vulnerability()
            stun = next((e.effect.stun_on_pop for e in b.effects.values()
                         if e.effect.stun_on_pop), None)
            d = b.d
            new, n = b.hit(dmg)                          # 1) dano
            popped += n
            if n and stun:
                stuns.append((d, *stun))
            for child in new:                            # 2) efeitos
                if atk.decamo:
                    child.camo = child.regen = False
                if atk.effects and not child.immune(atk.damage_type):
                    for e in atk.effects:
                        apply_effect(child, e, self, refresh and e.frozen)
            result.extend(new)
        return result, popped, len(targets), stuns

    def attack(self, bloons):
        """Ataque principal (+ secundários). Devolve (balões, pops, atingidos, stuns)."""
        sup = self.super_ticks > 0
        spec = self.super_spec if sup else self.spec
        cover = self.super_cover if sup else self.cover
        damage = spec.damage
        if spec.crit_every and (self.n_attacks + 1) % spec.crit_every == 0:
            damage = spec.crit_damage
        popped = hits = 0
        stuns = []
        for _ in range(spec.shots):
            bloons, p, h, st = self._strike(bloons, spec, cover, damage, spec.camo_detection)
            popped, hits, stuns = popped + p, hits + h, stuns + st
            if not h:
                break
        # os secundários saem mesmo se o principal não fere ninguém
        # (frags sharp contra um black que a explosão não estoura)
        n = self.n_attacks + 1
        for atk in spec.extra:
            if n % atk.every:
                continue
            for _ in range(atk.shots):
                bloons, p, h, st = self._strike(
                    bloons, atk, None if atk.global_range else self.in_range,
                    atk.damage, atk.camo_detection or spec.camo_detection)
                popped, hits, stuns = popped + p, hits + h, stuns + st
        if hits:
            self.n_attacks = n
        return bloons, popped, hits, stuns

    # ------------------------------------------------------------------ #
    def blitz_ready(self):
        ab = self.spec.ability
        return ab is not None and ab.kind == "blitz" and self.ability_cd <= 0

    def tick_ability(self, bloons, towers):
        """Usa a habilidade se estiver pronta. Devolve (balões, pops, stuns)."""
        ab = self.spec.ability
        if ab is None:
            return bloons, 0, []
        popped, stuns = 0, []
        if self.storm_ticks > 0:                          # Glue Storm ativa
            self.storm_ticks -= 1
            self.storm_timer -= 1
            if self.storm_timer <= 0:
                self.storm_timer = to_ticks(ab.repeat)
                bloons, popped, _, stuns = self._strike(bloons, ab.attack, None,
                                                        ab.attack.damage, True)
        if self.ability_cd > 0:
            self.ability_cd -= 1
            return bloons, popped, stuns
        if not bloons or ab.kind == "blitz":
            return bloons, popped, stuns

        if ab.kind == "global":
            if ab.repeat > 0:
                self.storm_ticks, self.storm_timer = to_ticks(ab.duration), 0
            else:
                bloons, p, _, stuns = self._strike(bloons, ab.attack, None, ab.attack.damage, True)
                popped += p
            self.ability_cd = to_ticks(ab.cooldown)

        elif ab.kind == "assassin":
            moabs = [b for b in bloons if b.moab]
            if moabs:
                target = max(moabs, key=lambda b: (b.layer, b.d))
                new, n = target.hit(ab.damage + target.vulnerability())
                bloons = [b for b in bloons if b is not target] + new
                popped += n
                self.ability_cd = to_ticks(ab.cooldown)

        elif ab.kind == "transform":
            if any(self.cover[b.s] >= 0 and (not b.camo or self.spec.camo_detection)
                   for b in bloons):
                r = to_map(max(self.spec.range, ab.super_range))
                darts = sorted((t for t in towers if t.base.name == self.base.name
                                and np.linalg.norm(t.pos - self.pos) <= r),
                               key=lambda t: (t is not self, np.linalg.norm(t.pos - self.pos)))
                for t in darts[:ab.count]:
                    t.super_spec = make_super(t.spec, ab)
                    t.super_cover = PATH.coverage(t.pos, to_map(t.super_spec.range), 1)
                    t.super_ticks = to_ticks(ab.duration)
                    t.cooldown = 0
                self.ability_cd = to_ticks(ab.cooldown)
        return bloons, popped, stuns


# =========================================================================== #
#  Uma wave
# =========================================================================== #
def simulate_wave(wave, towers):
    """Roda uma wave inteira. Devolve (RBE que vazou, camadas estouradas).
    As torres acumulam tower.pops / tower.hits."""
    queue = [BLOON_TYPES[name] for name, count in wave.items() for _ in range(count)]
    queue.reverse()                                      # pop() tira do fim
    bloons, leaked, popped_total = [], 0, 0
    spawn_timer, tick = 0, 0
    auras = [t for t in towers if t.spec.aura]

    while (queue or bloons) and tick < MAX_TICKS_PER_WAVE:
        tick += 1

        # 1) entra um balão a cada SPAWN_INTERVAL ticks
        spawn_timer -= 1
        if queue and spawn_timer <= 0:
            layer, regen, camo, fortified = queue.pop()
            bloons.append(Bloon(layer, regen, camo, max_layer=layer, fortified=fortified))
            spawn_timer = SPAWN_INTERVAL

        # 2) auras e movimento
        for b in bloons:
            b.aura = 1.0
            for t in auras:
                radius, mult, moab_mult, aura_camo = t.spec.aura
                if t.aura_cover[b.s] and (aura_camo or not b.camo) and not b.immune("cold"):
                    m = moab_mult if b.moab else mult
                    if m is not None:
                        b.aura = min(b.aura, m)
            b.d += b.speed()
            b.s = PATH.sample_index(b.d)

        # 3) quem chega ao fim tira vidas iguais ao seu RBE (Bomb Blitz evita)
        if any(b.d >= PATH.length for b in bloons):
            blitz = next((t for t in towers if t.blitz_ready()), None)
            if blitz is not None:
                n = sum(layer_pops(b.layer) for b in bloons)
                blitz.pops += n
                popped_total += n
                bloons = []
                blitz.ability_cd = to_ticks(blitz.spec.ability.cooldown)
            else:
                leaked += sum(bloon_rbe(b.layer, b.fortified) for b in bloons if b.d >= PATH.length)
                bloons = [b for b in bloons if b.d < PATH.length]

        # 4) torres atacam e usam habilidades
        stuns = []
        for t in towers:
            if t.super_ticks > 0:
                t.super_ticks -= 1
            if t.cooldown > 0:
                t.cooldown -= 1
            else:
                bloons, popped, hit, st = t.attack(bloons)
                if hit:
                    t.pops += popped
                    t.hits += hit
                    popped_total += popped
                    stuns += st
                    t.cooldown = t.cooldown_ticks if t.super_ticks == 0 else \
                        to_ticks(t.super_spec.attack_speed)
            bloons, popped, st = t.tick_ability(bloons, towers)
            t.pops += popped
            popped_total += popped
            stuns += st

        # 5) dano ao longo do tempo (Corrosive Glue)
        new_bloons = []
        for b in bloons:
            dot = None
            for e in b.effects.values():
                if e.effect.dot_damage:
                    e.dot_timer -= 1
                    if e.dot_timer <= 0:
                        e.dot_timer = to_ticks(e.effect.dot_interval)
                        dot = dot or e
            if dot is None:
                new_bloons.append(b)
                continue
            dmg = dot.effect.dot_damage + bonus_damage(dot.effect.dot_bonus, b.tags())
            stun = next((e.effect.stun_on_pop for e in b.effects.values()
                         if e.effect.stun_on_pop), None)
            d = b.d
            out, n = b.hit(dmg + b.vulnerability())
            if n:
                popped_total += n
                if dot.source is not None:
                    dot.source.pops += n
                if stun:
                    stuns.append((d, *stun))
            new_bloons.extend(out)
        bloons = new_bloons
        for d, pierce, seconds, radius in stuns:
            stun_near(bloons, d, pierce, seconds, radius)

        # 6) regeneração e duração dos efeitos
        for b in bloons:
            if b.regen and b.layer < b.max_layer and tick % REGEN_INTERVAL == 0:
                b.layer += 1
                b.hp = max_hp(b.layer, b.fortified)
            if b.effects:
                for name in list(b.effects):
                    b.effects[name].ticks -= 1
                    if b.effects[name].ticks <= 0:
                        del b.effects[name]

    return leaked, popped_total
