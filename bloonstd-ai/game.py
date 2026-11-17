"""
Simulação do jogo: caminho, balões, torres e uma wave tick a tick.
Não sabe nada de RL — o env.py usa estas peças para montar o MDP.

Unidades da simulação:
    distância -> fração da largura do mapa (o mapa vai de x = 0 a 1)
    tempo     -> ticks (o vermelho anda BASE_SPEED por tick)
"""
from dataclasses import dataclass, field, replace

import numpy as np

from config.bloons import BASE_SPEED, BLOON_TYPES, CHILD_SPACING, LAYERS, REGEN_INTERVAL
from config.maps import ASPECT, MAP_WIDTH_UNITS, RED_CROSS_SECONDS, TRACK_HALF_WIDTH, WAYPOINTS
from config.rules import (CANDIDATE_OFFSET, CANDIDATES_ALONG, MAX_TICKS_PER_WAVE,
                          SPAWN_INTERVAL, TOWER_RADIUS)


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


# =========================================================================== #
#  Balões
# =========================================================================== #
@dataclass
class ActiveEffect:
    effect: object          # config.towers.Effect
    ticks: int              # ticks restantes
    layers: int             # camadas restantes


@dataclass
class Bloon:
    layer: int
    regen: bool = False
    max_layer: int = 0      # até onde um regenerativo pode voltar
    d: float = 0.0          # distância percorrida no caminho
    s: int = 0              # índice da amostra do caminho onde ele está
    effects: dict = field(default_factory=dict)   # nome do efeito -> ActiveEffect

    def speed(self):
        v = LAYERS[self.layer].speed * BASE_SPEED
        if self.effects:    # o efeito mais forte vence (freeze 0.0 ganha de glue 0.5)
            v *= min(e.effect.speed_mult for e in self.effects.values())
        return v

    def immune(self, damage_type):
        if damage_type in LAYERS[self.layer].immune_to:
            return True
        return any(damage_type in e.effect.immune_to for e in self.effects.values())

    def tick_effects(self):
        for name in list(self.effects):
            self.effects[name].ticks -= 1
            if self.effects[name].ticks <= 0:
                del self.effects[name]

    def pop(self):
        """Remove UMA camada e devolve os balões que ficam no lugar."""
        layer = LAYERS[self.layer]
        if layer.child is None:
            return []
        # efeitos passam para a camada de baixo se ainda tiverem camadas
        effects = {n: replace(e, layers=e.layers - 1)
                   for n, e in self.effects.items() if e.layers > 1}
        if layer.n_children == 1:
            return [Bloon(layer.child, self.regen, self.max_layer, self.d, self.s, effects)]
        return [Bloon(layer.child, self.regen, layer.child, self.d - i * CHILD_SPACING,
                      self.s, {n: replace(e) for n, e in effects.items()})
                for i in range(layer.n_children)]

    def hit(self, damage):
        """Aplica `damage` camadas. Devolve (balões resultantes, camadas estouradas)."""
        if damage <= 0:
            return [self], 0
        children = self.pop()
        if damage == 1 or not children:
            return children, 1
        # o dano que sobra vai para o primeiro filho (preto -> rosa, rosa)
        rest, n = children[0].hit(damage - 1)
        return rest + children[1:], 1 + n


# =========================================================================== #
#  Torres
# =========================================================================== #
class Tower:
    def __init__(self, kind, spec, cand, pos):
        self.kind = kind                    # índice em config.towers.TOWERS
        self.spec = spec
        self.cand = cand                    # índice da posição candidata
        self.pos = pos
        self.range = to_map(spec.range)
        self.cooldown_ticks = to_ticks(spec.attack_speed)
        self.effect_ticks = to_ticks(spec.effect.duration) if spec.effect else 0
        self.cover = PATH.coverage(pos, self.range, spec.projectiles)
        self.cooldown = 0
        self.pops = 0                       # camadas estouradas na partida
        self.hits = 0                       # balões atingidos (conta a Glue, que não estoura)

    def damages(self, b):
        return self.spec.damage > 0 and not b.immune(self.spec.damage_type)

    def can_affect(self, b):
        """Vale gastar pierce neste balão? Só se causar dano ou aplicar um efeito novo."""
        eff = self.spec.effect
        return self.damages(b) or (eff is not None and eff.name not in b.effects)

    def attack(self, bloons):
        """Um ataque: em cada setor, atinge os `pierce` balões mais avançados.
        Devolve (nova lista de balões, camadas estouradas, balões atingidos)."""
        by_sector = {}
        for b in bloons:
            sec = self.cover[b.s]
            if sec >= 0 and self.can_affect(b):
                by_sector.setdefault(sec, []).append(b)

        targets = set()
        for group in by_sector.values():
            group.sort(key=lambda b: b.d, reverse=True)
            targets.update(id(b) for b in group[:self.spec.pierce])
        if not targets:
            return bloons, 0, 0

        eff = self.spec.effect
        result, popped = [], 0
        for b in bloons:
            if id(b) not in targets:
                result.append(b)
                continue
            damage = self.spec.damage if self.damages(b) else 0
            new, n = b.hit(damage)                       # 1) dano
            popped += n
            for child in new:                            # 2) efeito
                if eff is not None and eff.name not in child.effects:
                    child.effects[eff.name] = ActiveEffect(eff, self.effect_ticks, eff.layers)
            result.extend(new)
        return result, popped, len(targets)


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

    while (queue or bloons) and tick < MAX_TICKS_PER_WAVE:
        tick += 1

        # 1) entra um balão a cada SPAWN_INTERVAL ticks
        spawn_timer -= 1
        if queue and spawn_timer <= 0:
            layer, regen = queue.pop()
            bloons.append(Bloon(layer, regen, max_layer=layer))
            spawn_timer = SPAWN_INTERVAL

        # 2) movimento
        for b in bloons:
            b.d += b.speed()
            b.s = PATH.sample_index(b.d)

        # 3) quem chega ao fim tira vidas iguais ao seu RBE
        leaked += sum(LAYERS[b.layer].rbe for b in bloons if b.d >= PATH.length)
        bloons = [b for b in bloons if b.d < PATH.length]

        # 4) torres atacam
        for t in towers:
            if t.cooldown > 0:
                t.cooldown -= 1
                continue
            bloons, popped, hit = t.attack(bloons)
            if hit:
                t.pops += popped
                t.hits += hit
                popped_total += popped
                t.cooldown = t.cooldown_ticks

        # 5) regeneração e duração dos efeitos
        for b in bloons:
            if b.regen and b.layer < b.max_layer and tick % REGEN_INTERVAL == 0:
                b.layer += 1
            if b.effects:
                b.tick_effects()

    return leaked, popped_total
