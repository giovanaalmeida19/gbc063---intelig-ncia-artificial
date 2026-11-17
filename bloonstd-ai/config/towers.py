"""
Torres — valores da wiki do BTD6 (Medium, 0-0-0), em UNIDADES DO JOGO.
game.py converte para as unidades da simulação (fração do mapa e ticks).

Um acerto de torre faz duas coisas:
    1. dano   -> remove `damage` camadas (pode ser 0, como na Glue)
    2. efeito -> aplica um status no balão que sobrou (congelar, colar, ...)

O agente treina com TODAS as torres desta lista. Para adicionar uma torre,
crie a constante e coloque em TOWERS.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Effect:
    name: str               # mesmo nome não acumula: a torre ignora quem já tem
    duration: float         # segundos
    speed_mult: float       # 0 = parado, 0.5 = metade da velocidade
    layers: int = 1         # por quantas camadas o efeito passa quando o balão estoura
    immune_to: tuple = ()   # tipos de dano que não estouram o balão enquanto tiver o efeito


@dataclass(frozen=True)
class Tower:
    name: str
    cost: int
    range: float            # raio do alcance (unidades do jogo)
    attack_speed: float     # segundos entre ataques
    projectiles: int = 1    # >1: projéteis espalhados em 360°, cada um numa "fatia"
    pierce: int = 1         # balões atingidos por projétil
    damage: int = 1         # camadas removidas por acerto
    damage_type: str = "sharp"
    effect: Effect | None = None


DART = Tower("dart", cost=200, range=32, attack_speed=0.95, pierce=2)

TACK = Tower("tack", cost=260, range=23, attack_speed=1.12, projectiles=8)

# Congelado: parado e imune a "sharp" (dart/tack) e a "cold" (o Ice não recongela)
ICE = Tower("ice", cost=400, range=20, attack_speed=2.4, pierce=40, damage_type="cold",
            effect=Effect("freeze", duration=1.5, speed_mult=0.0,
                          immune_to=("sharp", "cold")))

# Sem dano: deixa o balão a 50% da velocidade; a cola passa para 3 camadas
GLUE = Tower("glue", cost=225, range=46, attack_speed=1.0, damage=0, damage_type="acid",
             effect=Effect("glue", duration=11.0, speed_mult=0.5, layers=3))

TOWERS = [DART, TACK, ICE, GLUE]
