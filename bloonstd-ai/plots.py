"""
Todos os gráficos em uma figura.  Uso:  py plots.py   ->  resultados.png

    linha 1: curva de recompensa | curva de vidas | mapa com as posições candidatas
    linha 2: onde cada política colocou as torres (aleatório, heurística, DQN)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from config.maps import ASPECT
from config.towers import TOWERS
from evaluate import play, policies
from game import CANDIDATES, PATH, to_map

LOG = "runs/log.csv"
OUT = "resultados.png"
BACKGROUND = None           # print do jogo recortado no mapa, ex.: "monkey_meadow.png"
WINDOW = 50                 # média móvel das curvas

COLORS = ["#1C3328", "#B5501A", "#3B5BA5", "#7A3A8C"]   # uma cor por tipo de torre
ROAD, GRASS = "#C9A46B", "#E8F1DC"


def draw_curve(ax, df, column, title, ylabel):
    ax.plot(df["episode"], df[column], alpha=0.15, color=COLORS[2])
    ax.plot(df["episode"], df[column].rolling(WINDOW).mean(), lw=2, color=COLORS[2],
            label=f"média móvel ({WINDOW})")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("episódio"); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)


def draw_road(ax):
    if BACKGROUND:
        ax.imshow(plt.imread(BACKGROUND), extent=(0, 1, ASPECT, 0))
    else:
        ax.set_facecolor(GRASS)
    ax.plot(PATH.pts[:, 0], PATH.pts[:, 1], color=ROAD, lw=10, solid_capstyle="butt", zorder=1)
    ax.annotate("entrada", PATH.pts[0], xytext=(4, -10), textcoords="offset points", fontsize=8)
    ax.annotate("saída", PATH.pts[-1], xytext=(4, -4), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(ASPECT, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def draw_map(ax):
    """Caminho, posições candidatas numeradas e as torres disponíveis."""
    draw_road(ax)
    ax.scatter(CANDIDATES[:, 0], CANDIDATES[:, 1], s=22, facecolors="white",
               edgecolors="#1C3328", lw=0.8, zorder=2)
    for k, (x, y) in enumerate(CANDIDATES, start=1):
        ax.annotate(str(k), (x, y), xytext=(3, -9), textcoords="offset points", fontsize=6)
    text = "\n".join(f"{t.name:5s} ${t.cost}  alcance {to_map(t.range):.2f}" for t in TOWERS)
    ax.text(0.02, 0.02, text, fontsize=7, family="monospace", va="top",
            bbox=dict(fc="white", alpha=0.85, lw=0))
    ax.set_title(f"Mapa: {len(CANDIDATES)} posições candidatas", fontsize=10)


def draw_towers(ax, env, info, title):
    draw_road(ax)
    ax.scatter(CANDIDATES[:, 0], CANDIDATES[:, 1], s=12, facecolors="white",
               edgecolors="#9AA89A", lw=0.8, zorder=2)
    vmax = max([t.pops for t in env.towers] + [1])
    for order, t in enumerate(env.towers, start=1):
        color = COLORS[t.kind]
        ax.add_patch(Circle(t.pos, t.range, color=color, alpha=0.12, lw=0, zorder=2))
        ax.scatter(*t.pos, s=60 + 240 * t.pops / vmax, color=color, zorder=3)
        ax.annotate(str(order), t.pos, color="white", fontsize=8, ha="center", va="center",
                    fontweight="bold", zorder=4)
        ax.annotate(f"{'-'.join(map(str, t.levels))} · {t.pops}", t.pos, xytext=(0, -14), textcoords="offset points",
                    fontsize=7, ha="center", zorder=4)
    status = "VENCEU" if info["won"] else f"perdeu na wave {info['wave']}"
    ax.set_title(f"{title}\n{status} · vidas {info['lives']}", fontsize=10)
    for t, tower in enumerate(TOWERS):
        ax.scatter([], [], color=COLORS[t], label=tower.name)
    ax.legend(loc="lower left", fontsize=7, frameon=False)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    if os.path.exists(LOG):
        df = pd.read_csv(LOG)
        draw_curve(axes[0, 0], df, "reward", "Recompensa por episódio", "recompensa total")
        draw_curve(axes[0, 1], df, "lives", "Vidas no fim do episódio", "vidas")
    else:
        for ax in axes[0, :2]:
            ax.text(0.5, 0.5, f"{LOG} não encontrado\nrode py train.py", ha="center")
    draw_map(axes[0, 2])

    pols = policies()
    for ax, (name, policy) in zip(axes[1], pols.items()):
        env, _, info = play(policy)
        draw_towers(ax, env, info, name)
    for ax in axes[1][len(pols):]:
        ax.axis("off")

    fig.suptitle("Agente DQN no Bloons TD 6  (torres: número = ordem de colocação, "
                 "abaixo = evoluções · camadas estouradas)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=130)
    print(f"Figura salva em {OUT}")


if __name__ == "__main__":
    main()
