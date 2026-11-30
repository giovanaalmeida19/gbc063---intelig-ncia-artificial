"""
Waves: cada wave é {tipo de balão: quantidade}. Os tipos estão em config/bloons.py
(BLOON_TYPES): [camo_][regen_][fortified_]<nome>. Os balões entram na ordem do dicionário.

Rounds 1–80 do BTD6 (rounds padrão), segundo a Bloons Wiki:
https://bloons.fandom.com/wiki/Rounds_(BTD6)
O espaçamento entre grupos do jogo não é modelado: entra um balão a cada
SPAWN_INTERVAL ticks, na ordem abaixo.
"""

WAVES = [
    # ─── 1–10 ────────────────────────────────────────────────
    {"red": 20},                                                        # 1
    {"red": 35},                                                        # 2
    {"red": 25, "blue": 5},                                             # 3
    {"red": 35, "blue": 18},                                            # 4
    {"red": 5, "blue": 27},                                             # 5
    {"red": 15, "blue": 15, "green": 4},                                # 6
    {"red": 20, "blue": 20, "green": 5},                                # 7
    {"red": 10, "blue": 20, "green": 14},                               # 8
    {"green": 30},                                                      # 9
    {"blue": 102},                                                      # 10
    # ─── 11–20 ───────────────────────────────────────────────
    {"red": 10, "blue": 10, "green": 12, "yellow": 3},                  # 11
    {"blue": 15, "green": 10, "yellow": 5},                             # 12
    {"blue": 50, "green": 23},                                          # 13
    {"red": 49, "blue": 15, "green": 10, "yellow": 9},                  # 14
    {"red": 20, "blue": 15, "green": 12, "yellow": 10, "pink": 5},      # 15
    {"green": 40, "yellow": 8},                                         # 16
    {"regen_yellow": 12},                                               # 17
    {"green": 80},                                                      # 18
    {"green": 10, "yellow": 4, "regen_yellow": 5, "pink": 15},          # 19
    {"black": 6},                                                       # 20
    # ─── 21–30 ───────────────────────────────────────────────
    {"yellow": 40, "pink": 14},                                         # 21
    {"white": 16},                                                      # 22
    {"black": 7, "white": 7},                                           # 23
    {"blue": 20, "camo_green": 1},                                      # 24
    {"regen_yellow": 25, "purple": 10},                                 # 25
    {"pink": 23, "zebra": 4},                                           # 26
    {"red": 100, "blue": 60, "green": 45, "yellow": 45},                # 27
    {"lead": 6},                                                        # 28
    {"yellow": 50, "regen_yellow": 15},                                 # 29
    {"lead": 9},                                                        # 30
    # ─── 31–40 ───────────────────────────────────────────────
    {"black": 8, "white": 8, "zebra": 8, "regen_zebra": 2},             # 31
    {"black": 15, "white": 20, "purple": 10},                           # 32
    {"camo_red": 20, "camo_yellow": 13},                                # 33
    {"yellow": 160, "zebra": 6},                                        # 34
    {"pink": 35, "black": 30, "white": 25, "rainbow": 5},               # 35
    {"pink": 140, "camo_regen_green": 20},                              # 36
    {"black": 25, "white": 25, "camo_white": 7, "zebra": 10, "lead": 15},   # 37
    {"pink": 42, "white": 17, "zebra": 10, "lead": 14, "ceramic": 2},   # 38
    {"black": 10, "white": 10, "zebra": 20, "rainbow": 18, "regen_rainbow": 2},  # 39
    {"moab": 1},                                                        # 40
    # ─── 41–50 ───────────────────────────────────────────────
    {"black": 60, "zebra": 60},                                         # 41
    {"regen_rainbow": 6, "camo_rainbow": 5},                            # 42
    {"rainbow": 10, "ceramic": 7},                                      # 43
    {"zebra": 50},                                                      # 44
    {"pink": 180, "camo_purple": 10, "fortified_lead": 4, "rainbow": 25},   # 45
    {"fortified_ceramic": 6},                                           # 46
    {"camo_pink": 70, "ceramic": 12},                                   # 47
    {"regen_pink": 40, "camo_regen_purple": 30, "rainbow": 40,
     "fortified_ceramic": 3},                                           # 48
    {"green": 343, "zebra": 20, "rainbow": 20, "regen_rainbow": 10,
     "ceramic": 18},                                                    # 49
    {"red": 20, "fortified_lead": 8, "ceramic": 20, "moab": 2},         # 50
    # ─── 51–60 ───────────────────────────────────────────────
    {"regen_rainbow": 10, "camo_ceramic": 15},                          # 51
    {"rainbow": 25, "ceramic": 10, "moab": 2},                          # 52
    {"camo_pink": 80, "moab": 3},                                       # 53
    {"ceramic": 35, "moab": 2},                                         # 54
    {"ceramic": 45, "moab": 1},                                         # 55
    {"camo_rainbow": 40, "moab": 1},                                    # 56
    {"rainbow": 40, "moab": 4},                                         # 57
    {"ceramic": 15, "fortified_ceramic": 10, "moab": 5},                # 58
    {"camo_lead": 50, "ceramic": 20, "regen_ceramic": 10},              # 59
    {"bfb": 1},                                                         # 60
    # ─── 61–70 ───────────────────────────────────────────────
    {"regen_zebra": 150, "moab": 5},                                    # 61
    {"purple": 250, "camo_regen_rainbow": 15, "moab": 5,
     "fortified_moab": 2},                                              # 62
    {"lead": 75, "ceramic": 122},                                       # 63
    {"moab": 6, "fortified_moab": 3},                                   # 64
    {"zebra": 100, "rainbow": 70, "ceramic": 50, "moab": 3, "bfb": 2},  # 65
    {"moab": 8, "fortified_moab": 3},                                   # 66
    {"camo_regen_fortified_ceramic": 13, "moab": 8},                    # 67
    {"moab": 4, "bfb": 1},                                              # 68
    {"regen_black": 40, "fortified_lead": 40, "ceramic": 50},           # 69
    {"camo_regen_white": 120, "rainbow": 200, "moab": 4},               # 70
    # ─── 71–80 ───────────────────────────────────────────────
    {"ceramic": 30, "moab": 10},                                        # 71
    {"regen_ceramic": 38, "bfb": 2},                                    # 72
    {"moab": 8, "bfb": 2},                                              # 73
    {"ceramic": 50, "fortified_ceramic": 60,
     "camo_regen_fortified_ceramic": 25, "bfb": 1},                     # 74
    {"lead": 14, "fortified_lead": 14, "fortified_moab": 3, "bfb": 7},  # 75
    {"regen_ceramic": 60},                                              # 76
    {"moab": 11, "bfb": 5},                                             # 77
    {"purple": 80, "rainbow": 150, "ceramic": 75, "camo_ceramic": 72,
     "bfb": 1},                                                         # 78
    {"regen_rainbow": 500, "bfb": 4, "fortified_bfb": 2},               # 79
    {"zomg": 1},                                                        # 80
]
