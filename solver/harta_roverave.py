"""Harta e 100 pozicioneve te roverave dhe grupet e 4 roverave te zgjedhura ne submission.json.

Distanca me e vogel mes roverave te nje grupi llogaritet me funksionin ZYRTAR te ESA-s
(udp.get_rover_constraint); kufizimi kerkon te pakten 3000 km.

Perdorimi (nga rrenja):
    .venv/Scripts/python solver/harta_roverave.py
"""
import collections
import json
import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import matplotlib  # para setup_env, qe te merret matplotlib i vertete
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import setup_env  # noqa: F401
import numpy as np
from constellations_udp import constellation_udp

DALJA = "solver/results/harta_e_roverave.png"

udp = constellation_udp()
lat, lon = np.degrees(udp.lambdas), np.degrees(udp.phis)
X = np.array(json.load(open("solver/results/submission.json"))[0]["decisionVector"])
grupet = collections.Counter(tuple(sorted(int(v) for v in x[16:])) for x in X)

print(f"{len(grupet)} grupe te ndryshme rover-ash ne {len(X)} zgjidhje:")
for g, n in grupet.most_common():
    min_d = udp.get_rover_constraint(udp.lambdas[list(g)], udp.phis[list(g)])[1]
    print(f"  {g}: {n:2d} zgjidhje, distanca me e vogel {min_d:.0f} km")

(A, nA), (B, nB) = grupet.most_common(2)
te_tjeret = sorted({i for g in grupet for i in g} - set(A) - set(B))

TEKST = "#1f1f1f"
fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
ax.axhline(0, color="#d0d0d0", lw=1, zorder=0)
ax.text(2, 1.5, "ekuatori", fontsize=8, color="#7a7a7a")
ax.scatter(lon, lat, s=14, color="#c8c8c8", zorder=1, label="pozicion i pazgjedhur")
ax.scatter(lon[te_tjeret], lat[te_tjeret], s=46, facecolor="white", edgecolor=TEKST, lw=1.2, zorder=2,
           label=f"në grupet e tjera ({len(X) - nA - nB} zgjidhje)")
ax.scatter(lon[list(B)], lat[list(B)], s=230, facecolor="none", edgecolor="#f47230", lw=2.4, zorder=3,
           label=f"grupi B {B}: {nB} zgjidhje")
ax.scatter(lon[list(A)], lat[list(A)], s=80, color="#257de0", edgecolor="white", lw=1.5, zorder=4,
           label=f"grupi A {A}: {nA} zgjidhje")
zhvendosja = {0: (-4, -22), 95: (-26, 8), 49: (9, 2)}  # 0, 95 dhe 49 jane shume afer njeri-tjetrit
for i in sorted(set(A) | set(B) | set(te_tjeret)):
    ax.annotate(str(i), (lon[i], lat[i]), xytext=zhvendosja.get(i, (7, 6)), textcoords="offset points",
                fontsize=10, fontweight="bold", color=TEKST, zorder=5)
ax.set_xlim(-5, 365); ax.set_ylim(-90, 90)
ax.set_xticks(range(0, 361, 60)); ax.set_yticks(range(-90, 91, 30))
ax.set_xlabel("Gjatësia gjeografike (gradë)"); ax.set_ylabel("Gjerësia gjeografike (gradë)")
ax.grid(color="#ececec", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("100 pozicionet e mundshme të roverave dhe 4-shet e zgjedhura në 100 zgjidhjet finale",
             fontsize=12, color=TEKST, loc="left")
ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.95, edgecolor="#dddddd")
fig.tight_layout()
fig.savefig(DALJA)
print("Harta u ruajt:", DALJA)
