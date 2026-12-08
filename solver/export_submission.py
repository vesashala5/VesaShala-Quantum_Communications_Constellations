"""Faza 6: zgjedhja optimale e 100 pikave, verifikimi zyrtar dhe skedari i dorezimit.

1) hv_select.zgjidh_k zgjedh 100 pikat me hypervolume maksimal nga arkivi.
2) Cdo pike rivleresohet me kodin ZYRTAR te ESA-s (udp.fitness); kontrollohen kufizimet.
3) Piket llogariten nga vlerat zyrtare (jo nga parashikimet tona).
4) Shkruhet JSON-i ne formatin e optimize.esa.int:
   [{"decisionVector": [x1, ..., x100], "problem": ..., "challenge": ..., "name": ..., "description": ...}]
5) Skedari lexohet perseri dhe piket rillogariten prej tij (kontroll perfundimtar).

Perdorimi (nga rrenja):
    .venv/Scripts/python -u solver/export_submission.py
"""
import json
import os
import sys
import multiprocessing as mp
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src'); sys.path.insert(0, 'solver')
import setup_env  # noqa: F401
from hv_select import zgjidh_k

ARKIVI = "solver/results/archive.npz"
DALJA = "solver/results/submission.json"
CHALLENGE = "spoc-2-quantum-communications-constellations"
PROBLEM = "quantum-communications-constellations"
REF = (1.2, 1.4)

_udp = None


def _init():
    global _udp
    from constellations_udp import constellation_udp
    _udp = constellation_udp()


def vlereso_zyrtar(x):
    return [float(v) for v in _udp.fitness(x)]


def ne_x(v):
    """10 te vazhdueshme si float, 10 te plota si int (S, P, F dhe indekset e rover-ave)."""
    return [float(a) for a in v[:10]] + [int(round(a)) for a in v[10:]]


def hv_2d(F):
    """Hypervolume i sakte 2D (minimizim) ndaj REF."""
    F = np.array([f for f in F if f[0] < REF[0] and f[1] < REF[1]])
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    hv, y = 0.0, REF[1]
    for a, b in F:
        if b < y:
            hv += (REF[0] - a) * (y - b); y = b
    return hv


def shkruaj_json(d, rruga):
    """Shkruan JSON-in me nje zgjidhje (20 numra) per rresht, qe te lexohet lehte.
    Permbajtja eshte e njejte me json.dump: ndryshon vetem renditja ne rreshta."""
    vektoret = ",\n    ".join(json.dumps(x) for x in d["decisionVector"])
    pjeset = [f'  "decisionVector": [\n    {vektoret}\n  ]']
    pjeset += [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in d.items() if k != "decisionVector"]
    with open(rruga, "w") as f:
        f.write("[{\n" + ",\n".join(pjeset) + "\n}]\n")


def kontrollo(X, procese=3):
    with mp.Pool(procese, initializer=_init) as pool:
        O = pool.map(vlereso_zyrtar, X)
    pavlefshme = [i for i, o in enumerate(O) if o[2] > 0 or o[3] > 0]
    return O, pavlefshme, -1e4 * hv_2d([o[:2] for o in O])


def main():
    with np.load(ARKIVI) as d:
        X, F = d["X"], d["F"]
    zgj, hv = zgjidh_k(F, 100)
    print(f"Arkivi {len(X)} pika -> 100 te zgjedhura, piket e parashikuara = {-hv * 1e4:.4f}", flush=True)

    Xs = [ne_x(X[i]) for i in zgj]
    O, pavl, piket = kontrollo(Xs)
    gab = max(max(abs(o[0] - F[i, 0]), abs(o[1] - F[i, 1])) for o, i in zip(O, zgj))
    print(f"Zyrtar: te pavlefshme {len(pavl)}, gabimi max ndaj arkivit {gab:.2e}, piket = {piket:.4f}", flush=True)
    if pavl:
        raise SystemExit(f"KUJDES: pika te pavlefshme {pavl}, skedari nuk u shkrua")

    d = {"decisionVector": Xs, "problem": PROBLEM, "challenge": CHALLENGE,
         "name": "DAA - evolucionar + MAP-Elites",
         "description": "Kerkim evolucionar me arkiv Pareto, rover-a optimale (branch and bound), "
                        "MAP-Elites ne pllaje, zgjedhje optimale e 100 pikave (DP + convex hull trick)."}
    shkruaj_json(d, DALJA)

    # kontrolli perfundimtar: nga skedari, jo nga kujtesa
    with open(DALJA) as f:
        s = json.load(f)
    assert len(s) == 1 and s[0]["challenge"] == CHALLENGE and s[0]["problem"] == PROBLEM
    Xf = s[0]["decisionVector"]
    assert len(Xf) == 100 and all(len(x) == 20 for x in Xf)
    _, pavl2, piket2 = kontrollo(Xf)
    print(f"Nga skedari {DALJA}: {len(Xf)} vektore, te pavlefshme {len(pavl2)}, piket = {piket2:.4f}", flush=True)


if __name__ == "__main__":
    main()
