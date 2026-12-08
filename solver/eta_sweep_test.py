"""Testi i permiresimit 1: sweep i eta-ve mbi gjeometrite e fronteve ekzistuese.

Merr cdo gjeometri unike nga solver/results/{greedy,random_search}.json, ben nje
rrjete n x n (eta1, eta2) dhe krahason hypervolume-n para dhe pas.

Perdorimi (nga rrenja):  .venv/Scripts/python solver/eta_sweep_test.py [n]
"""
import json
import os
import sys
import time
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401
from constellations_udp import constellation_udp
from numba_evaluator import NumbaEvaluator
from geometry_cache import Gjeometria
from pareto import hypervolume_2d

n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
udp = constellation_udp()
ev = NumbaEvaluator(udp)

X, F = [], []
for emri in ("greedy", "random_search"):
    d = json.load(open(f"solver/results/{emri}.json"))
    for x, f in zip(d["fronti_X"], d["fronti_F"]):
        if f[2] <= 0 and f[3] <= 0:
            X.append(x); F.append(f[:2])
hv0 = hypervolume_2d(F)
print(f"Para: {len(F)} pika te vlefshme, piket = {-hv0 * 1e4:.1f}")

# Gjeometrite unike (cdo gje pervec eta1 = x[4], eta2 = x[9])
celes = lambda x: tuple(round(v, 12) for k, v in enumerate(x) if k not in (4, 9))
unike = {}
for x in X:
    unike.setdefault(celes(x), x)
print(f"Gjeometri unike: {len(unike)}")

t = time.time()
Fs, Xs = list(F), list(X)
for x in unike.values():
    g = Gjeometria(ev, x)
    if not g.e_vlefshme:
        continue
    e1, e2, Fg = g.sweep_rrjete(n)
    for k in range(len(e1)):
        Fs.append(Fg[k].tolist()); Xs.append(g.zgjidhja(e1[k], e2[k]))
hv1 = hypervolume_2d(Fs)
print(f"Pas sweep-it {n}x{n}: {len(Fs)} pika, piket = {-hv1 * 1e4:.1f}  "
      f"(koha {time.time() - t:.1f} s)")

np.savez("solver/results/eta_sweep.npz", X=np.array(Xs, dtype=float), F=np.array(Fs))
