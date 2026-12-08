"""Faza 3: rivleresimi i konstelacioneve ekzistuese me rover-at optimale + sweep te eta-ve.

Per cdo konstelacion unik nga solver/results/eta_sweep.npz (variablat 0..15, pa eta):
  per cdo (eta1, eta2) ne nje rrjete n x n -> 4-shja optimale e rover-ave dhe J1.
Pikat e frontit verifikohen pastaj me vleresuesin e sakte (NumbaEvaluator).

Perdorimi (nga rrenja):  .venv/Scripts/python solver/rover_rescore.py [n]
"""
import os
import sys
import time
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401
from constellations_udp import constellation_udp
from numba_evaluator import NumbaEvaluator
from rover_optimal import RoverOptimal, pozicionet_e_te_gjithe_roverave
from pareto import hypervolume_2d, jo_e_dominuar


def me_te_mirat_100(F):
    """Heqim me radhe piken qe kontribuon me pak (perafrim; faza 6 do jape optimumin)."""
    F = F[(F[:, 0] < 1.2) & (F[:, 1] < 1.4)]
    P = F[jo_e_dominuar(F)]
    while len(P) > 100:
        lart = np.r_[1.4, P[:-1, 1]]; djathtas = np.r_[P[1:, 0], 1.2]
        P = np.delete(P, np.argmin((djathtas - P[:, 0]) * (lart - P[:, 1])), 0)
    return P


n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
udp = constellation_udp()
ev = NumbaEvaluator(udp)
ro = RoverOptimal(ev, pozicionet_e_te_gjithe_roverave(udp))

d = np.load("solver/results/eta_sweep.npz")
X0, F0 = d["X"], d["F"]
print(f"Para (faza 2): piket = {-hypervolume_2d(F0) * 1e4:.1f}")

konst = {}
for x in X0:
    konst.setdefault(tuple(np.round(np.r_[x[:4], x[5:9], x[10:16]], 12)), x)
print(f"Konstelacione unike: {len(konst)}")

g = np.geomspace(1.0, 1000.0, n)
etat = [(a, b) for a in g for b in g]
t = time.time()
X, F = [], []
for x in konst.values():
    x = [float(v) for v in x]
    gj = ro.gjeometria(x)
    rez, d_min = ro.vlereso(x, etat, gj)
    if udp.get_sat_constraint(d_min) > 0:
        continue
    for (q, j1, j2), (e1, e2) in zip(rez, etat):
        if q is None:
            continue
        z = list(x); z[4], z[9] = e1, e2; z[16:] = list(q)
        X.append(z); F.append([j1, j2])
X, F = np.array(X), np.array(F)
print(f"Pas rover-ave optimale + sweep {n}x{n}: {len(F)} pika, "
      f"piket = {-hypervolume_2d(F) * 1e4:.1f}  (koha {time.time() - t:.1f} s)")

# Verifikimi i sakte i pikave te frontit
m = (F[:, 0] < 1.2) & (F[:, 1] < 1.4)
idx = np.where(m)[0][jo_e_dominuar(F[m])]
Fv = []
for i in idx:
    f = ev.fitness(list(X[i]))
    assert f[2] <= 0 and f[3] <= 0, "pike e pavlefshme!"
    Fv.append([float(f[0]), float(f[1])])
Fv = np.array(Fv)
print(f"Fronti i verifikuar ({len(idx)} pika): piket = {-hypervolume_2d(Fv) * 1e4:.1f}, "
      f"me 100 pika: {-hypervolume_2d(me_te_mirat_100(Fv)) * 1e4:.1f}")
np.savez("solver/results/rover_rescore.npz", X=X[idx], F=Fv)
