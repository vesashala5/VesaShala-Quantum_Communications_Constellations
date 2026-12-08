"""Verifikon arkivin e kerkimit: cdo pike me NumbaEvaluator, nje mostra me kodin zyrtar te ESA-s.

Perdorimi:  .venv/Scripts/python tests/verify_archive.py [rruga_e_arkivit] [n_zyrtare]
"""
import os
import sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401
from constellations_udp import constellation_udp
from numba_evaluator import NumbaEvaluator

rruga = sys.argv[1] if len(sys.argv) > 1 else "solver/results/archive.npz"
n_zyrtare = int(sys.argv[2]) if len(sys.argv) > 2 else 10
d = np.load(rruga); X, F = d["X"], d["F"]
udp = constellation_udp(); ev = NumbaEvaluator(udp)

gab, pavlefshme, me_mire = 0.0, 0, 0
for x, f in zip(X, F):
    z = [float(v) for v in x[:10]] + [int(v) for v in x[10:]]
    e = ev.fitness(z)
    if e[2] > 0 or e[3] > 0:
        pavlefshme += 1
    d1 = float(e[0]) - f[0]
    if d1 < -1e-9:
        me_mire += 1                     # e sakta me e mire se parashikimi (rele neper rover)
    gab = max(gab, max(d1, abs(float(e[1]) - f[1])))
print(f"Pika: {len(X)}, te pavlefshme: {pavlefshme}, J1 i sakte me i mire se parashikimi: {me_mire}, "
      f"gabimi max (parashikimi me i keq se e sakta nuk lejohet): {gab:.2e}")

rng = np.random.default_rng(0)
for i in rng.choice(len(X), size=min(n_zyrtare, len(X)), replace=False):
    z = [float(v) for v in X[i, :10]] + [int(v) for v in X[i, 10:]]
    o = udp.fitness(z)
    print(f"  zyrtar: J1 {o[0]:.12f} J2 {o[1]:.12f} kufizimet {o[2]:.0f} {o[3]:.0f} | "
          f"arkivi: J1 {F[i, 0]:.12f} J2 {F[i, 1]:.12f}")
