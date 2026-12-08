"""Verifikon qe sweep-i i eta-ve (Gjeometria) jep te njejtat vlera si NumbaEvaluator,
dhe mat sa me shpejt eshte nje pike e frontit me sweep sesa me vleresim te plote.

Perdorimi:  .venv/Scripts/python tests/verify_geometry.py [n_gjeometri]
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
from geometry_cache import Gjeometria

udp = constellation_udp()
ev = NumbaEvaluator(udp)
lb, ub = udp.get_bounds()
rng = np.random.default_rng(7)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_ETA = 8                                    # cifte eta per cdo gjeometri

Gjeometria(ev, udp.example()).objektivat([10.0], [10.0])   # kompilimi
ev.fitness(udp.example())

maks, t_plote, t_gjeo, t_sweep, n_pika = 0.0, 0.0, 0.0, 0.0, 0
for _ in range(n):
    x = [float(rng.uniform(lb[k], ub[k])) for k in range(10)]
    x += [int(rng.integers(lb[k], ub[k] + 1)) for k in range(10, 20)]
    e1 = np.concatenate([[1.0, 1000.0], np.exp(rng.uniform(0, np.log(1000), N_ETA - 2))])
    e2 = np.concatenate([[1000.0, 1.0], np.exp(rng.uniform(0, np.log(1000), N_ETA - 2))])

    t = time.perf_counter(); g = Gjeometria(ev, x); t_gjeo += time.perf_counter() - t
    t = time.perf_counter(); F = g.objektivat(e1, e2); t_sweep += time.perf_counter() - t
    for k in range(N_ETA):
        z = g.zgjidhja(e1[k], e2[k])
        t = time.perf_counter(); f = ev.fitness(z); t_plote += time.perf_counter() - t
        a = [float(v) for v in f]
        b = [F[k, 0], F[k, 1], g.kufizimi_roverave, g.kufizimi_satelitave]
        rel = max(abs(p - q) / max(1.0, abs(p)) for p, q in zip(a, b))
        maks = max(maks, rel)
        n_pika += 1

print(f"Gjeometri: {n}, pika (x, eta1, eta2): {n_pika}")
print(f"Gabimi relativ maksimal kundrejt NumbaEvaluator: {maks:.3e}")
print(f"Vleresim i plote:       {t_plote / n_pika * 1000:.2f} ms / pike")
print(f"Gjeometria (nje here):  {t_gjeo / n * 1000:.2f} ms / gjeometri")
print(f"Sweep:                  {t_sweep / n_pika * 1000:.2f} ms / pike")
