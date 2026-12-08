"""Verifikon qe NumbaEvaluator jep te njejtat vlera si udp.fitness zyrtar i ESA-s.

Perdorimi (nga rrenja e projektit):
    .venv/Scripts/python tests/verify_evaluator.py [n_zgjidhje] [n_procese]
"""
import os
import sys
import time
import multiprocessing as mp
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401  (duhet te jete i pari)
from constellations_udp import constellation_udp
from numba_evaluator import NumbaEvaluator

TOL = 1e-9


def zgjidhje_rastesore(rng, lb, ub):
    x = [float(rng.uniform(lb[k], ub[k])) for k in range(10)]
    x += [int(rng.integers(lb[k], ub[k] + 1)) for k in range(10, 20)]
    if rng.random() < 0.2:                       # raste kufitare: eta = 1 ose 1000
        x[4] = float(rng.choice([1.0, 1000.0]))
        x[9] = float(rng.choice([1.0, 1000.0]))
    return x


def puno(args):
    seed, n = args
    udp = constellation_udp()
    ev = NumbaEvaluator(udp)
    lb, ub = udp.get_bounds()
    rng = np.random.default_rng(seed)
    gabimet, maks = [], 0.0
    t_ofc = t_nb = 0.0
    for _ in range(n):
        x = zgjidhje_rastesore(rng, lb, ub)
        t = time.perf_counter(); a = [float(v) for v in udp.fitness(x)]; t_ofc += time.perf_counter() - t
        t = time.perf_counter(); b = [float(v) for v in ev.fitness(x)]; t_nb += time.perf_counter() - t
        rel = max(abs(p - q) / max(1.0, abs(p)) for p, q in zip(a, b))
        maks = max(maks, rel)
        if rel > TOL:
            gabimet.append((x, a, b))
    return gabimet, maks, t_ofc, t_nb


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    p = int(sys.argv[2]) if len(sys.argv) > 2 else 4   # 4 procese: RAM-i eshte vetem 4 GB
    NumbaEvaluator(constellation_udp()).fitness(constellation_udp().example())  # kompilimi
    copa = [(1000 + k, n // p + (k < n % p)) for k in range(p)]
    with mp.Pool(p) as pool:
        rez = pool.map(puno, copa)
    gabimet = [g for r in rez for g in r[0]]
    maks = max(r[1] for r in rez)
    t_ofc = sum(r[2] for r in rez); t_nb = sum(r[3] for r in rez)
    print(f"Zgjidhje te testuara: {n}")
    print(f"Gabimi relativ maksimal: {maks:.3e}  (toleranca {TOL})")
    print(f"Mosperputhje: {len(gabimet)}")
    for x, a, b in gabimet[:5]:
        print("  x =", x, "\n  zyrtar =", a, "\n  numba  =", b)
    print(f"Koha mesatare: zyrtar {t_ofc / n * 1000:.1f} ms, numba {t_nb / n * 1000:.2f} ms, "
          f"shpejtimi {t_ofc / t_nb:.0f}x")
