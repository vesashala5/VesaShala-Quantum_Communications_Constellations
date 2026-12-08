"""Krahason kohen e vleresimit: ESA zyrtar vs fast_evaluator (numpy) vs NumbaEvaluator.

Perdorimi:  .venv/Scripts/python tests/benchmark_evaluator.py
"""
import os
import sys
import time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401
from constellations_udp import constellation_udp
from fast_evaluator import fitness_e_shpejte
from numba_evaluator import NumbaEvaluator


def mat(f, x, n):
    f(x)                                   # ngrohja (kompilimi i numba-s)
    t = time.perf_counter()
    for _ in range(n):
        f(x)
    return (time.perf_counter() - t) / n * 1000


udp = constellation_udp()
ev = NumbaEvaluator(udp)
rastet = {
    "i vogel (N=51)":  udp.example(),
    "i madh (N=211)":  [1.3, 0.0, 1.2, 0.5, 50.0, 2.5, 0.0, 1.0, 0.0, 20.0,
                        10, 10, 3, 10, 10, 4, 15, 44, 46, 75],
}
print(f"{'rasti':16} {'ESA (ms)':>10} {'numpy (ms)':>11} {'numba (ms)':>11} {'shpejtimi':>10}")
for emri, x in rastet.items():
    t0 = mat(udp.fitness, x, 2)
    t1 = mat(lambda z: fitness_e_shpejte(udp, z), x, 10)
    t2 = mat(ev.fitness, x, 50)
    print(f"{emri:16} {t0:10.1f} {t1:11.1f} {t2:11.2f} {t0 / t2:9.0f}x")
