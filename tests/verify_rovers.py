"""Verifikon RoverOptimal:
  1) J1 i parashikuar per 4-shen e zgjedhur == J1 i sakte (NumbaEvaluator), ose me i madh
     vetem kur rruga e sakte kalon neper nje rover tjeter (kufi i siperm).
  2) Asnje nga 4-shet e rastesishme nuk e mund 4-shen e zgjedhur.

Perdorimi:  .venv/Scripts/python tests/verify_rovers.py [n_konstelacione]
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
from rover_selection import matrica_distancave, grafi_pajtueshmerise, backtracking

udp = constellation_udp()
ev = NumbaEvaluator(udp)
ro = RoverOptimal(ev, pozicionet_e_te_gjithe_roverave(udp))
lb, ub = udp.get_bounds()
rng = np.random.default_rng(11)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
katershet, _ = backtracking(grafi_pajtueshmerise(matrica_distancave(udp.rovers_db)))
N_RASTESORE = 200

ro.vlereso(udp.example(), [(10.0, 10.0)]); ev.fitness(udp.example())   # kompilimi
gab_max, me_rele, t_gj, t_s, mundur, krahasime = 0.0, 0, 0.0, 0.0, 0, 0
for _ in range(n):
    x = [float(rng.uniform(lb[k], ub[k])) for k in range(10)]
    x += [int(rng.integers(lb[k], ub[k] + 1)) for k in range(10, 20)]
    etat = [(float(np.exp(rng.uniform(0, np.log(1000)))), float(np.exp(rng.uniform(0, np.log(1000)))))]
    t = time.perf_counter(); gj = ro.gjeometria(x); t_gj += time.perf_counter() - t
    t = time.perf_counter(); (q, j1, j2), = ro.vlereso(x, etat, gj)[0]; t_s += time.perf_counter() - t
    z = list(x); z[4], z[9] = etat[0]; z[16:] = list(q)
    f = ev.fitness(z)
    diff = (j1 - f[0]) / max(1.0, abs(f[0]))
    if diff < -1e-9:
        print("GABIM: parashikimi me i vogel se vlera e sakte", x, q, j1, f[0])
    elif diff > 1e-9:
        me_rele += 1                                     # rruga e sakte perdor nje rover tjeter si rele
    else:
        gab_max = max(gab_max, abs(diff))
    # 4-she te rastesishme nuk duhet ta mundin zgjedhjen
    for k in rng.integers(len(katershet), size=N_RASTESORE // n + 4):
        z2 = list(z); z2[16:] = list(katershet[k])
        krahasime += 1
        if ev.fitness(z2)[0] < f[0] - 1e-12:
            mundur += 1

print(f"Konstelacione: {n}")
print(f"Perputhje e sakte (gabimi max {gab_max:.2e}): {n - me_rele}, me rele (kufi i siperm): {me_rele}")
print(f"4-she te rastesishme qe e mundin zgjedhjen: {mundur} nga {krahasime}")
print(f"Koha: gjeometria {t_gj / n * 1000:.1f} ms, kostot e 100 rover-ave + zgjedhja {t_s / n * 1000:.1f} ms")
