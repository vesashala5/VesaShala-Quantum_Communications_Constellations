"""Random Search: algoritmi baze per krahasim."""
import time
import numpy as np
from fast_evaluator import fitness_e_shpejte
from pareto import hypervolume_2d


def zgjidhje_rastesore(rng, lb, ub, katershet):
    """Zgjidhje e rastesishme brenda kufijve; rover-at nga katershet e vlefshme."""
    z = [float(rng.uniform(lb[k], ub[k])) for k in range(10)]           # a, e, i, w, eta
    z += [int(rng.integers(lb[k], ub[k] + 1)) for k in range(10, 16)]   # S, P, F
    z += [int(r) for r in katershet[rng.integers(len(katershet))]]     # 4 rover-at
    return z


def e_vlefshme(f):
    """Te dy kufizimet plotesohen kur jane <= 0."""
    return f[2] <= 0 and f[3] <= 0


def random_search(udp, katershet, n_vleresime=2000, seed=0, cdo=50):
    """Gjeneron n_vleresime zgjidhje te rastesishme dhe i vlereson.

    Kthen: zgjidhjet X, vlerat F dhe historine [(vleresime, piket HV, koha)].
    Kompleksiteti: n_vleresime x (koha e nje vleresimi).
    """
    rng = np.random.default_rng(seed)
    lb, ub = udp.get_bounds()
    X, F, historia = [], [], []
    fillimi = time.time()
    for k in range(1, n_vleresime + 1):
        z = zgjidhje_rastesore(rng, lb, ub, katershet)
        f = fitness_e_shpejte(udp, z)
        X.append(z)
        F.append([float(v) for v in f])
        if k % cdo == 0:
            vlefshme = [fi[:2] for fi in F if e_vlefshme(fi)]
            hv = hypervolume_2d(vlefshme) if vlefshme else 0.0
            historia.append((k, hv * 10000, time.time() - fillimi))
    return X, F, historia
