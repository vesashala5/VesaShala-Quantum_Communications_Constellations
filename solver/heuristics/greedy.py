"""Heuristika Greedy: ecje lakmitare pergjate kompromisit J1-J2.

Ideja: fillojme nga nje zgjidhje me J1 te mire (komunikim i mire, por i shtrenjte).
Ne cdo hap provojme disa levizje qe e ulin koston J2 dhe zgjedhim ate qe
e prish J1 me pak per cdo njesi kostoje te kursyer (raporti me i mire).
Cdo zgjidhje e vizituar eshte nje pike e mundshme ne frontin Pareto.
"""
import time
import numpy as np
from fast_evaluator import fitness_e_shpejte
from pareto import hypervolume_2d
from random_search import zgjidhje_rastesore, e_vlefshme

FAKTORI_ETA = 0.85    # ulja e eta me 15% ne nje hap


def levizjet(z, lb, ub):
    """Te gjitha levizjet qe e ulin koston: eta1, eta2, S1, P1, S2, P2."""
    rezultati = []
    for k in (4, 9):                                   # eta1, eta2
        if z[k] * FAKTORI_ETA >= lb[k]:
            r = list(z); r[k] = z[k] * FAKTORI_ETA; rezultati.append(r)
    for k in (10, 11, 13, 14):                         # S1, P1, S2, P2
        if z[k] - 1 >= lb[k]:
            r = list(z); r[k] = z[k] - 1; rezultati.append(r)
    return rezultati


def greedy(udp, katershet, n_vleresime=2000, n_fillestare=200, seed=0, cdo=50):
    """Multi-start greedy me te njejtin buxhet vleresimesh si Random Search."""
    rng = np.random.default_rng(seed)
    lb, ub = udp.get_bounds()
    X, F, historia = [], [], []
    fillimi = time.time()

    def vlereso(z):
        f = [float(v) for v in fitness_e_shpejte(udp, z)]
        X.append(z); F.append(f)
        if len(F) % cdo == 0:
            vlefshme = [fi[:2] for fi in F if e_vlefshme(fi)]
            hv = hypervolume_2d(vlefshme) if vlefshme else 0.0
            historia.append((len(F), hv * 10000, time.time() - fillimi))
        return f

    # 1) Pikat fillestare: n_fillestare zgjidhje te rastesishme
    for _ in range(n_fillestare):
        vlereso(zgjidhje_rastesore(rng, lb, ub, katershet))

    # 2) Fillojme nga zgjidhjet e vlefshme me J1 me te mire (me te shtrenjtat)
    fillestaret = sorted([i for i in range(len(F)) if e_vlefshme(F[i])], key=lambda i: F[i][0])
    for i in fillestaret:
        z, f = X[i], F[i]
        while len(F) < n_vleresime:
            me_e_mira, raporti_min = None, np.inf
            for r in levizjet(z, lb, ub):
                if len(F) >= n_vleresime:
                    break
                fr = vlereso(r)
                if not e_vlefshme(fr) or fr[1] >= f[1]:
                    continue
                raporti = (fr[0] - f[0]) / (f[1] - fr[1])   # sa rritet J1 per njesi kostoje te kursyer
                if raporti < raporti_min:
                    me_e_mira, raporti_min = (r, fr), raporti
            if me_e_mira is None:
                break                                   # s'ka me levizje -> nisim nga pika tjeter
            z, f = me_e_mira
        if len(F) >= n_vleresime:
            break
    return X, F, historia
