"""Faza 5b: kerkim i fokusuar ne "pllaje" (J2 > 0.1), me diversitet (MAP-Elites).

Analiza tregoi se ~94% e hypervolume-it vjen nga J2 > 0.1, ku eta1 = eta2 = 1000 dhe
J2 = (N1 + N2) / 100. Aty problemi behet me nje objektiv per cdo "nishe" n = N1 + N2:
gjej konstelacionin me J1 me te vogel.

  - eta fiksohet ne 1000 -> nje vleresim i vetem eta per femije (~3x me shpejt).
  - Per cdo n mbahen K konstelacionet me te mira (jo vetem 1) -> mbijetojne "lugina" te ndryshme.
  - Prindi zgjidhet uniform mbi nishet -> eksplorim i balancuar.
  - Ne fund, per me te miret e cdo nishe beme sweep me eta < 1000 (mbushim shkallet).
Rezultatet shtohen ne arkivin e perbashket (solver/results/archive.npz).

Perdorimi (nga rrenja):
    .venv/Scripts/python -u solver/plateau.py --minuta 60 --procese 3
"""
import argparse
import os
import sys
import time
import multiprocessing as mp
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src'); sys.path.insert(0, 'solver')
import setup_env  # noqa: F401
import search
from search import Arkivi, ARKIVI, LB, UB, INT, BLLOKU1, BLLOKU2, gjenom_ne_x, x_ne_gjenom, rregullo
from hv_select import zgjidh_k

NISHET = "solver/results/plateau_niches.npz"
L1000 = np.log(1000.0)
K = 8                                          # konstelacione per nishe


def vlereso_1000(g):
    """J1 me eta1 = eta2 = 1000 dhe rover-a optimale. Kthen (x, J1) ose None."""
    g = g.copy(); g[14] = g[15] = L1000
    x = gjenom_ne_x(g)
    RO = search._RO
    try:
        gj = RO.gjeometria(x)
    except ValueError:
        return None
    if gj[-1] < RO.ev.udp._min_sat_dist:
        return None
    (q, j1, j2), = RO.vlereso(x, [(1000.0, 1000.0)], gj)[0]
    if q is None or j1 >= 1.2:
        return None
    x[16:] = list(q)
    return x, j1


def sweep_poshte(x):
    """Sweep i eta-ve nen 1000 per nje konstelacion (mbush hapat mes nisheve)."""
    RO = search._RO
    gj = RO.gjeometria(x)
    g = np.geomspace(250.0, 1000.0, 10)
    etat = [(a, b) for a in g for b in g]
    rez, _ = RO.vlereso(x, etat, gj)
    out = []
    for (q, j1, j2), (a, b) in zip(rez, etat):
        if q is not None and j1 < 1.2 and j2 < 1.4:
            z = list(x); z[4], z[9] = float(a), float(b); z[16:] = list(q)
            out.append((z, j1, j2))
    return out


class Nishet:
    """n = N1 + N2 -> lista e (J1, x), me se shumti K, e renditur."""

    def __init__(self):
        self.d = {}

    def shto(self, x, j1):
        n = int(x[10]) * int(x[11]) + int(x[13]) * int(x[14])
        if n > 140:                            # J2 = n/100 duhet te jete < 1.4
            return False
        lst = self.d.setdefault(n, [])
        if len(lst) >= K and j1 >= lst[-1][0]:
            return False
        for j, (f, z) in enumerate(lst):       # pa dublikata te te njejtit konstelacion
            if abs(f - j1) < 1e-12:
                return False
        lst.append((j1, list(x))); lst.sort(key=lambda t: t[0])
        del lst[K:]
        return True

    def prind(self, rng):
        n = list(self.d)[rng.integers(len(self.d))]
        lst = self.d[n]
        return x_ne_gjenom(lst[min(int(rng.exponential(2.0)), len(lst) - 1)][1])

    def ruaj(self):
        X = [z for lst in self.d.values() for _, z in lst]
        F = [f for lst in self.d.values() for f, _ in lst]
        np.savez(NISHET, X=np.array(X, float), F=np.array(F))


def femije(rng, nishet):
    r = rng.random()
    if r < 0.05:
        return rregullo(LB + rng.random(16) * (UB - LB))
    g = nishet.prind(rng)
    if r < 0.30:                               # kryqezim: nje Walker i tere nga nje nishe tjeter
        h = nishet.prind(rng)
        blloku = BLLOKU1 if rng.random() < 0.5 else BLLOKU2
        g[blloku] = h[blloku]
    shkalla = np.exp(rng.uniform(np.log(1e-4), np.log(0.3)))
    vazhd = [0, 1, 2, 3, 4, 5, 6, 7]
    for k in rng.choice(vazhd, size=rng.integers(1, 4), replace=False):
        g[k] += rng.normal() * shkalla * (UB[k] - LB[k])
    if rng.random() < 0.35:
        k = rng.integers(8, 14)
        g[k] += rng.choice([-1, 1])
    return rregullo(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minuta", type=float, default=60)
    ap.add_argument("--procese", type=int, default=3)
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    ark = Arkivi()
    with np.load(ARKIVI) as d:
        ark.shto(d["X"], d["F"])
    _, hv = zgjidh_k(ark.F, 100)
    print(f"Arkivi: {len(ark.X)} pika, piket(100) = {-hv * 1e4:.2f}", flush=True)

    nishet = Nishet()
    if os.path.exists(NISHET):
        with np.load(NISHET) as d:
            for x, f in zip(d["X"], d["F"]):
                nishet.shto(list(x), float(f))
    # fara: konstelacionet e arkivit, rivleresuar me eta = 1000
    with mp.Pool(a.procese, initializer=search._init) as pool:
        unike = {}
        for x in ark.X:
            unike.setdefault(tuple(np.round(np.r_[x[:4], x[5:9], x[10:16]], 10)), x)
        for r in pool.imap_unordered(vlereso_1000, [x_ne_gjenom(x) for x in unike.values()], chunksize=16):
            if r:
                nishet.shto(*r)
        print(f"Nishe: {len(nishet.d)} (nga {len(unike)} konstelacione te arkivit)", flush=True)

        fund = time.time() + a.minuta * 60
        t0, t_log, n_fem, n_hyr = time.time(), time.time(), 0, 0
        while time.time() < fund:
            tufa = [femije(rng, nishet) for _ in range(48)]
            for r in pool.imap_unordered(vlereso_1000, tufa, chunksize=4):
                if r and nishet.shto(*r):
                    n_hyr += 1
            n_fem += len(tufa)
            if time.time() - t_log > 60:
                me_te_mirat = sorted((n, lst[0][0]) for n, lst in nishet.d.items())
                F = np.array([[j1, n / 100] for n, j1 in me_te_mirat])
                Fall = np.vstack([ark.F, F])
                _, hv = zgjidh_k(Fall, 100)
                print(f"[{(time.time() - t0) / 60:6.1f} min] femije {n_fem} ({n_fem / (time.time() - t0):.0f}/s), "
                      f"hyrje te reja {n_hyr}, piket(100, arkivi + nishet) = {-hv * 1e4:.2f}", flush=True)
                t_log = time.time()
                nishet.ruaj()
        nishet.ruaj()

        # Fundi: sweep nen 1000 per 3 me te mirat e cdo nishe, dhe shtimi ne arkiv
        kandidate = [z for lst in nishet.d.values() for _, z in lst[:3]]
        F1000 = np.array([[lst[0][0], n / 100] for n, lst in nishet.d.items()])
        _, hv_para = zgjidh_k(np.vstack([ark.F, F1000]), 100)
        print(f"Para sweep-it (vetem eta = 1000): piket = {-hv_para * 1e4:.2f}", flush=True)
        print(f"Sweep i eta-ve (250..1000) per {len(kandidate)} konstelacionet me te mira...", flush=True)
        for out in pool.imap_unordered(sweep_poshte, kandidate):
            if out:
                ark.shto([z for z, _, _ in out], [[j1, j2] for _, j1, j2 in out])
        for lst in nishet.d.values():
            for f, z in lst:
                n = int(z[10]) * int(z[11]) + int(z[13]) * int(z[14])
                zz = list(z); zz[4] = zz[9] = 1000.0
                ark.shto([zz], [[f, n / 100]])
    ark.ruaj(ARKIVI)
    _, hv = zgjidh_k(ark.F, 100)
    print(f"Pas sweep-it: piket = {-hv * 1e4:.2f}  (sweep-i i eta-ve shtoi {(hv - hv_para) * 1e4:.2f} pike)", flush=True)
    print(f"FUND: arkivi {len(ark.X)}, piket(100, optimale) = {-hv * 1e4:.2f}", flush=True)


if __name__ == "__main__":
    main()
