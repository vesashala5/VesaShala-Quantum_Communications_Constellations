"""Faza 4: kerkimi global i konstelacioneve (algoritem evolucionar me arkiv Pareto).

Gjenomi: 14 variablat e konstelacioneve + log(eta1), log(eta2). Rover-at NUK jane ne
gjenom: per cdo femije zgjidhen 4 rover-at optimale (rover_optimal.py).

Cikli (steady-state, i ngjashem me SMS-EMOA):
  1) Prindi zgjidhet nga arkivi (gjysma uniform, gjysma sipas kontributit ne hypervolume).
  2) Femija: mutacion me shkalle te rastesishme (nga lokale deri globale), ndonjehere
     kryqezim qe shkembe nje konstelacion te tere (Walker 1 ose 2) me nje prind tjeter,
     ndonjehere nje zgjidhje krejt e rastesishme (imigrant).
  3) Gjeometria e femijes llogaritet nje here; vleresohen disa cifte eta rreth prindit.
  4) Pikat e vlefshme hyjne ne arkiv (mbahen vetem pikat jo te dominuara).
Vleresimet behen paralelisht ne n procese; arkivi ruhet ne disk dhe kerkimi rifillon prej tij.

Perdorimi (nga rrenja):
    .venv/Scripts/python -u solver/search.py --minuta 60 --procese 3
"""
import argparse
import os
import sys
import time
import multiprocessing as mp
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rrenja e projektit: punon nga cdo folder
sys.path.insert(0, 'src')
import setup_env  # noqa: F401

ARKIVI = "solver/results/archive.npz"
FILLIMI = "solver/results/rover_rescore.npz"
REF = (1.2, 1.4)
LB = np.array([1.06, 0., 0., 0., 2.0, 0., 0., 0., 4, 2, 0, 4, 2, 0, 0.0, 0.0])
UB = np.array([1.8, 0.02, np.pi, 2 * np.pi, 3.5, 0.1, np.pi, 2 * np.pi, 10, 10, 9, 10, 10, 9,
               np.log(1000.0), np.log(1000.0)])
INT = np.zeros(16, bool); INT[8:14] = True
BLLOKU1 = [0, 1, 2, 3, 8, 9, 10, 14]          # Walker 1 (+ log eta1)
BLLOKU2 = [4, 5, 6, 7, 11, 12, 13, 15]        # Walker 2 (+ log eta2)
N_ETA = 6                                     # cifte eta per femije


# ---------- konvertimi gjenom <-> x (20 variabla te ESA-s) ----------
def gjenom_ne_x(g, roverat=(0, 1, 2, 3)):
    return [float(g[0]), float(g[1]), float(g[2]), float(g[3]), float(np.exp(g[14])),
            float(g[4]), float(g[5]), float(g[6]), float(g[7]), float(np.exp(g[15])),
            int(g[8]), int(g[9]), int(g[10]), int(g[11]), int(g[12]), int(g[13])] + list(roverat)


def x_ne_gjenom(x):
    x = np.asarray(x, float)
    return np.r_[x[0:4], x[5:9], x[10:16], np.log(x[4]), np.log(x[9])]


# ---------- puna ne procese ----------
_RO = None


def _init():
    global _RO
    from constellations_udp import constellation_udp
    from numba_evaluator import NumbaEvaluator
    from rover_optimal import RoverOptimal, pozicionet_e_te_gjithe_roverave
    udp = constellation_udp()
    _RO = RoverOptimal(NumbaEvaluator(udp), pozicionet_e_te_gjithe_roverave(udp))


def vlereso_femijen(args):
    """args = (gjenomi, lista e (log_eta1, log_eta2)). Kthen [(x, J1, J2), ...] te vlefshme."""
    g, etat = args
    x = gjenom_ne_x(g)
    try:
        gj = _RO.gjeometria(x)
    except ValueError:                        # SGP4 deshtoi (orbite e pamundur)
        return []
    if gj[-1] < _RO.ev.udp._min_sat_dist:    # kufizimi i satelitave (nuk varet nga eta)
        return []
    rez, _ = _RO.vlereso(x, [(np.exp(a), np.exp(b)) for a, b in etat], gj)
    dalja = []
    for (q, j1, j2), (a, b) in zip(rez, etat):
        if q is not None and j1 < REF[0] and j2 < REF[1]:
            z = list(x); z[4], z[9] = float(np.exp(a)), float(np.exp(b)); z[16:] = list(q)
            dalja.append((z, j1, j2))
    return dalja


# ---------- arkivi Pareto ----------
class Arkivi:
    def __init__(self):
        self.X = np.zeros((0, 20)); self.F = np.zeros((0, 2))

    def shto(self, X, F):
        if len(X) == 0:
            return
        X = np.vstack([self.X, np.asarray(X, float)]); F = np.vstack([self.F, np.asarray(F, float)])
        rendi = np.lexsort((F[:, 1], F[:, 0]))
        mbaj, j2_min = [], np.inf
        for k in rendi:
            if F[k, 1] < j2_min:
                mbaj.append(k); j2_min = F[k, 1]
        self.X, self.F = X[mbaj], F[mbaj]        # renditur sipas J1 rrites, J2 zbrites

    def kontributet(self):
        P = self.F
        lart = np.r_[REF[1], P[:-1, 1]]; djathtas = np.r_[P[1:, 0], REF[0]]
        return (djathtas - P[:, 0]) * (lart - P[:, 1])

    def hv(self):
        return float(np.sum((REF[0] - self.F[:, 0]) * (np.r_[REF[1], self.F[:-1, 1]] - self.F[:, 1])))

    def piket_100(self):
        """Piket me 100 pika (heqje lakmitare e kontributit me te vogel; faza 6 jep optimumin)."""
        P = self.F.copy()
        while len(P) > 100:
            lart = np.r_[REF[1], P[:-1, 1]]; djathtas = np.r_[P[1:, 0], REF[0]]
            P = np.delete(P, np.argmin((djathtas - P[:, 0]) * (lart - P[:, 1])), 0)
        return -1e4 * float(np.sum((REF[0] - P[:, 0]) * (np.r_[REF[1], P[:-1, 1]] - P[:, 1])))

    def ruaj(self, rruga):
        np.savez(rruga + ".tmp.npz", X=self.X, F=self.F)
        for prova in range(10):                   # ne Windows skedari mund te jete i hapur perkohesisht
            try:
                os.replace(rruga + ".tmp.npz", rruga)
                return
            except PermissionError:
                time.sleep(1)
        print("KUJDES: arkivi nuk u ruajt kete here (skedari i zene)", flush=True)


# ---------- operatoret evolucionare ----------
def zgjidh_prindin(rng, ark, kontr):
    if rng.random() < 0.5:
        return x_ne_gjenom(ark.X[rng.integers(len(ark.X))])
    p = kontr / kontr.sum()
    return x_ne_gjenom(ark.X[rng.choice(len(p), p=p)])


def rregullo(g):
    g = np.clip(g, LB, UB)
    for k in (3, 7):                              # argumenti i perigjeut eshte periodik
        g[k] = g[k] % (2 * np.pi)
    g[INT] = np.round(g[INT])
    return g


def femije(rng, ark, kontr):
    r = rng.random()
    if r < 0.05 or len(ark.X) < 2:                # imigrant krejt i rastesishem
        g = LB + rng.random(16) * (UB - LB)
        return rregullo(g)
    g = zgjidh_prindin(rng, ark, kontr)
    if r < 0.25:                                  # kryqezim: nje Walker i tere nga prindi tjeter
        h = zgjidh_prindin(rng, ark, kontr)
        blloku = BLLOKU1 if rng.random() < 0.5 else BLLOKU2
        g[blloku] = h[blloku]
    # mutacion: shkalla log-uniforme nga 1e-3 deri 0.3 e intervalit
    shkalla = np.exp(rng.uniform(np.log(1e-3), np.log(0.3)))
    sa = rng.integers(1, 5)                       # sa variabla te vazhdueshme ndryshojne
    vazhd = np.where(~INT)[0]
    for k in rng.choice(vazhd, size=sa, replace=False):
        g[k] += rng.normal() * shkalla * (UB[k] - LB[k])
    if rng.random() < 0.3:                        # ndryshim i nje numri te plote (S, P ose F)
        k = rng.integers(8, 14)
        g[k] += rng.choice([-1, 1]) * (1 + (rng.random() < 0.2))
    return rregullo(g)


def etat_rreth(rng, g):
    """Cifti i prindit + N_ETA-1 cifte te zhvendosura (shkalle e rastesishme)."""
    out = [(g[14], g[15])]
    for _ in range(N_ETA - 1):
        s = np.exp(rng.uniform(np.log(0.02), np.log(1.5)))
        a = np.clip(g[14] + rng.normal() * s, 0.0, np.log(1000.0))
        b = np.clip(g[15] + rng.normal() * s, 0.0, np.log(1000.0))
        if rng.random() < 0.15:
            a = np.log(1000.0)
        if rng.random() < 0.15:
            b = np.log(1000.0)
        out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minuta", type=float, default=30)
    ap.add_argument("--procese", type=int, default=3)
    ap.add_argument("--tufa", type=int, default=24, help="femije per tufe")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    a = ap.parse_args()

    ark = Arkivi()
    burimi = ARKIVI if os.path.exists(ARKIVI) else FILLIMI
    with np.load(burimi) as d:                    # 'with' e mbyll skedarin (ndryshe Windows e bllokon)
        ark.shto(d["X"], d["F"])
    print(f"Arkivi nga {burimi}: {len(ark.X)} pika, piket(100) = {ark.piket_100():.1f}", flush=True)

    rng = np.random.default_rng(a.seed)
    fund = time.time() + a.minuta * 60
    vleresime, t0, t_ruajtje, t_log = 0, time.time(), time.time(), time.time()
    with mp.Pool(a.procese, initializer=_init) as pool:
        while time.time() < fund:
            kontr = ark.kontributet() + 1e-12
            detyrat = []
            for _ in range(a.tufa):
                g = femije(rng, ark, kontr)
                detyrat.append((g, etat_rreth(rng, g)))
            for dalja in pool.imap_unordered(vlereso_femijen, detyrat):
                if dalja:
                    ark.shto([z for z, _, _ in dalja], [[j1, j2] for _, j1, j2 in dalja])
            vleresime += len(detyrat)
            if time.time() - t_log > 60:
                print(f"[{(time.time() - t0) / 60:6.1f} min] femije {vleresime:7d} "
                      f"({vleresime / (time.time() - t0):.0f}/s)  arkivi {len(ark.X):4d}  "
                      f"piket(100) = {ark.piket_100():.1f}", flush=True)
                t_log = time.time()
            if time.time() - t_ruajtje > 300:
                ark.ruaj(ARKIVI); t_ruajtje = time.time()
    ark.ruaj(ARKIVI)
    print(f"FUND: femije {vleresime}, arkivi {len(ark.X)}, piket(100) = {ark.piket_100():.1f}", flush=True)


if __name__ == "__main__":
    main()
