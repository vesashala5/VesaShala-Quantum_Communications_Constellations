"""Faza 5: rafinimi i 100 pikave te zgjedhura (me kosto J2 te fiksuar).

Per cdo pike te zgjedhjes optimale (hv_select): mbajme J2 = eta1*N1 + eta2*N2 konstant
(eta2 llogaritet nga eta1) dhe minimizojme J1 sipas 8 parametrave te orbitave dhe
ndarjes se kostos mes dy konstelacioneve, me (1+1)-ES (rregulli 1/5 i suksesit) dhe
ndonje hap +-1 ne S, P, F. Cdo ulje e J1 ne J2 te njejte e rrit direkt piket.
Konstelacioni i permiresuar pastaj "sweep"-ohet ne nje rrjete eta dhe shtohet ne arkiv.

Perdorimi (nga rrenja):
    .venv/Scripts/python -u solver/refine.py --minuta 60 --procese 3 --buxheti 300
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
from search import Arkivi, ARKIVI
from hv_select import zgjidh_k

ORB = [0, 1, 2, 3, 5, 6, 7, 8]                         # indekset e orbitave ne x
LBo = np.array([1.06, 0., 0., 0., 2.0, 0., 0., 0.])
UBo = np.array([1.8, 0.02, np.pi, 2 * np.pi, 3.5, 0.1, np.pi, 2 * np.pi])
INT_LB = np.array([4, 2, 0, 4, 2, 0]); INT_UB = np.array([10, 10, 9, 10, 10, 9])


def _kufijte_eta1(C, N1, N2):
    """Intervali i eta1 qe lejon eta2 = (C - eta1 N1)/N2 brenda [1, 1000]."""
    lo = max(1.0, (C - 1000.0 * N2) / N1)
    hi = min(1000.0, (C - 1.0 * N2) / N1)
    return lo, hi


def _vlereso(x, eta1, eta2):
    """J1 me rover-a optimale (inf nese e pavlefshme), dhe x i plote."""
    RO = search._RO
    try:
        gj = RO.gjeometria(x)
    except ValueError:
        return np.inf, None, None
    if gj[-1] < RO.ev.udp._min_sat_dist:
        return np.inf, None, None
    (q, j1, j2), = RO.vlereso(x, [(eta1, eta2)], gj)[0]
    if q is None:
        return np.inf, None, None
    z = list(x); z[4], z[9] = float(eta1), float(eta2); z[16:] = list(q)
    return j1, z, gj


def rafino(args):
    """Rafinon nje pike. Kthen listen e pikave te reja [(x, J1, J2), ...]."""
    x0, buxheti, seed = args
    rng = np.random.default_rng(seed)
    x0 = [float(v) for v in x0[:10]] + [int(v) for v in x0[10:]]
    N1 = x0[10] * x0[11]; N2 = x0[13] * x0[14]
    C = x0[4] * N1 + x0[9] * N2                      # J2 * 1e5, mbahet konstant
    lo, hi = _kufijte_eta1(C, N1, N2)
    if lo > hi:
        return []
    # gjendja: v = orbitat e normalizuara [0,1], t = pozicioni i eta1 ne [lo, hi] (log)
    v = (np.array([x0[k] for k in ORB]) - LBo) / (UBo - LBo)
    t = 0.5 if hi == lo else (np.log(x0[4]) - np.log(lo)) / (np.log(hi) - np.log(lo))
    ints = np.array(x0[10:16])

    def nderto(v, t, ints):
        n1 = ints[0] * ints[1]; n2 = ints[3] * ints[4]
        lo, hi = _kufijte_eta1(C, n1, n2)
        if lo > hi:
            return None, None, None
        e1 = float(np.exp(np.log(lo) + np.clip(t, 0, 1) * (np.log(hi) - np.log(lo))))
        e2 = (C - e1 * n1) / n2
        x = list(x0)
        o = LBo + np.clip(v, 0, 1) * (UBo - LBo)
        for k, val in zip(ORB, o):
            x[k] = float(val)
        x[10:16] = [int(i) for i in ints]
        return x, e1, min(max(e2, 1.0), 1000.0)

    x, e1, e2 = nderto(v, t, ints)
    f_best, z_best, _ = _vlereso(x, e1, e2)
    if not np.isfinite(f_best):
        return []
    f_fillim = f_best
    sigma = 0.02
    for _ in range(buxheti):
        v2, t2, i2 = v.copy(), t, ints.copy()
        r = rng.random()
        if r < 0.1:                                   # hap ne numrat e plote
            k = rng.integers(6)
            i2[k] = np.clip(i2[k] + rng.choice([-1, 1]), INT_LB[k], INT_UB[k])
        else:
            sa = rng.integers(1, 4)
            for k in rng.choice(9, size=sa, replace=False):
                if k == 8:
                    t2 = t2 + rng.normal() * sigma * 3
                else:
                    v2[k] += rng.normal() * sigma
            v2[[3, 7]] %= 1.0                         # argumenti i perigjeut eshte periodik
        x2, a, b = nderto(v2, t2, i2)
        if x2 is None:
            continue
        f, z, _ = _vlereso(x2, a, b)
        if f < f_best:
            f_best, z_best, v, t, ints = f, z, v2, float(np.clip(t2, 0, 1)), i2
            sigma = min(sigma * 1.5, 0.3)
        else:
            sigma = max(sigma * 0.92, 1e-4)           # rregulli 1/5 (perafersisht)
    if f_best >= f_fillim:
        return []
    # sweep i konstelacionit te permiresuar rreth kostos se tij
    RO = search._RO
    gj = RO.gjeometria(z_best)
    n1 = z_best[10] * z_best[11]; n2 = z_best[13] * z_best[14]
    g1 = np.log(z_best[4]); g2 = np.log(z_best[9])
    etat = [(float(np.exp(np.clip(g1 + a, 0, np.log(1000)))), float(np.exp(np.clip(g2 + b, 0, np.log(1000)))))
            for a in np.linspace(-1.5, 1.5, 7) for b in np.linspace(-1.5, 1.5, 7)]
    rez, _ = RO.vlereso(z_best, etat, gj)
    dalja = [(z_best, f_best, C / 1e5)]
    for (q, j1, j2), (a, b) in zip(rez, etat):
        if q is not None and j1 < 1.2 and j2 < 1.4:
            z = list(z_best); z[4], z[9] = a, b; z[16:] = list(q)
            dalja.append((z, j1, j2))
    return dalja


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minuta", type=float, default=60)
    ap.add_argument("--procese", type=int, default=3)
    ap.add_argument("--buxheti", type=int, default=300, help="vleresime per pike per kalim")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    a = ap.parse_args()

    ark = Arkivi()
    with np.load(ARKIVI) as d:
        ark.shto(d["X"], d["F"])
    _, hv = zgjidh_k(ark.F, 100)
    print(f"Fillimi: arkivi {len(ark.X)} pika, piket(100, optimale) = {-hv * 1e4:.2f}", flush=True)

    rng = np.random.default_rng(a.seed)
    fund = time.time() + a.minuta * 60
    t0, kalimi = time.time(), 0
    with mp.Pool(a.procese, initializer=search._init) as pool:
        while time.time() < fund:
            kalimi += 1
            zgj, _ = zgjidh_k(ark.F, 100)
            detyrat = [(ark.X[i], a.buxheti, int(rng.integers(1 << 30))) for i in zgj]
            permiresime = 0
            for dalja in pool.imap_unordered(rafino, detyrat):
                if dalja:
                    permiresime += 1
                    ark.shto([z for z, _, _ in dalja], [[j1, j2] for _, j1, j2 in dalja])
                if time.time() > fund:
                    break
            _, hv = zgj_hv = zgjidh_k(ark.F, 100)
            print(f"[{(time.time() - t0) / 60:6.1f} min] kalimi {kalimi}: {permiresime}/100 pika u permiresuan, "
                  f"arkivi {len(ark.X)}, piket(100, optimale) = {-hv * 1e4:.2f}", flush=True)
            ark.ruaj(ARKIVI)
    print("FUND", flush=True)


if __name__ == "__main__":
    main()
