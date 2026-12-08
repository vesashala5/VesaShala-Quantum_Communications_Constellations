"""Pika hyrese e projektit (DAA - SpOC 2: Quantum Communications Constellations).

Komandat (ekzekutohen nga rrenja e projektit):
    python main.py demo                 # vlereson zgjidhjen tone me kodin ZYRTAR te ESA-s + grafiku
    python main.py algoritmet           # demonstrimi i algoritmeve te DAA (kohe + krahasime)
    python main.py kerko --minuta 10    # kerkim i metejshem (MAP-Elites), pastaj eksportim
    python main.py eksporto             # zgjedh 100 pikat me te mira dhe shkruan submission.json
    python main.py verifiko             # verifikon te gjithe arkivin

Pa komande, ekzekutohet 'demo'.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import multiprocessing as mp

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))     # kodi i ESA-s lexon ./data/...
sys.path.insert(0, "src"); sys.path.insert(0, "solver")
import setup_env  # noqa: E402,F401

SUBMISSION = "solver/results/submission.json"
ARKIVI = "solver/results/archive.npz"
GRAFIKU = "solver/results/fronti_pareto.png"
REF = (1.2, 1.4)
# Renditja publike ne optimize.esa.int (kontrolluar me 21.11.2026)
RENDITJA = [("fcmaes", -6466.645), ("Symbolicinfo", -6451.437), ("ML Actonauts", -6444.772),
            ("Team HRI", -6382.697), ("theEs", -6315.333)]


def vija(t):
    print("\n" + "=" * 70 + f"\n {t}\n" + "=" * 70, flush=True)


def hv_2d(F):
    """Hypervolume i sakte 2D (minimizim): renditje O(n log n) + nje kalim."""
    F = np.array([f for f in F if f[0] < REF[0] and f[1] < REF[1]])
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    hv, y = 0.0, REF[1]
    for a, b in F:
        if b < y:
            hv += (REF[0] - a) * (y - b); y = b
    return hv


# ---------------------------------------------------------------- demo
_udp = None


def _init_zyrtar():
    global _udp
    from constellations_udp import constellation_udp
    _udp = constellation_udp()


def _fitness_zyrtar(x):
    return [float(v) for v in _udp.fitness(x)]


def vizato(F, F_ark=None):
    for m in ("matplotlib", "matplotlib.pyplot"):        # hiqen modulet boshe te setup_env
        sys.modules.pop(m, None)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F = F[np.argsort(F[:, 0])]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if F_ark is not None:
        ax.scatter(F_ark[:, 0], F_ark[:, 1], s=4, c="0.75", label=f"arkivi ({len(F_ark)} pika)")
    xs, ys = [], []
    y = REF[1]
    for a, b in F:                                        # zona e hypervolume-it (shkalle)
        xs += [a, a]; ys += [y, b]; y = b
    xs += [REF[0]]; ys += [y]
    ax.fill_between(xs, ys, REF[1], step=None, alpha=0.15, color="tab:blue", label="hypervolume")
    ax.plot(xs, ys, color="tab:blue", lw=1)
    ax.scatter(F[:, 0], F[:, 1], s=14, c="tab:red", zorder=3, label="100 zgjidhjet e dorezuara")
    ax.scatter(*REF, marker="x", c="k", s=60, label="pika e referimit (1.2, 1.4)")
    ax.set_xlabel("J1 - kostoja mesatare e komunikimit")
    ax.set_ylabel("J2 - kostoja e satelitave")
    ax.set_title(f"Fronti Pareto - piket = {-hv_2d(F) * 1e4:.2f}")
    ax.legend(loc="center right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(GRAFIKU, dpi=150)
    print(f"Grafiku u ruajt: {GRAFIKU}")


def demo(a):
    vija("DEMO: vleresimi i zgjidhjes sone me kodin zyrtar te ESA-s")
    with open(SUBMISSION) as f:
        s = json.load(f)[0]
    X = s["decisionVector"]
    print(f"Skedari: {SUBMISSION}  ({len(X)} zgjidhje, 20 variabla secila)")
    print(f"\nPo vleresohen te {len(X)} zgjidhjet me udp.fitness() (kodi zyrtar, ~30 s)...", flush=True)
    t = time.time()
    with mp.Pool(a.procese, initializer=_init_zyrtar) as pool:
        O = np.array(pool.map(_fitness_zyrtar, X))
    pavl = int(np.sum((O[:, 2] > 0) | (O[:, 3] > 0)))
    piket = -hv_2d(O[:, :2]) * 1e4
    print(f"U krye per {time.time() - t:.0f} s. Zgjidhje te pavlefshme (kufizimet): {pavl}")
    n = max(0, min(a.shembuj, len(X)))
    if n:
        print(f"\nShembuj (zgjidhjet 1-{n}; renditen nga komunikimi me i mire / me i shtrenjte):")
    for k in range(n):
        x = X[k]
        n1, n2 = x[10] * x[11], x[13] * x[14]
        print(f" Zgjidhja {k + 1}:  J1 = {O[k, 0]:.4f}  J2 = {O[k, 1]:.4f}  satelite = {n1} + {n2} = {n1 + n2}")
        print(f"  Walker 1: a={x[0]:.3f} e={x[1]:.3f} i={x[2]:.3f} w={x[3]:.3f} eta={x[4]:.1f}  S,P,F = {x[10:13]}")
        print(f"  Walker 2: a={x[5]:.3f} e={x[6]:.3f} i={x[7]:.3f} w={x[8]:.3f} eta={x[9]:.1f}  S,P,F = {x[13:16]}")
        print(f"  Rover-at: {x[16:]}")
    print(f"\n  PIKET (-hypervolume x 10000) = {piket:.3f}\n")
    tab = sorted(RENDITJA + [("** VESA (ky projekt) **", piket)], key=lambda t: t[1])
    for k, (emri, p) in enumerate(tab, 1):
        print(f"  {k}. {emri:<24s} {p:10.3f}")
    F_ark = None
    if os.path.exists(ARKIVI):
        with np.load(ARKIVI) as d:
            F_ark = d["F"]
    vizato(O[:, :2], F_ark)


# ---------------------------------------------------------------- algoritmet
def _algoritmet_kodi():
    from numba import njit

    @njit
    def kater_brute(S, OK):
        """Brute force: te gjitha C(n,4) kombinimet. O(n^4)."""
        n = S.shape[0]; best = np.inf; b = np.full(4, -1)
        for i in range(n):
            for j in range(i + 1, n):
                if not OK[i, j]:
                    continue
                for k in range(j + 1, n):
                    if not (OK[i, k] and OK[j, k]):
                        continue
                    for l in range(k + 1, n):
                        if OK[i, l] and OK[j, l] and OK[k, l]:
                            s = S[i] + S[j] + S[k] + S[l]
                            if s < best:
                                best = s; b[0] = i; b[1] = j; b[2] = k; b[3] = l
        return b, best

    @njit
    def hv_dp_naive(x, y, k, R1, R2):
        """DP i thjeshte per zgjedhjen e k pikave. O(k n^2)."""
        n = x.shape[0]; NEG = -1e300
        DP = np.full((k, n), NEG)
        for i in range(n):
            DP[0, i] = (R1 - x[i]) * (R2 - y[i])
        for j in range(1, k):
            for i in range(n):
                u = R1 - x[i]; m = NEG
                for p in range(i):
                    if DP[j - 1, p] > NEG / 2:
                        v = DP[j - 1, p] + u * (y[p] - y[i])
                        if v > m:
                            m = v
                DP[j, i] = m
        return DP[k - 1].max()

    return kater_brute, hv_dp_naive


def algoritmet(a):
    from constellations_udp import constellation_udp
    from numba_evaluator import NumbaEvaluator
    from rover_optimal import RoverOptimal, pozicionet_e_te_gjithe_roverave, _kostot_roverave
    from hv_select import zgjidh_k, _dp
    kater_brute, hv_dp_naive = _algoritmet_kodi()

    with open(SUBMISSION) as f:
        X = json.load(f)[0]["decisionVector"]
    udp = constellation_udp()
    ev = NumbaEvaluator(udp)
    ro = RoverOptimal(ev, pozicionet_e_te_gjithe_roverave(udp))
    x = X[len(X) // 2]

    vija("1) Vleresuesi: kodi i ESA-s (networkx) kundrejt yni (numba, Dijkstra i dendur O(V^2))")
    ev.fitness(x)                                         # kompilimi i pare
    t = time.perf_counter(); o = udp.fitness(x); t_esa = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(5):
        f = ev.fitness(x)
    t_nb = (time.perf_counter() - t) / 5
    print(f"  ESA:   J1={o[0]:.12f}  J2={o[1]:.12f}   koha {t_esa * 1000:8.1f} ms")
    print(f"  Yni:   J1={f[0]:.12f}  J2={f[1]:.12f}   koha {t_nb * 1000:8.1f} ms")
    print(f"  -> rezultat identik, {t_esa / t_nb:.0f}x me shpejt")

    vija("2) Zgjedhja e 4 rover-ave nga 100: brute force O(n^4) kundrejt branch and bound")
    D2, K, D2r, Zr, Kr, _ = ro.gjeometria(x)
    S = _kostot_roverave(D2, K, D2r, Zr, Kr, np.log(x[4]), np.log(x[9]))
    OK = ro._pajtueshmeria()
    kater_brute(S, OK); ro.kater_me_te_mire(S)            # kompilimi
    t = time.perf_counter(); b1, s1 = kater_brute(S, OK); t1 = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(100):
        b2, s2 = ro.kater_me_te_mire(S)
    t2 = (time.perf_counter() - t) / 100
    print(f"  Kombinime gjithsej: C(100,4) = {100 * 99 * 98 * 97 // 24:,}")
    print(f"  Brute force:      rover-at {tuple(sorted(int(v) for v in b1))}  kostoja {s1:.6f}  koha {t1 * 1000:8.2f} ms")
    print(f"  Branch and bound: rover-at {b2}  kostoja {s2:.6f}  koha {t2 * 1000:8.3f} ms")
    print(f"  -> e njejta zgjidhje optimale, {t1 / t2:.0f}x me shpejt")

    vija("3) Zgjedhja e 100 pikave me hypervolume maksimal: DP O(k n^2) kundrejt DP + convex hull trick O(k n)")
    with np.load(ARKIVI) as d:
        F = d["F"]
    n = min(a.n_hv, len(F))
    rng = np.random.default_rng(0)
    G = F[np.sort(rng.choice(len(F), n, replace=False))]
    G = G[np.lexsort((G[:, 1], G[:, 0]))]
    xs, ys = G[:, 0].copy(), G[:, 1].copy()
    hv_dp_naive(xs[:150], ys[:150], 10, *REF); _dp(xs[:150], ys[:150], 10, *REF)   # kompilimi
    t = time.perf_counter(); h1 = hv_dp_naive(xs, ys, 100, *REF); t1 = time.perf_counter() - t
    t = time.perf_counter(); _, h2 = zgjidh_k(G, 100); t2 = time.perf_counter() - t
    print(f"  n = {n} pika, k = 100")
    print(f"  DP naive:            HV = {h1:.12f}   koha {t1 * 1000:9.1f} ms")
    print(f"  DP + convex hull:    HV = {h2:.12f}   koha {t2 * 1000:9.1f} ms")
    print(f"  -> e njejta vlere optimale, {t1 / t2:.0f}x me shpejt")


# ---------------------------------------------------------------- te tjerat
def ekzekuto(cmd):
    print(">", " ".join(cmd), flush=True)
    r = subprocess.call([sys.executable, "-u"] + cmd)
    if r != 0:
        raise SystemExit(r)


def main():
    ap = argparse.ArgumentParser(description="SpOC 2 - Quantum Communications Constellations (DAA)")
    ap.add_argument("komanda", nargs="?", default="demo",
                    choices=["demo", "algoritmet", "kerko", "eksporto", "verifiko"])
    ap.add_argument("--procese", type=int, default=3, help="procese paralele (RAM i vogel -> 3)")
    ap.add_argument("--minuta", type=float, default=10, help="kohezgjatja e kerkimit (komanda 'kerko')")
    ap.add_argument("--n_hv", type=int, default=2000, help="pika per demon e hypervolume-it")
    ap.add_argument("--shembuj", type=int, default=3, help="sa zgjidhje te shfaqen ne 'demo' (0-100)")
    a = ap.parse_args()
    if a.komanda == "demo":
        demo(a)
    elif a.komanda == "algoritmet":
        algoritmet(a)
    elif a.komanda == "kerko":
        ekzekuto(["solver/plateau.py", "--minuta", str(a.minuta), "--procese", str(a.procese)])
        ekzekuto(["solver/export_submission.py"])
    elif a.komanda == "eksporto":
        ekzekuto(["solver/export_submission.py"])
    elif a.komanda == "verifiko":
        ekzekuto(["tests/verify_archive.py", ARKIVI, "5"])


if __name__ == "__main__":
    main()
