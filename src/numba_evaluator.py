"""Vleresuesi numba per SpOC 2 - Quantum Communications Constellations.

Jep te njejtat rezultate si udp.fitness i ESA-s (verifikuar ne tests/verify_evaluator.py),
por shume me shpejt:
  1) Grafi per cdo epoke ndertohet ne nje cikel te kompiluar (numba), pa matrica te perkohshme.
  2) Dijkstra "e dendur" O(N^2) ne numba, vetem nga 4 rover-at (grafi eshte i padrejtuar).
  3) Kufizimi i rover-ave llogaritet me numpy (jo me cdist + lambda Python).

Perdorimi:
    ev = NumbaEvaluator(udp)
    f = ev.fitness(x)          # [J1, J2, kufizimi_roverave, kufizimi_satelitave]
"""
import numpy as np
from numba import njit

N_ROVERS = 4
N_MOTHERSHIPS = 7
R_P = 6378137.0 / 1000.0           # rrezja e planetit (km)
LOS = 1.05 * R_P                   # vija e shikimit duhet te kaloje mbi 1.05 R
EPS_Z = np.cos(np.pi / 3)          # kosinusi i kendit maksimal te zenitit
DENIMI = 1e4                       # kostoja kur nje anije nuk arrin nje rover


@njit(cache=True, fastmath=False)
def _grafi_epokes(P, N1, log_eta1, log_eta2, W):
    """Mbush matricen W (N x N) per nje epoke; kthen distancen minimale te lidhjeve.

    Ndjek saktesisht build_graph + qkd_metric te ESA-s (i > j, eta sipas j).
    W[i, j] = 0 do te thote "nuk ka lidhje" (si te networkx.from_numpy_array).
    """
    N = P.shape[0]
    d_min = np.inf
    for i in range(N):
        xi, yi, zi = P[i, 0], P[i, 1], P[i, 2]
        norma_i = np.sqrt(xi * xi + yi * yi + zi * zi)
        eshte_rover = (N - i) <= N_ROVERS
        W[i, i] = 0.0
        for j in range(i):
            dx, dy, dz = P[j, 0] - xi, P[j, 1] - yi, P[j, 2] - zi
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 1e-6:
                los = norma_i
                cos_z = 0.0
            else:
                h1 = (xi * dx + yi * dy + zi * dz) / d
                arg = norma_i * norma_i - h1 * h1
                los = np.sqrt(arg) if arg > 1e-6 else 0.0
                cos_z = (dx * xi + dy * yi + dz * zi) / (d * norma_i)
            w = 0.0
            if los >= LOS or cos_z > 0:
                w = -(log_eta1 if j < N1 else log_eta2) + 2.0 * np.log(d)
                if w < 0:
                    w = 1e3
                if eshte_rover:
                    if cos_z >= EPS_Z:
                        w += 1.0 / np.sin(np.pi / 2 - np.arccos(cos_z))
                    else:
                        w = 0.0
                if d < d_min:
                    d_min = d
            W[i, j] = w
            W[j, i] = w
    return d_min


@njit(cache=True)
def _dijkstra_dendur(W, burimi, dist, vizituar):
    """Dijkstra O(N^2) mbi matricen e dendur W nga nje burim. Mbush 'dist'."""
    N = W.shape[0]
    for k in range(N):
        dist[k] = np.inf
        vizituar[k] = False
    dist[burimi] = 0.0
    for _ in range(N):
        u, du = -1, np.inf
        for k in range(N):
            if not vizituar[k] and dist[k] < du:
                u, du = k, dist[k]
        if u < 0:
            break
        vizituar[u] = True
        for v in range(N):
            w = W[u, v]
            if w != 0.0 and not vizituar[v]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd


@njit(cache=True)
def _j1_dhe_dmin(pos, N1, log_eta1, log_eta2):
    """Kostoja mesatare (para normalizimit /34) mbi epokat 1..E-1 dhe d_min."""
    N, E = pos.shape[0], pos.shape[1]
    W = np.empty((N, N))
    P = np.empty((N, 3))
    dist = np.empty(N)
    vizituar = np.empty(N, dtype=np.bool_)
    a0 = N - N_ROVERS - N_MOTHERSHIPS
    f1, d_min = 0.0, np.inf
    for ep in range(1, E):
        for k in range(N):
            P[k, 0], P[k, 1], P[k, 2] = pos[k, ep, 0], pos[k, ep, 1], pos[k, ep, 2]
        d = _grafi_epokes(P, N1, log_eta1, log_eta2, W)
        if d < d_min:
            d_min = d
        totali = 0.0
        for r in range(N - N_ROVERS, N):
            _dijkstra_dendur(W, r, dist, vizituar)
            for a in range(a0, a0 + N_MOTHERSHIPS):
                totali += dist[a] if dist[a] < np.inf else DENIMI
        f1 += totali / N_MOTHERSHIPS / N_ROVERS
    return f1 / (E - 1), d_min


class NumbaEvaluator:
    """Mbeshtjelles rreth udp-se se ESA-s qe zevendeson vetem pjesen e ngadalte."""

    def __init__(self, udp):
        self.udp = udp
        lam, phi = udp.lambdas, udp.phis
        # Pozicionet njesi per kufizimin e rover-ave (formula e ESA-s ne get_rover_constraint)
        self.njesi = np.stack([np.sin(lam) * np.cos(phi),
                               np.cos(lam) * np.cos(phi),
                               np.sin(phi)], axis=1)

    def kufizimi_roverave(self, idx):
        u = self.njesi[idx]
        g = np.clip(u @ u.T, -1.0, 1.0)
        d = R_P * np.arccos(g)
        np.fill_diagonal(d, np.inf)
        return self.udp._min_rover_dist - d.min()

    def pozicionet(self, x):
        """Pozicionet e te gjitha nyjeve (N x E x 3), njesoj si udp.construct_pos."""
        udp = self.udp
        w1, w2 = udp.construct_walkers(x)
        idx = np.asarray(x[-4:]).astype(int)
        roverat = udp.construct_rover_pos(udp.lambdas[idx], udp.phis[idx])
        return udp.construct_pos(w1, w2, roverat)

    def fitness(self, x):
        x = list(x)
        eta1, eta2 = float(x[4]), float(x[9])
        N1 = int(x[10]) * int(x[11])
        N2 = int(x[13]) * int(x[14])
        pos = np.ascontiguousarray(self.pozicionet(x))
        f1, d_min = _j1_dhe_dmin(pos, N1, np.log(eta1), np.log(eta2))
        f2 = eta1 * N1 + eta2 * N2
        idx = np.asarray(x[-4:]).astype(int)
        return [f1 / 34, f2 / 100000,
                self.kufizimi_roverave(idx),
                self.udp.get_sat_constraint(d_min)]
