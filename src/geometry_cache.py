"""Gjeometria e ruajtur + "sweep" i eta-ve (permiresimi 1 i planit).

Ideja: eta1 dhe eta2 NUK ndikojne ne pozicionet e satelitave, as ne cilat lidhje
ekzistojne, as ne kufizimet. Ato vetem i shtojne -log(eta) peshes se cdo brinje:

    w = (-log(eta_j) + 2 log d) [+ termi i zenitit, nese brinja prek nje rover]

Prandaj per nje "gjeometri" (te gjitha variablat pervec eta1, eta2) e llogarisim
grafin NJE HERE (SGP4 + vija e shikimit + distancat), dhe pastaj per cdo cift
(eta1, eta2) ekzekutojme vetem Dijkstra. Nje vleresim i shtrenjte -> nje kurbe e tere
pikash ne frontin Pareto.

Rendi i veprimeve eshte i njejte me qkd_metric te ESA-s, ndaj vlerat dalin identike
(bit per bit) me NumbaEvaluator.
"""
import numpy as np
from numba import njit

from numba_evaluator import N_ROVERS, N_MOTHERSHIPS, LOS, EPS_Z, DENIMI

# Klasa e brinjes ne matricen K
PA_LIDHJE = 0      # nuk ka brinje
ETA1 = 1           # pesha perdor eta1 (j < N1)
ETA2 = 2           # pesha perdor eta2


@njit(cache=True)
def _gjeometria(pos, N1):
    """Per cdo epoke 1..E-1: D2 = 2 log d, Z = termi i zenitit, K = klasa e brinjes.

    Kthen (D2, Z, K, d_min). d_min nuk varet nga eta.
    """
    N, E = pos.shape[0], pos.shape[1]
    D2 = np.zeros((E - 1, N, N))
    Z = np.zeros((E - 1, N, N))
    K = np.zeros((E - 1, N, N), dtype=np.int8)
    d_min = np.inf
    for ep in range(1, E):
        e = ep - 1
        for i in range(N):
            xi, yi, zi = pos[i, ep, 0], pos[i, ep, 1], pos[i, ep, 2]
            norma_i = np.sqrt(xi * xi + yi * yi + zi * zi)
            eshte_rover = (N - i) <= N_ROVERS
            for j in range(i):
                dx, dy, dz = pos[j, ep, 0] - xi, pos[j, ep, 1] - yi, pos[j, ep, 2] - zi
                d = np.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 1e-6:
                    los = norma_i
                    cos_z = 0.0
                else:
                    h1 = (xi * dx + yi * dy + zi * dz) / d
                    arg = norma_i * norma_i - h1 * h1
                    los = np.sqrt(arg) if arg > 1e-6 else 0.0
                    cos_z = (dx * xi + dy * yi + dz * zi) / (d * norma_i)
                if los >= LOS or cos_z > 0:
                    if d < d_min:
                        d_min = d
                    if eshte_rover and cos_z < EPS_Z:
                        continue                      # pesha 0 -> pa brinje
                    k = ETA1 if j < N1 else ETA2
                    d2 = 2.0 * np.log(d)
                    z = 1.0 / np.sin(np.pi / 2 - np.arccos(cos_z)) if eshte_rover else 0.0
                    D2[e, i, j] = d2; D2[e, j, i] = d2
                    Z[e, i, j] = z;   Z[e, j, i] = z
                    K[e, i, j] = k;   K[e, j, i] = k
    return D2, Z, K, d_min


@njit(cache=True)
def _j1(D2, Z, K, log_eta1, log_eta2, W, dist, vizituar):
    """J1 (para /34) per nje cift eta-sh, duke perdorur gjeometrine e ruajtur."""
    E, N = D2.shape[0], D2.shape[1]
    a0 = N - N_ROVERS - N_MOTHERSHIPS
    f1 = 0.0
    for e in range(E):
        # Peshat per kete epoke, njesoj si qkd_metric: (-log eta + 2 log d), kufiri <0, + zeniti
        for i in range(N):
            W[i, i] = 0.0
            for j in range(i):
                k = K[e, i, j]
                if k == PA_LIDHJE:
                    w = 0.0
                else:
                    w = -(log_eta1 if k == ETA1 else log_eta2) + D2[e, i, j]
                    if w < 0:
                        w = 1e3
                    w += Z[e, i, j]
                W[i, j] = w
                W[j, i] = w
        totali = 0.0
        for r in range(N - N_ROVERS, N):
            # Dijkstra e dendur O(N^2) nga rover-i r
            for q in range(N):
                dist[q] = np.inf
                vizituar[q] = False
            dist[r] = 0.0
            mbeten = N_MOTHERSHIPS             # ndalojme kur te 7 anijet jane perfundimtare
            for _ in range(N):
                u, du = -1, np.inf
                for q in range(N):
                    if not vizituar[q] and dist[q] < du:
                        u, du = q, dist[q]
                if u < 0:
                    break
                vizituar[u] = True
                if a0 <= u < a0 + N_MOTHERSHIPS:
                    mbeten -= 1
                    if mbeten == 0:
                        break
                for v in range(N):
                    w = W[u, v]
                    if w != 0.0 and not vizituar[v]:
                        nd = du + w
                        if nd < dist[v]:
                            dist[v] = nd
            for a in range(a0, a0 + N_MOTHERSHIPS):
                totali += dist[a] if dist[a] < np.inf else DENIMI
        f1 += totali / N_MOTHERSHIPS / N_ROVERS
    return f1 / E


@njit(cache=True)
def _j1_shume(D2, Z, K, le1, le2):
    """J1 per shume cifte (le1[k], le2[k]) - nje Dijkstra-set per cdo cift."""
    N = D2.shape[1]
    W = np.empty((N, N))
    dist = np.empty(N)
    vizituar = np.empty(N, dtype=np.bool_)
    out = np.empty(le1.shape[0])
    for k in range(le1.shape[0]):
        out[k] = _j1(D2, Z, K, le1[k], le2[k], W, dist, vizituar)
    return out


class Gjeometria:
    """Gjeometria e nje zgjidhjeje x (eta-t injorohen). Ndertohet nje here, pastaj sweep."""

    def __init__(self, ev, x):
        """ev: NumbaEvaluator; x: vektori 20-dimensional (eta-t mund te jene cfaredo)."""
        self.x = list(x)
        self.N1 = int(x[10]) * int(x[11])
        self.N2 = int(x[13]) * int(x[14])
        pos = np.ascontiguousarray(ev.pozicionet(self.x))
        self.D2, self.Z, self.K, d_min = _gjeometria(pos, self.N1)
        idx = np.asarray(x[-4:]).astype(int)
        self.kufizimi_roverave = float(ev.kufizimi_roverave(idx))
        self.kufizimi_satelitave = float(ev.udp.get_sat_constraint(d_min))

    @property
    def e_vlefshme(self):
        return self.kufizimi_roverave <= 0 and self.kufizimi_satelitave <= 0

    def objektivat(self, eta1, eta2):
        """[J1, J2] per vektore eta1, eta2 (te njejtes gjatesi)."""
        eta1 = np.atleast_1d(np.asarray(eta1, dtype=float))
        eta2 = np.atleast_1d(np.asarray(eta2, dtype=float))
        j1 = _j1_shume(self.D2, self.Z, self.K, np.log(eta1), np.log(eta2)) / 34
        j2 = (eta1 * self.N1 + eta2 * self.N2) / 100000
        return np.stack([j1, j2], axis=1)

    def zgjidhja(self, eta1, eta2):
        """Vektori x i plote me keto eta."""
        z = list(self.x)
        z[4], z[9] = float(eta1), float(eta2)
        return z

    def sweep_rrjete(self, n=24, eta_min=1.0, eta_max=1000.0):
        """Rrjete log-uniforme n x n e (eta1, eta2). Kthen (eta1, eta2, F)."""
        g = np.geomspace(eta_min, eta_max, n)
        e1, e2 = np.meshgrid(g, g, indexing='ij')
        e1, e2 = e1.ravel(), e2.ravel()
        return e1, e2, self.objektivat(e1, e2)
