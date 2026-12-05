"""Zgjedhja optimale e rover-ave per nje konstelacion (permiresimi 3 i planit).

Vrojtimi: J1 = mesatarja mbi 4 rover-at e kostos se tyre ndaj 7 anijeve. Rover-at nuk
lidhen me njeri-tjetrin (njeri eshte poshte horizontit te tjetrit), keshtu qe kostoja e
nje rover-i varet (pothuajse) vetem nga konstelacioni, jo nga 3 rover-at e tjere.
(I vetmi perjashtim: nje rruge mund te kaloje NEPER nje rover tjeter si rele. Kjo vetem
e ul koston, prandaj vlera jone eshte nje kufi i siperm qe verifikohet me vleresuesin e sakte.)

Algoritmi per nje epoke dhe nje cift (eta1, eta2):
  1) Grafi baze: satelitet + anijet (pa rover-a).
  2) 7 Dijkstra nga anijet -> dM[m, v] per cdo nyje v.
  3) Per cdo rover r nga 100: kosto(r, m) = min_v [ w(r, v) + dM[m, v] ].
     Kjo eshte O(100 * N * 7) ne vend te 100 Dijkstra-ve.
Pastaj 4 rover-at me koston me te ulet qe plotesojne kufizimin = zgjedhja optimale.
"""
import itertools
import numpy as np
from numba import njit

from numba_evaluator import N_MOTHERSHIPS, LOS, EPS_Z, DENIMI, R_P

N_ROVERS = 4


def pozicionet_e_te_gjithe_roverave(udp):
    """(100 x E x 3), e njejta formule si udp.construct_rover_pos."""
    lam, phi = udp.lambdas, udp.phis
    t = (udp.jds - udp.jds[0]) * 24 * 3600
    pos = np.zeros((len(lam), len(t), 3))
    for k, tk in enumerate(t):
        pos[:, k, 0] = udp.R_p * np.cos(lam) * np.cos(phi + udp.w_p * tk)
        pos[:, k, 1] = udp.R_p * np.cos(lam) * np.sin(phi + udp.w_p * tk)
        pos[:, k, 2] = udp.R_p * np.sin(lam)
    return pos


@njit(cache=True)
def _lidhja(Pi, Pj, eshte_rover):
    """(ka_lidhje, d, 2 log d, termi_zenitit) per brinjen i -> j (i > j), si ESA."""
    dx, dy, dz = Pj[0] - Pi[0], Pj[1] - Pi[1], Pj[2] - Pi[2]
    d = np.sqrt(dx * dx + dy * dy + dz * dz)
    norma_i = np.sqrt(Pi[0] * Pi[0] + Pi[1] * Pi[1] + Pi[2] * Pi[2])
    if d < 1e-6:
        los = norma_i
        cos_z = 0.0
    else:
        h1 = (Pi[0] * dx + Pi[1] * dy + Pi[2] * dz) / d
        arg = norma_i * norma_i - h1 * h1
        los = np.sqrt(arg) if arg > 1e-6 else 0.0
        cos_z = (dx * Pi[0] + dy * Pi[1] + dz * Pi[2]) / (d * norma_i)
    if not (los >= LOS or cos_z > 0):
        return False, d, 0.0, 0.0
    if eshte_rover:
        if cos_z < EPS_Z:
            return False, d, 0.0, 0.0
        return True, d, 2.0 * np.log(d), 1.0 / np.sin(np.pi / 2 - np.arccos(cos_z))
    return True, d, 2.0 * np.log(d), 0.0


@njit(cache=True)
def _gjeometria_baze(pos_baze, pos_rov, N1):
    """Grafi baze (satelitet + anijet) dhe brinjet rover -> nyje, per epokat 1..E-1."""
    Nb, E = pos_baze.shape[0], pos_baze.shape[1]
    R = pos_rov.shape[0]
    D2 = np.zeros((E - 1, Nb, Nb)); K = np.zeros((E - 1, Nb, Nb), dtype=np.int8)
    D2r = np.zeros((E - 1, R, Nb)); Zr = np.zeros((E - 1, R, Nb))
    Kr = np.zeros((E - 1, R, Nb), dtype=np.int8)
    d_min = np.inf
    for ep in range(1, E):
        e = ep - 1
        for i in range(Nb):
            for j in range(i):
                ok, d, d2, z = _lidhja(pos_baze[i, ep], pos_baze[j, ep], False)
                if ok:
                    if d < d_min:
                        d_min = d
                    k = 1 if j < N1 else 2
                    D2[e, i, j] = d2; D2[e, j, i] = d2
                    K[e, i, j] = k; K[e, j, i] = k
        for r in range(R):
            for j in range(Nb):
                ok, d, d2, z = _lidhja(pos_rov[r, ep], pos_baze[j, ep], True)
                if ok:
                    D2r[e, r, j] = d2; Zr[e, r, j] = z
                    Kr[e, r, j] = 1 if j < N1 else 2
    return D2, K, D2r, Zr, Kr, d_min


@njit(cache=True)
def _kostot_roverave(D2, K, D2r, Zr, Kr, log_eta1, log_eta2):
    """S[r] = shuma mbi epokat dhe 7 anijet e rruges me te shkurter rover r -> anije."""
    E, Nb, R = D2.shape[0], D2.shape[1], D2r.shape[1]
    a0 = Nb - N_MOTHERSHIPS
    W = np.empty((Nb, Nb)); dM = np.empty((N_MOTHERSHIPS, Nb))
    vizituar = np.empty(Nb, dtype=np.bool_)
    S = np.zeros(R)
    for e in range(E):
        for i in range(Nb):
            W[i, i] = 0.0
            for j in range(i):
                k = K[e, i, j]
                if k == 0:
                    w = 0.0
                else:
                    w = -(log_eta1 if k == 1 else log_eta2) + D2[e, i, j]
                    if w < 0:
                        w = 1e3
                W[i, j] = w; W[j, i] = w
        for m in range(N_MOTHERSHIPS):           # Dijkstra e plote nga cdo anije
            src = a0 + m
            for q in range(Nb):
                dM[m, q] = np.inf; vizituar[q] = False
            dM[m, src] = 0.0
            for _ in range(Nb):
                u, du = -1, np.inf
                for q in range(Nb):
                    if not vizituar[q] and dM[m, q] < du:
                        u, du = q, dM[m, q]
                if u < 0:
                    break
                vizituar[u] = True
                for v in range(Nb):
                    w = W[u, v]
                    if w != 0.0 and not vizituar[v]:
                        nd = du + w
                        if nd < dM[m, v]:
                            dM[m, v] = nd
        for r in range(R):
            for m in range(N_MOTHERSHIPS):
                best = np.inf
                for v in range(Nb):
                    k = Kr[e, r, v]
                    if k != 0 and dM[m, v] < np.inf:
                        w = -(log_eta1 if k == 1 else log_eta2) + D2r[e, r, v]
                        if w < 0:
                            w = 1e3
                        w += Zr[e, r, v]
                        c = w + dM[m, v]
                        if c < best:
                            best = c
                S[r] += best if best < np.inf else DENIMI
    return S


@njit(cache=True)
def _kater_bnb(S, OK):
    """Branch and bound: 4 rover-a te pajtueshem me shumen minimale te S. Optimale.

    Kandidatet renditen sipas S. Nje dege nderpritet kur
    shuma_e_pjesshme + (sa mbeten) * S[kandidati_tjeter] >= me_e_mira,
    sepse asnje kandidat me pas nuk ka S me te vogel.
    """
    rendi = np.argsort(S)
    n = S.shape[0]
    zgjedhur = np.empty(4, dtype=np.int64)
    best = np.empty(4, dtype=np.int64)
    best[0] = -1
    best_s = np.inf
    # DFS iterativ: poz[k] = pozicioni ne 'rendi' per nivelin k
    poz = np.zeros(4, dtype=np.int64)
    shuma = np.zeros(5)
    k = 0
    poz[0] = 0
    while k >= 0:
        p = poz[k]
        if p > n - (4 - k) or shuma[k] + (4 - k) * S[rendi[p]] >= best_s:
            k -= 1                                    # kthehu prapa
            if k >= 0:
                poz[k] += 1
            continue
        r = rendi[p]
        ok = True
        for t in range(k):
            if not OK[zgjedhur[t], r]:
                ok = False
                break
        if not ok:
            poz[k] += 1
            continue
        zgjedhur[k] = r
        shuma[k + 1] = shuma[k] + S[r]
        if k == 3:
            if shuma[4] < best_s:
                best_s = shuma[4]
                best[:] = zgjedhur
            poz[k] += 1
        else:
            k += 1
            poz[k] = p + 1
    return best, best_s


class RoverOptimal:
    """Per nje konstelacion (variablat 0..15): kostoja e cdo rover-i dhe 4-shja me e mire."""

    def __init__(self, ev, pos_roverat):
        self.ev = ev
        self.pos_rov = np.ascontiguousarray(pos_roverat[:, :, :])
        self.njesi = ev.njesi                       # per kufizimin e rover-ave
        self._ok = None

    def _pajtueshmeria(self):
        if self._ok is None:
            g = np.clip(self.njesi @ self.njesi.T, -1.0, 1.0)
            D = R_P * np.arccos(g)
            np.fill_diagonal(D, 0.0)
            self._ok = D >= self.ev.udp._min_rover_dist
        return self._ok

    def gjeometria(self, x):
        """Nderton grafin baze per konstelacionin e x (rover-at e x injorohen)."""
        udp = self.ev.udp
        N1 = int(x[10]) * int(x[11])
        w1, w2 = udp.construct_walkers(x)
        err1, p1, _ = w1.sgp4(udp.jds, udp.frs)
        err2, p2, _ = w2.sgp4(udp.jds, udp.frs)
        baze = np.ascontiguousarray(np.concatenate((p1, p2, udp.pos_m)))
        return _gjeometria_baze(baze, self.pos_rov, N1)

    def kater_me_te_mire(self, S):
        """4-shja e vlefshme me shumen me te vogel te S (branch and bound, optimale)."""
        best, best_s = _kater_bnb(S, self._pajtueshmeria())
        if best[0] < 0:
            return None, np.inf
        return tuple(sorted(int(v) for v in best)), best_s

    def vlereso(self, x, eta_ciftet, gj=None):
        """Per cdo (eta1, eta2): (rover-at me te mire, J1 i parashikuar, J2). Plus d_min."""
        if gj is None:
            gj = self.gjeometria(x)
        D2, K, D2r, Zr, Kr, d_min = gj
        E = D2.shape[0]
        N1 = int(x[10]) * int(x[11]); N2 = int(x[13]) * int(x[14])
        out = []
        for eta1, eta2 in eta_ciftet:
            S = _kostot_roverave(D2, K, D2r, Zr, Kr, np.log(eta1), np.log(eta2))
            q, s = self.kater_me_te_mire(S)
            j1 = s / (E * N_MOTHERSHIPS * N_ROVERS) / 34
            out.append((q, j1, (eta1 * N1 + eta2 * N2) / 100000))
        return out, d_min
