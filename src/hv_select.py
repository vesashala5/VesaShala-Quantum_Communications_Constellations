"""Zgjedhja OPTIMALE e k pikave me hypervolume maksimal ne 2D (permiresimi 2 i planit).

Pikat e frontit renditen sipas J1 rrites (x), pra J2 zbrites (y). Nese zgjedhim pikat
i_1 < i_2 < ... < i_k, hypervolume-i eshte
    HV = sum_t (R1 - x_{i_t}) * (y_{i_{t-1}} - y_{i_t}),   me y_{i_0} = R2.

Programim dinamik: DP[j][i] = HV maksimal me j pika ku e fundit eshte i.
    DP[1][i] = (R1 - x_i)(R2 - y_i)
    DP[j][i] = max_{p < i} DP[j-1][p] + (R1 - x_i)(y_p - y_i)
             = -(R1 - x_i) y_i + max_{p < i} [ DP[j-1][p] + y_p * u_i ],   u_i = R1 - x_i
Maksimumi brenda kllapave eshte maksimumi i drejtezave (pjerresia y_p, termi i lire
DP[j-1][p]) ne piken u_i -> "convex hull trick". Drejtezat shtohen me pjerresi zbritese,
pyetjet u_i jane zbritese, ndaj nje deque monoton jep O(n) per shtrese.
Gjithsej O(k n) ne vend te O(k n^2) te DP-se naive.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _e_keqe(m1, b1, m2, b2, m3, b3):
    """Drejteza 2 eshte e panevojshme nese 1 dhe 3 e mbulojne kudo (m1 > m2 > m3)."""
    # pikeprerja(1,3) <= pikeprerja(1,2)  <=>  (b3-b1)(m1-m2) >= (b2-b1)(m1-m3)
    return (b3 - b1) * (m1 - m2) >= (b2 - b1) * (m1 - m3)


@njit(cache=True)
def _dp(x, y, k, R1, R2):
    n = x.shape[0]
    NEG = -1e300
    DP = np.full((k, n), NEG)
    PREV = np.full((k, n), -1, dtype=np.int64)
    for i in range(n):
        DP[0, i] = (R1 - x[i]) * (R2 - y[i])
    qm = np.empty(n); qb = np.empty(n); qi = np.empty(n, dtype=np.int64)
    for j in range(1, k):
        h = 0; t = 0                                  # deque [h, t)
        for i in range(n):
            u = R1 - x[i]
            if t > h:
                # pyetja: u zbret -> heqim nga koka drejtezat qe nuk jane me te mirat
                while t - h >= 2 and qm[h + 1] * u + qb[h + 1] >= qm[h] * u + qb[h]:
                    h += 1
                v = qm[h] * u + qb[h]
                DP[j, i] = v - u * y[i]
                PREV[j, i] = qi[h]
            # shtojme drejtezen e pikes i (per shtresen j, nga DP[j-1])
            if DP[j - 1, i] > NEG / 2:
                m, b = y[i], DP[j - 1, i]
                while t - h >= 2 and _e_keqe(qm[t - 2], qb[t - 2], qm[t - 1], qb[t - 1], m, b):
                    t -= 1
                qm[t] = m; qb[t] = b; qi[t] = i; t += 1
    return DP, PREV


def zgjidh_k(F, k=100, ref=(1.2, 1.4)):
    """Indekset (ne F) e k pikave me HV maksimal, dhe HV-ja. F: (n x 2), minimizim."""
    F = np.asarray(F, float)
    idx = np.where((F[:, 0] < ref[0]) & (F[:, 1] < ref[1]))[0]
    G = F[idx]
    rendi = np.lexsort((G[:, 1], G[:, 0]))
    fr, y_min = [], np.inf                        # fronti jo i dominuar
    for r in rendi:
        if G[r, 1] < y_min:
            fr.append(r); y_min = G[r, 1]
    fr = np.array(fr, dtype=np.int64)
    x, y = G[fr, 0].copy(), G[fr, 1].copy()
    n = len(fr)
    if n <= k:
        hv = float(np.sum((ref[0] - x) * (np.r_[ref[1], y[:-1]] - y)))
        return idx[fr], hv
    DP, PREV = _dp(x, y, k, ref[0], ref[1])
    i = int(np.argmax(DP[k - 1])); hv = float(DP[k - 1, i])
    zgj = []
    for j in range(k - 1, -1, -1):
        zgj.append(i); i = int(PREV[j, i])
    return idx[fr[np.array(zgj[::-1])]], hv
