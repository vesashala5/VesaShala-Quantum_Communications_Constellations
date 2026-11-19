"""Vleresuesi i shpejte per problemin SpOC 2 - Quantum Communications Constellations.

Jep TE NJEJTAT rezultate si udp.fitness i ESA-s, por shume me shpejt:
  1) Grafi ndertohet me numpy (te gjitha ciftet njeheresh), jo me dy cikle Python.
  2) Grafi eshte i padrejtuar, prandaj mjafton 1 Dijkstra nga secili rover
     (4 thirrje) ne vend te 1 Dijkstra per cdo cift anije-rover (28 thirrje).
"""
import numpy as np
import networkx as nx
from scipy.sparse.csgraph import dijkstra

N_ROVERS = 4
N_MOTHERSHIPS = 7
LOS = 1.05 * 6378137.0 / 1000.0    # vija e shikimit duhet te kaloje mbi 1.05 R (km)
EPS_Z = np.cos(np.pi / 3)          # kendi maksimal i zenitit per lidhjen me rover-in
DENIMI = 1e4                       # kostoja kur nje anije nuk arrin dot nje rover


def ndertimi_grafit_shpejte(P, N1, eta1, eta2):
    """Matrica e fqinjesise per nje epoke, e vektorizuar.

    P: pozicionet (N x 3) ne rendin [satelitet W1, satelitet W2, anijet, rover-at].
    Kthen: matricen A (N x N) dhe distancen minimale mes nyjeve te lidhura.
    """
    N = P.shape[0]
    i_idx, j_idx = np.tril_indices(N, k=-1)            # te gjitha ciftet j < i (si ESA)
    Pi = P[i_idx]
    diff = P[j_idx] - Pi                               # P_j - P_i
    d = np.linalg.norm(diff, axis=1)                   # gjatesia e lidhjes
    norma_i = np.linalg.norm(Pi, axis=1)

    afer = d < 1e-6
    d_siguri = np.where(afer, 1.0, d)
    shume = np.einsum('kd,kd->k', Pi, diff)            # P_i · (P_j - P_i)

    # Distanca e vijes se shikimit nga qendra e planetit (line_of_sight i ESA-s)
    h1 = shume / d_siguri
    arg = norma_i ** 2 - h1 ** 2
    los = np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0)
    los = np.where(afer, norma_i, los)

    # Kosinusi i kendit te zenitit (zenith_angle i ESA-s)
    cos_z = np.where(afer, 0.0, shume / (d_siguri * norma_i))

    lidhje = (los >= LOS) | (cos_z > 0)

    # Pesha e brinjes (qkd_metric i ESA-s)
    eta_j = np.where(j_idx < N1, eta1, eta2)
    with np.errstate(divide='ignore'):
        w = -np.log(eta_j) + 2 * np.log(d)
    w = np.where(w < 0, 1e3, w)
    eshte_rover = (N - i_idx) <= N_ROVERS
    with np.errstate(divide='ignore', invalid='ignore'):
        shtesa = 1.0 / np.sin(np.pi / 2 - np.arccos(np.clip(cos_z, -1.0, 1.0)))
    w = np.where(eshte_rover, np.where(cos_z >= EPS_Z, w + shtesa, 0.0), w)
    w = np.where(lidhje, w, 0.0)

    A = np.zeros((N, N))
    A[i_idx, j_idx] = w
    A[j_idx, i_idx] = w                                 # grafi eshte simetrik
    d_min = d[lidhje].min() if lidhje.any() else np.inf
    return A, d_min


def rruga_mesatare(A, metoda='scipy4'):
    """Kostoja mesatare e rruges me te shkurter mes 7 anijeve dhe 4 rover-ave.

    metoda = 'nx28'   -> 28 Dijkstra me networkx (si ESA)
             'nx4'    -> 4 Dijkstra me networkx (1 nga secili rover)
             'scipy4' -> 4 Dijkstra me scipy (implementim ne C)
    """
    N = A.shape[0]
    anijet = np.arange(N - N_ROVERS - N_MOTHERSHIPS, N - N_ROVERS)
    roverat = np.arange(N - N_ROVERS, N)

    if metoda == 'scipy4':
        D = dijkstra(A, directed=False, indices=roverat)[:, anijet]
        D = np.where(np.isinf(D), DENIMI, D)
        return D.sum() / N_MOTHERSHIPS / N_ROVERS

    G = nx.from_numpy_array(A)
    totali = 0.0
    if metoda == 'nx28':
        for r in roverat:
            for a in anijet:
                try:
                    totali += nx.shortest_path_length(G, a, r, weight='weight', method='dijkstra')
                except nx.NetworkXNoPath:
                    totali += DENIMI
    elif metoda == 'nx4':
        for r in roverat:
            dist = nx.single_source_dijkstra_path_length(G, r, weight='weight')
            for a in anijet:
                totali += dist.get(a, DENIMI)
    else:
        raise ValueError("metoda duhet te jete 'nx28', 'nx4' ose 'scipy4'")
    return totali / N_MOTHERSHIPS / N_ROVERS


def fitness_e_shpejte(udp, x, metoda='scipy4'):
    """E njejta gje si udp.fitness(x): [J1, J2, kufizimi_roverave, kufizimi_satelitave]."""
    walker1, walker2 = udp.construct_walkers(x)
    eta1, eta2 = x[4], x[9]
    N1 = x[10] * x[11]
    N2 = x[13] * x[14]

    idx = np.array(x[-4:]).astype(int)
    lambda0, phi0 = udp.lambdas[idx], udp.phis[idx]
    rovers = udp.construct_rover_pos(lambda0, phi0)
    pos = udp.construct_pos(walker1, walker2, rovers)

    f1, d_min = 0.0, np.inf
    for ep in range(1, udp.n_epochs):
        A, d = ndertimi_grafit_shpejte(pos[:, ep, :], int(N1), eta1, eta2)
        d_min = min(d_min, d)
        f1 += rruga_mesatare(A, metoda)
    f1 /= (udp.n_epochs - 1)

    f2 = eta1 * N1 + eta2 * N2
    kufizimi_roverave, _ = udp.get_rover_constraint(lambda0, phi0)
    kufizimi_satelitave = udp.get_sat_constraint(d_min)
    return [f1 / 34, f2 / 100000, kufizimi_roverave, kufizimi_satelitave]
