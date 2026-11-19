"""Fronti Pareto dhe hypervolume ne 2 dimensione (te dy objektivat minimizohen)."""
import numpy as np

REFERENCA = (1.2, 1.4)   # pika e referimit e ESA-s


def jo_e_dominuar(pikat):
    """Indekset e pikave jo te dominuara. O(n log n).

    Renditim sipas J1 (rritese). Duke ecur nga e majta ne te djathte, nje pike
    eshte jo e dominuar vetem nese ka J2 me te vogel se te gjitha pikat para saj.
    """
    pikat = np.asarray(pikat, dtype=float)
    rendi = np.lexsort((pikat[:, 1], pikat[:, 0]))   # sipas J1, pastaj J2
    fronti, j2_min = [], np.inf
    for k in rendi:
        if pikat[k, 1] < j2_min:
            fronti.append(k)
            j2_min = pikat[k, 1]
    return np.array(fronti, dtype=int)


def hypervolume_2d(pikat, ref=REFERENCA):
    """Siperfaqja e dominuar nga pikat dhe e kufizuar nga pika e referimit. O(n log n)."""
    pikat = np.asarray(pikat, dtype=float).reshape(-1, 2)
    pikat = pikat[(pikat[:, 0] < ref[0]) & (pikat[:, 1] < ref[1])]
    if len(pikat) == 0:
        return 0.0
    fronti = pikat[jo_e_dominuar(pikat)]           # J1 rritet, J2 zvogelohet
    hv, j2_lart = 0.0, ref[1]
    for j1, j2 in fronti:
        hv += (ref[0] - j1) * (j2_lart - j2)       # shiriti horizontal i kesaj pike
        j2_lart = j2
    return hv
