"""Gjetja e kombinimeve te vlefshme te 4 rover-ave (cdo dy >= 3000 km larg)."""
import itertools
import numpy as np

R_PLANETI = 6378.137     # km
DISTANCA_MIN = 3000      # km


def matrica_distancave(rovers):
    """Matrica n x n e distancave mbi siperfaqe (formula e ESA-s). O(n^2)."""
    lat, lon = rovers[:, 0], rovers[:, 1]
    pos = np.stack([np.sin(lat) * np.cos(lon),
                    np.cos(lat) * np.cos(lon),
                    np.sin(lon)], axis=1)
    return R_PLANETI * np.arccos(np.clip(pos @ pos.T, -1.0, 1.0))


def grafi_pajtueshmerise(D):
    """OK[i][j] = True kur rover-at i dhe j jane >= 3000 km larg."""
    OK = D >= DISTANCA_MIN
    np.fill_diagonal(OK, False)
    return OK.tolist()          # liste listash: leximi O(1) dhe i shpejte ne Python


def brute_force(OK, k=4):
    """Provon te gjitha C(n, k) kombinimet dhe kontrollon te gjitha ciftet."""
    n = len(OK)
    rezultatet, kontrolle = [], 0
    for komb in itertools.combinations(range(n), k):
        e_vlefshme = True
        for a, b in itertools.combinations(komb, 2):
            kontrolle += 1
            if not OK[a][b]:
                e_vlefshme = False
        if e_vlefshme:
            rezultatet.append(komb)
    return rezultatet, kontrolle


def backtracking(OK, k=4):
    """Zgjedh rover-at nje nga nje; nderpret degen sapo gjen nje konflikt."""
    n = len(OK)
    rezultatet, zgjedhur = [], []
    kontrolle = 0

    def kerko(fillimi):
        nonlocal kontrolle
        if len(zgjedhur) == k:                       # u zgjodhen k rover-a
            rezultatet.append(tuple(zgjedhur))
            return
        mbeten = k - len(zgjedhur)
        for r in range(fillimi, n - mbeten + 1):     # mjaftojne rover-at e mbetur?
            i_pajtueshem = True
            for s in zgjedhur:
                kontrolle += 1
                if not OK[s][r]:
                    i_pajtueshem = False
                    break                            # PRERJA: konflikt -> mos vazhdo
            if i_pajtueshem:
                zgjedhur.append(r)
                kerko(r + 1)
                zgjedhur.pop()                       # kthehu prapa (backtrack)

    kerko(0)
    return rezultatet, kontrolle
