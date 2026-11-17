# Quantum Communications Constellations

Projekt në lëndën **Dizajni dhe Analiza e Algoritmeve**, bazuar në sfidën
[SpOC 2: Quantum Communications Constellations](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations/About)
të Agjencisë Hapësinore Evropiane (ESA).

## Përshkrimi i problemit
Projektohen dy konstelacione satelitësh (Walker) dhe zgjidhen 4 pozicione rover-ash,
me dy objektiva në konflikt:
- **J1**: kostoja mesatare e rrugës më të shkurtër (Dijkstra) mes 7 anijeve dhe 4 rover-ave
- **J2**: kostoja e satelitëve

Rezultati vlerësohet me **hypervolume** (pika e referimit [1.2, 1.4]).

## Struktura e projektit
```
├── data/spoc2/constellations/   # rovers.txt (100 pozicione rover-ash)
├── src/
│   ├── constellations_udp.py    # kodi zyrtar i vlerësimit nga ESA
│   └── pykep_compat.py          # shtresë përputhshmërie për pykep 3
├── notebooks/                   # notebook-u i Kaggle
├── requirements.txt
└── README.md
```

## Rezultatet e para
- Kodi origjinal: ~0.55 s për vlerësim (N = 51), ~10.4 s (N = 211)
- Koha rritet afërsisht me **O(N² log N)**, e konfirmuar eksperimentalisht

## Burimet
- Kodi i vlerësimit dhe të dhënat: [esa/SpOC2](https://github.com/esa/SpOC2)
