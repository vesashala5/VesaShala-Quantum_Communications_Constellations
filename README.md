# Quantum Communications Constellations

Projekt në lëndën **Dizajni dhe Analiza e Algoritmeve**, bazuar në sfidën
[SpOC 2: Quantum Communications Constellations](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations/About)
të Agjencisë Hapësinore Evropiane (ESA).

**Rezultati:** piket **−6470.189** (të verifikuara me kodin zyrtar të ESA-s), që do të ishte
**vendi i 1-rë** në renditjen botërore, 3.54 pikë para fcmaes
(2. fcmaes −6466.65, 3. Symbolicinfo −6451.44, 4. ML Actonauts −6444.77; renditja publike më 21.11.2026).

![Fronti Pareto](solver/results/fronti_pareto.png)

## Problemi
Projektohen dy konstelacione satelitësh (Walker) rreth planetit dhe zgjidhen 4 rover-a nga 100 pozicione.
Vendimi ka 20 variabla:

| Indekset | Kuptimi |
|---|---|
| 0–4 | Walker 1: a, e, i, w, η₁ (gjysmëboshti, ekscentriciteti, pjerrësia, argumenti i perigjeut, η₁ = cilësia e satelitëve, 1–1000) |
| 5–9 | Walker 2: a, e, i, w, η₂ |
| 10–12 | Walker 1: S (plane), P (satelitë për plan), F (faza) |
| 13–15 | Walker 2: S, P, F |
| 16–19 | indekset e 4 rover-ave (0–99) |

Dy objektiva (minimizim):
- **J1** – kostoja mesatare e rrugës më të shkurtër (Dijkstra) nga 7 anijet tek 4 rover-at, mesatarja mbi 10 epoka (rrjeta ka 11 epoka në 10 vjet; e para nuk llogaritet në J1).
- **J2** – kostoja e satelitëve: (η₁·N₁ + η₂·N₂) / 10⁵.

Dy kufizime: rover-at të paktën 3000 km larg njëri-tjetrit; satelitët të paktën 50 km larg.
Dorëzohen deri në 100 zgjidhje; piket = −hypervolume × 10000 me pikën e referimit (1.2, 1.4).

## Instalimi (Windows)
```powershell
git clone https://github.com/vesashala5/VesaShala-Quantum_Communications_Constellations.git
cd VesaShala-Quantum_Communications_Constellations
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
(Python 3.12+, testuar me 3.14; `pykep` nuk nevojitet – zëvendësohet nga `src/pykep_compat.py`.)

## Ekzekutimi
Të gjitha komandat ekzekutohen nga rrënja e projektit:

| Komanda | Çfarë bën | Koha |
|---|---|---|
| `.venv\Scripts\python main.py demo` | vlerëson 100 zgjidhjet me kodin **zyrtar** të ESA-s, tregon 3 zgjidhjet e para (`--shembuj N` për më shumë), piket, renditjen dhe ruan grafikun | ~30 s |
| `.venv\Scripts\python main.py algoritmet` | krahason algoritmet (kohë + rezultat i njëjtë): vlerësuesi, rover-at, hypervolume | ~10 s |
| `.venv\Scripts\python main.py verifiko` | verifikon të gjitha pikat e arkivit (5 prej tyre edhe me kodin zyrtar) | ~10 s |
| `.venv\Scripts\python main.py eksporto` | zgjedh 100 pikat optimale nga arkivi → `solver/results/submission.json` | ~30 s |
| `.venv\Scripts\python main.py kerko --minuta 10` | vazhdon kërkimin (MAP-Elites) dhe rieksporton zgjidhjen | sa minuta jepen |

`kerko` i ndryshon skedarët në `solver/results/` (arkivi, nishet, `submission.json`).
Nëse rezultati nuk përmirësohet, kthehen me `git restore solver/results`.

### Testet
| Komanda | Çfarë kontrollon | Koha |
|---|---|---|
| `.venv\Scripts\python tests/verify_evaluator.py` | vlerësuesi numba jep të njëjtat J1, J2 si kodi zyrtar i ESA-s (1000 zgjidhje të rastësishme; për provë të shpejtë: `tests/verify_evaluator.py 20`) | ~8 min |
| `.venv\Scripts\python tests/verify_geometry.py` | sweep-i i η-ve (gjeometria e ruajtur) jep të njëjtat vlera | ~5 s |
| `.venv\Scripts\python tests/verify_rovers.py` | branch and bound gjen 4 rover-at optimalë (asnjë 4-she e rastësishme nuk e mund) | ~5 s |
| `.venv\Scripts\python tests/verify_archive.py` | të gjitha pikat e arkivit janë të vlefshme | ~5 s |
| `.venv\Scripts\python tests/benchmark_evaluator.py` | koha: ESA kundrejt numpy kundrejt numba | ~20 s |

## Algoritmet dhe kompleksiteti

| Hapi | Algoritmi | Kompleksiteti | Matje (`main.py algoritmet`) |
|---|---|---|---|
| Vlerësimi i J1 | Dijkstra me matricë të dendur, i kompiluar me numba; gjeometria ruhet (cache) | O(E·V²) për E epoka, V nyje | ~450–800× më shpejt se kodi i ESA-s (ndryshon sipas kompjuterit dhe madhësisë), rezultat identik |
| Zgjedhja e 4 rover-ave | 7 Dijkstra nga anijet → kostoja e çdo rover-i; **branch and bound** me prerje `shuma + mbeten·S_min ≥ më_e_mira` | O(n⁴) në rastin më të keq, praktikisht shumë më pak | ~1600–2000× më shpejt se numërimi i plotë (që kapërcen çiftet e papajtueshme; C(100,4) = 3.9 milion kombinime gjithsej) |
| Zgjedhja e 100 pikave | **programim dinamik** + **convex hull trick** | O(k·n) në vend të O(k·n²) | ~30× më shpejt për n = 2000, i njëjti optimum |
| Kërkimi global | algoritëm evolucionar me arkiv Pareto + **MAP-Elites** (një “nishe” për çdo N₁+N₂) | — | shih tabelën më poshtë |

## Ecuria e rezultatit

| Faza | Metoda | Piket |
|---|---|---|
| 0 | random search (greedy: −5611) | −5652 |
| 1 | vlerësuesi i shpejtë (numpy, 127× më shpejt) – nuk ndryshon piket, por e bën kërkimin të mundshëm | — |
| 2 | sweep i η-ve | −5856 |
| 3 | rover-a optimale (branch and bound) | −6082.6 |
| 4 | kërkim evolucionar (90 min) | −6428.8 |
| 5a | rafinim lokal (1+1)-ES | −6429.3 |
| 5b | MAP-Elites në “pllajë” (2 orë) | −6454.4 |
| 6 | zgjedhja optimale e 100 pikave + verifikimi zyrtar | −6454.4 |
| 7 | MAP-Elites, 20 minuta më shumë | −6455.5 |
| 8 | MAP-Elites, 5 orë më shumë (sweep-i përfundimtar i η-ve shtoi ~1.4 pikë) | −6466.2 |
| 9 | MAP-Elites, 12 orë më shumë (sweep-i përfundimtar i η-ve shtoi 0.55 pikë) | **−6470.2** |

Grafikët e frontit për çdo hap ruhen në `solver/results/` (`fronti_pareto_6455.png`, `fronti_pareto_6466.png`, `fronti_pareto_6470.png`);
ecuria minutë pas minute e kërkimeve 5-orësh dhe 12-orësh është në `solver/results/kerko_5h_log.txt` dhe `solver/results/kerko_12h_log.txt`.

## Harta e roverave
Nga 100 pozicionet e mundshme (`rovers.txt`), çdo zgjidhje zgjedh 4, që duhet të jenë **të paktën 3000 km** larg njëri-tjetrit.
Harta tregon cilat 4-she u zgjodhën në 100 zgjidhjet finale:

![Harta e roverave](solver/results/harta_e_roverave.png)

- **Grupi A (0, 6, 37, 98)** është në **61 zgjidhje**, **grupi B (0, 13, 66, 98)** në **22**; gjithsej janë vetëm 11 grupe të ndryshme.
- Rover-at e zgjedhur janë të shpërndarë anembanë planetit, prandaj e plotësojnë kufizimin e 3000 km:
  distanca më e vogël mes tyre është 3248 km te grupi A dhe 3223 km te grupi B (me funksionin zyrtar të ESA-s).
- Të gjithë rover-at e zgjedhur janë afër ekuatorit (gjerësia gjeografike mes −17° dhe +25°).
- Grupin e secilës zgjidhje e zgjedh **branch and bound** (faza 3); grupi A doli më i miri për shumicën e konstelacioneve.

Harta krijohet me `.venv\Scripts\python solver\harta_roverave.py` (disa sekonda).

## Struktura e projektit
```
├── main.py                       # pika hyrëse (demo, algoritmet, kerko, eksporto, verifiko)
├── requirements.txt              # libraritë me versione të fiksuara
├── data/spoc2/constellations/    # rovers.txt (100 pozicione rover-ash)
├── src/
│   ├── constellations_udp.py     # kodi ZYRTAR i vlerësimit nga ESA (i pandryshuar)
│   ├── pykep_compat.py           # shtresë përputhshmërie në vend të pykep
│   ├── setup_env.py              # mjedisi (1 thread BLAS, pykep, matplotlib bosh)
│   ├── numba_evaluator.py        # vlerësuesi i shpejtë (Dijkstra i dendur)
│   ├── geometry_cache.py         # gjeometria e ruajtur për sweep të η-ve
│   ├── rover_optimal.py          # kostoja e rover-ave + branch and bound
│   ├── hv_select.py              # DP + convex hull trick për 100 pikat
│   └── fast_evaluator.py, pareto.py, rover_selection.py   # versionet e para (Kaggle)
├── solver/
│   ├── baselines/, heuristics/   # random search, greedy (faza 0)
│   ├── eta_sweep_test.py         # faza 2
│   ├── rover_rescore.py          # faza 3
│   ├── search.py                 # faza 4: kërkimi evolucionar
│   ├── refine.py                 # faza 5a: rafinimi lokal
│   ├── plateau.py                # faza 5b, 7, 8, 9: MAP-Elites
│   ├── export_submission.py      # faza 6: 100 pikat + verifikimi + JSON
│   ├── harta_roverave.py         # harta e roverave të zgjedhur
│   └── results/                  # arkivat (.npz), log-et, submission.json, grafikët
├── tests/
│   ├── verify_evaluator.py       # numba == ESA
│   ├── verify_geometry.py        # sweep i η-ve == vlerësim i plotë
│   ├── verify_rovers.py          # branch and bound == optimumi
│   ├── verify_archive.py         # vlefshmëria e arkivit
│   └── benchmark_evaluator.py    # matja e kohës
├── notebooks/                    # notebook-u i Kaggle (vetëm për lexim; ka grafikët e fazave të para)
└── docs/                         # dokumentimi i projektit (Word)
```

## Burimet
- Kodi i vlerësimit dhe të dhënat: [esa/SpOC2](https://github.com/esa/SpOC2)
- U konsultua tutoriali i [fcmaes](https://dietmarwo.github.io/fast-cma-es/tutorials/ESAChallenge.html) (lideri i renditjes publike deri më 21.11.2026); kodi i tyre nuk u kopjua.
