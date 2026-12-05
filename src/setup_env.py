"""Pergatit mjedisin para importimit te kodit te ESA-s (importo kete modul te parin).

- 1 thread per BLAS ne cdo proces (perndryshe 8 procese x 8 thread-e e mbushin RAM-in 4 GB).
- 'pykep' zevendesohet me shtresen tone te perputhshmerise.
- matplotlib/seaborn zevendesohen me module boshe: kodi i ESA-s i importon,
  por fitness() nuk i perdor, dhe kursejme ~100 MB per proces.
"""
import os
import sys
import types

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_src = os.path.dirname(os.path.abspath(__file__))
if _src not in sys.path:
    sys.path.insert(0, _src)

import pykep_compat  # noqa: E402
sys.modules["pykep"] = pykep_compat

if "matplotlib" not in sys.modules:
    _mpl = types.ModuleType("matplotlib")
    _mpl.pyplot = types.ModuleType("matplotlib.pyplot")
    sys.modules["matplotlib"] = _mpl
    sys.modules["matplotlib.pyplot"] = _mpl.pyplot
if "seaborn" not in sys.modules:
    sys.modules["seaborn"] = types.ModuleType("seaborn")
