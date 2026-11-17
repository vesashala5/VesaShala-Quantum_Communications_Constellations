# Zevendeson 4 elementet e pykep 2 qe perdor kodi i ESA-s
# (ne Python 3.13 instalohet vetem pykep 3, qe e ka ndryshuar API-ne)
from datetime import datetime

EARTH_RADIUS = 6378137.0          # rrezja e planetit (m), si ne pykep 2
MU_EARTH = 398600441800000.0      # parametri gravitacional (m^3/s^2), si ne pykep 2

_J2000 = datetime(2000, 1, 1)     # data e references MJD2000
_JD_J2000 = 2451544.5             # 1 janar 2000 ne Julian Date

class epoch:
    """Date e thjeshte: ruan ditet qe nga 1 janari 2000 (MJD2000)."""
    def __init__(self, t, julian_type='mjd2000'):
        self.mjd2000 = float(t)
        self.jd = self.mjd2000 + _JD_J2000

def epoch_from_iso_string(s):
    """P.sh. '19491231T000000' -> epoch"""
    d = datetime.strptime(s, "%Y%m%dT%H%M%S")
    return epoch((d - _J2000).total_seconds() / 86400.0)
