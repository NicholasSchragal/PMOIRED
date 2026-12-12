"""Shared helpers for PMOIRED benchmark and equivalence scripts."""
import os
import sys

REPO = "/home/ntschragal/PMOIRED"
sys.path.insert(0, REPO)

import pmoired  # noqa: E402

DATA = os.path.join(REPO, "data")
FILES = [
    os.path.join(DATA, f)
    for f in [
        "MIRCX.2024Sep26.eta_Tau.oifits",
        "MIRCX.2024Dec22.eta_Tau.oifits",
        "MYSTIC.2024Sep26.eta_Tau.oifits",
        "MYSTIC.2024Dec22.eta_Tau.oifits",
    ]
]

# Uniform ellipse search: inclination and projection angle
ELLIPSE_MODEL = {"ud": 0.83, "incl": 30, "projang": 0}
ELLIPSE_EXPL = {"grid": {"incl": (0, 80, 20), "projang": (-90, 90, 30)}}


def load():
    oi = pmoired.OI(FILES, verbose=False)
    oi.setupFit({"obs": ["V2", "|V|", "T3PHI"]})
    return oi
