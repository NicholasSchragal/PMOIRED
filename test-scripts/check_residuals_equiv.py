"""Equivalence of the model itself: residualsOI with the switch off vs on,
at fixed parameters (no optimiser involved).

Usage (from the repo):
    .venv/bin/python test-scripts/check_residuals_equiv.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from common import ELLIPSE_MODEL, load  # noqa: E402
import pmoired.oifits as oifits  # noqa: E402
from pmoired import oimodels  # noqa: E402


def set_switch(on):
    # clear per-feature switches too, so an outer environment cannot leak in
    for v in ("PMOIRED_SPEEDUP", "CONVOLUTION_SPEEDUP", "VSINGLEOI_SPEEDUP", "MINIMA_SPEEDUP"):
        os.environ.pop(v, None)
    if on:
        os.environ["PMOIRED_SPEEDUP"] = "1"


oi = load()
merged = oifits.mergeOI(oi.data, collapse=True, verbose=False, dMJD=oi.dMJD)

worst = 0.0
for incl in [0, 20, 40, 60, 80]:
    for projang in [-90, -30, 0, 45, 90]:
        p = dict(ELLIPSE_MODEL)
        p["incl"] = incl
        p["projang"] = projang
        set_switch(False)
        r_off = oimodels.residualsOI(merged, p)
        set_switch(True)
        r_on = oimodels.residualsOI(merged, p)
        d = float(np.max(np.abs(np.asarray(r_off) - np.asarray(r_on))))
        worst = max(worst, d)
        print("incl=%3d projang=%4d  max|resid off-on| = %.3e" % (incl, projang, d))
print("WORST over grid: %.3e" % worst)
