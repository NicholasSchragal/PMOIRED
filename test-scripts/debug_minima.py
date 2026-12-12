"""Debug: does the switch change the raw grid fits, or only the minima grouping?

Usage (from the repo):
    .venv/bin/python test-scripts/debug_minima.py
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402,F401
from common import ELLIPSE_EXPL, ELLIPSE_MODEL, load  # noqa: E402  (sets sys.path)
import pmoired.oifits as oifits  # noqa: E402
from pmoired import oimodels  # noqa: E402


def set_switch(on):
    if on:
        os.environ["PMOIRED_SPEEDUP"] = "1"
    else:
        os.environ.pop("PMOIRED_SPEEDUP", None)


def raw_fits(on):
    set_switch(on)
    oi = load()
    merged = oifits.mergeOI(oi.data, collapse=True, verbose=False, dMJD=oi.dMJD)
    return oimodels.gridFitOI(
        merged, dict(ELLIPSE_MODEL), ELLIPSE_EXPL, None, multi=False, verbose=False
    )


raw_off = raw_fits(False)
raw_on = raw_fits(True)

print("raw fits off/on:", len(raw_off), len(raw_on))
worst_chi2 = 0.0
worst_best = 0.0
for a, b in zip(raw_off, raw_on):
    worst_chi2 = max(worst_chi2, abs(float(a["chi2"]) - float(b["chi2"])))
    for k in a["best"]:
        worst_best = max(worst_best, abs(float(a["best"][k]) - float(b["best"][k])))
print("raw fits, same order: max |chi2 diff| = %.3e, max |best diff| = %.3e"
      % (worst_chi2, worst_best))

# analyseGrid on the same raw input, switch off vs on
set_switch(False)
out_off = oimodels.analyseGrid(copy.deepcopy(raw_off), ELLIPSE_EXPL, verbose=0)
set_switch(True)
out_on = oimodels.analyseGrid(copy.deepcopy(raw_off), ELLIPSE_EXPL, verbose=0)
print("analyseGrid same input, off vs on: %d vs %d minima"
      % (len(out_off), len(out_on)))
print("  off:", [(g.get("index"), round(float(g["chi2"]), 4)) for g in out_off])
print("  on :", [(g.get("index"), round(float(g["chi2"]), 4)) for g in out_on])
