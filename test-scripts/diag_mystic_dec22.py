"""Locate where the switch-on model first diverges from the switch-off model,
for the ellipse fit on MYSTIC 2024Dec22, at the best off-path solution.

Usage (from the repo root): .venv/bin/python test-scripts/diag_mystic_dec22.py
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from equiv_suite import CASES, _path  # noqa: E402
import pmoired.oifits as oifits  # noqa: E402
from pmoired import oimodels  # noqa: E402

CASE = "ellipse_MYSTIC.2024Dec22"
files, model, expl, donotfit = CASES[CASE]

best = min(pickle.load(open(_path("off", CASE), "rb"))["minima"],
           key=lambda m: m["chi2"])
p = dict(model)
p.update(best["best"])
print("best off-path solution:", {k: round(v, 4) for k, v in best["best"].items()})


def set_switch(on):
    if on:
        os.environ["PMOIRED_SPEEDUP"] = "1"
    else:
        os.environ.pop("PMOIRED_SPEEDUP", None)


from common import load  # noqa: E402  (sets sys.path)
import pmoired  # noqa: E402

oi = pmoired.OI(files, verbose=False)
oi.setupFit({"obs": ["V2", "|V|", "T3PHI"]})
merged = oifits.mergeOI(oi.data, collapse=True, verbose=False, dMJD=oi.dMJD)

set_switch(False)
m_off = oimodels.VmodelOI(merged, p)
set_switch(True)
m_on = oimodels.VmodelOI(merged, p)


def walk(a, b, path=""):
    """Yield (path, max abs diff, count of diffs > 1e-9) for each array leaf."""
    if isinstance(a, dict):
        for k in a:
            if k in b:
                yield from walk(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, path + "[%d]" % i)
    elif isinstance(a, np.ndarray) and a.dtype.kind in "fc":
        d = np.abs(a - b)
        d = d[np.isfinite(d)] if d.size else d
        if d.size:
            yield path, float(d.max()), int((d > 1e-9).sum())


rows = list(walk(m_off, m_on))
rows.sort(key=lambda r: -r[1])
print("leaves compared:", len(rows))
for path, mx, n in rows[:15]:
    print("%-50s max|diff|=%.3e  n(>1e-9)=%d" % (path, mx, n))
