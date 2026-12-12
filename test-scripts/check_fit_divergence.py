"""Are the raw grid-fit differences confined to poorly converged starts?

Usage (from the repo): .venv/bin/python test-scripts/check_fit_divergence.py
"""
import copy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from common import ELLIPSE_EXPL, ELLIPSE_MODEL, load  # noqa: E402
import pmoired.oifits as oifits  # noqa: E402
from pmoired import oimodels  # noqa: E402

def fits(on):
    if on: os.environ["PMOIRED_SPEEDUP"] = "1"
    else: os.environ.pop("PMOIRED_SPEEDUP", None)
    oi = load()
    m = oifits.mergeOI(oi.data, collapse=True, verbose=False, dMJD=oi.dMJD)
    return oimodels.gridFitOI(m, dict(ELLIPSE_MODEL), ELLIPSE_EXPL, None,
                              multi=False, verbose=False)

off, on = fits(False), fits(True)
rows = []
for i, (a, b) in enumerate(zip(off, on)):
    c = abs(float(a["chi2"]) - float(b["chi2"]))
    rows.append((c, i, float(a["chi2"]), float(b["chi2"]), a.get("mesg", "")[:40], b.get("mesg", "")[:40]))
rows.sort(reverse=True)
for r in rows[:10]:
    print("start %2d |dchi2|=%10.4g off=%12.4f on=%12.4f | mesg off=%r on=%r" % (r[1], r[0], r[2], r[3], r[4], r[5]))
small = [r[0] for r in rows if r[2] < 2000 and r[3] < 2000]
print("starts with chi2<2000 on both: %d, max |dchi2| among them: %.3e" % (len(small), max(small) if small else float('nan')))
