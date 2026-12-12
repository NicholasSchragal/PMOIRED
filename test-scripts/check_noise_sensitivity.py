"""Control: do the same starts diverge if the ORIGINAL path is perturbed by ~1e-14?

If yes, the raw-fit differences are optimiser sensitivity to round-off, not a model change.
Usage (from the repo): .venv/bin/python test-scripts/check_noise_sensitivity.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from common import ELLIPSE_EXPL, ELLIPSE_MODEL, load  # noqa: E402
import pmoired.oifits as oifits  # noqa: E402
from pmoired import oimodels  # noqa: E402

os.environ.pop("PMOIRED_SPEEDUP", None)  # original path only
oi = load()
m = oifits.mergeOI(oi.data, collapse=True, verbose=False, dMJD=oi.dMJD)
base = oimodels.gridFitOI(m, dict(ELLIPSE_MODEL), ELLIPSE_EXPL, None, multi=False, verbose=False)

orig = oimodels.residualsOI
rng = np.random.default_rng(7)
def noisy(*a, **k):
    r = orig(*a, **k)
    if isinstance(r, np.ndarray):
        return r + 1e-14 * rng.standard_normal(r.shape)
    return r
oimodels.residualsOI = noisy
pert = oimodels.gridFitOI(m, dict(ELLIPSE_MODEL), ELLIPSE_EXPL, None, multi=False, verbose=False)
oimodels.residualsOI = orig

d = [abs(float(a["chi2"]) - float(b["chi2"])) for a, b in zip(base, pert)]
print("original vs original+1e-14 noise: max |dchi2| over starts = %.4g" % max(d))
print("starts with |dchi2| > 1: %d / %d" % (sum(x > 1 for x in d), len(d)))
