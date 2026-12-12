"""Re-compare saved suite results across tolerances (read-only on pickles)."""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from equiv_suite import CASES, _path  # noqa: E402

def match_stats(A, B, keys):
    """Greedy one-to-one match by max param deviation; returns list of (dparam, dchi2rel)."""
    used, out = set(), []
    for x in A:
        xv = np.array([x["best"][k] for k in keys])
        best = None
        for j, y in enumerate(B):
            if j in used: continue
            d = np.max(np.abs(xv - np.array([y["best"][k] for k in keys])))
            dc = abs(x["chi2"] - y["chi2"]) / max(1.0, abs(x["chi2"]))
            if best is None or d < best[0]:
                best = (d, dc, j)
        if best is not None:
            used.add(best[2]); out.append((best[0], best[1], x["chi2"]))
    return out

for case in CASES:
    a = pickle.load(open(_path("off", case), "rb"))["minima"]
    b = pickle.load(open(_path("on", case), "rb"))["minima"]
    keys = sorted(a[0]["best"])
    # only minima with chi2 well below the non-converged floor
    st = match_stats(a, b, keys)
    good = [s for s in st if s[2] < 1.02 * min(x["chi2"] for x in a)]
    print("%-28s  n=%2d  median|dparam|=%.2g  max|dparam| (chi2-best family)=%.2g  max dchi2rel=%.2g" % (
        case, len(st), np.median([s[0] for s in st]),
        max([s[0] for s in good] or [np.nan]), max([s[1] for s in st] or [np.nan])))
