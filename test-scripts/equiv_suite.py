"""Equivalence suite: gridFit output with PMOIRED_SPEEDUP off vs on.

Equivalence criterion (agreed with the user): the minima returned by
analyseGrid (OI.grid) must match between the two paths. Minima are matched by
their fitted parameters, ignoring list order. Two minima match when every
best-fit parameter agrees within PARAM_TOL and chi2 agrees within CHI2_RTOL.

Usage (from the repo root):
    .venv/bin/python test-scripts/equiv_suite.py run <off|on> <case>
    .venv/bin/python test-scripts/equiv_suite.py compare <case>
    .venv/bin/python test-scripts/equiv_suite.py list
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from common import FILES, load  # noqa: E402  (sets sys.path to repo)

PARAM_TOL = 1e-6
CHI2_RTOL = 1e-6

ELLIPSE_MODEL = {"ud": 0.83, "incl": 30, "projang": 0}
ELLIPSE_EXPL = {"grid": {"incl": (0, 80, 20), "projang": (-90, 90, 30)}}

# Companion search: grid only 2,x and 2,y. 2,f is fitted at each grid point,
# and 2,ud is fixed at 0 (unresolved companion), so it is excluded from the fit.
COMP_MODEL = {"1,ud": 0.83, "1,incl": 30, "1,projang": 0,
              "2,ud": 0.0, "2,f": 0.1, "2,x": 0, "2,y": 0}
COMP_EXPL = {"grid": {"2,x": (-4, 4, 2), "2,y": (-4, 4, 2)}}
COMP_DONOTFIT = ["2,ud"]

SHORT = {f: os.path.basename(f).replace(".eta_Tau.oifits", "") for f in FILES}

# case -> (files, model, expl, doNotFit)
CASES = {
    "ellipse_all": (FILES, ELLIPSE_MODEL, ELLIPSE_EXPL, None),
    "companion_all": (FILES, COMP_MODEL, COMP_EXPL, COMP_DONOTFIT),
}
for f in FILES:
    CASES["ellipse_" + SHORT[f]] = ([f], ELLIPSE_MODEL, ELLIPSE_EXPL, None)
    CASES["companion_" + SHORT[f]] = ([f], COMP_MODEL, COMP_EXPL, COMP_DONOTFIT)

OUTDIR = os.path.join(HERE, "suite")


def _path(tag, case):
    return os.path.join(OUTDIR, "%s_%s.pkl" % (case, tag))


def run(tag, case):
    import pmoired

    os.makedirs(OUTDIR, exist_ok=True)
    files, model, expl, donotfit = CASES[case]
    if tag == "on":
        os.environ["PMOIRED_SPEEDUP"] = "1"
    else:
        os.environ.pop("PMOIRED_SPEEDUP", None)
    oi = pmoired.OI(files, verbose=False)
    oi.setupFit({"obs": ["V2", "|V|", "T3PHI"]})
    t = time.time()
    oi.gridFit(expl, model=dict(model), doNotFit=donotfit, multi=False, verbose=0)
    dt = time.time() - t
    out = []
    for g in oi.grid:
        out.append({
            "best": {k: float(v) for k, v in g["best"].items()},
            "uncer": {k: float(v) for k, v in g.get("uncer", {}).items()},
            "chi2": float(g["chi2"]),
            "mesg": str(g.get("mesg", ""))[:60],
        })
    with open(_path(tag, case), "wb") as f:
        pickle.dump({"time": dt, "minima": out}, f)
    print("[%s %s] %.1fs, %d minima" % (tag, case, dt, len(out)))


def _wrap180(v):
    """Wrap an angle into [-90, 90): period 180 deg."""
    return ((v + 90.0) % 180.0) - 90.0


def _param_distance(key, a, b):
    """Distance between two values of parameter `key`, respecting symmetries.

    Geometric degeneracies of the uniform ellipse:
      - incl -> -incl and incl -> incl+180 give the same model, so incl is
        compared after folding to |wrap180(incl)|.
      - projang -> projang+180 gives the same model, so projang is compared
        as a circular quantity with period 180 deg.
    Everything else is compared directly.
    """
    base = key.split(",")[-1].strip()
    if base == "incl":
        return abs(abs(_wrap180(a)) - abs(_wrap180(b)))
    if base == "projang":
        return abs(_wrap180(a - b))
    return abs(a - b)


def _matches(x, y, keys):
    d = max(_param_distance(k, x["best"][k], y["best"][k]) for k in keys)
    if d > PARAM_TOL:
        return False
    return abs(x["chi2"] - y["chi2"]) <= CHI2_RTOL * max(1.0, abs(x["chi2"]))


def compare(case, tag_a="off", tag_b="on"):
    with open(_path(tag_a, case), "rb") as f:
        a = pickle.load(f)
    with open(_path(tag_b, case), "rb") as f:
        b = pickle.load(f)
    A, B = a["minima"], b["minima"]
    keys = sorted(A[0]["best"]) if A else []
    used = set()
    unmatched_a = []
    for x in A:
        hit = None
        for j, y in enumerate(B):
            if j not in used and _matches(x, y, keys):
                hit = j
                break
        if hit is None:
            unmatched_a.append(x)
        else:
            used.add(hit)
    unmatched_b = [y for j, y in enumerate(B) if j not in used]
    status = "PASS" if not unmatched_a and not unmatched_b else "DIFF"
    print("== %s: %s" % (case, status))
    print("   time off=%.1fs on=%.1fs (x%.2f)" % (
        a["time"], b["time"], a["time"] / max(b["time"], 1e-9)))
    print("   minima off=%d on=%d matched=%d" % (len(A), len(B), len(used)))
    for lbl, lst in [("off-only", unmatched_a), ("on-only", unmatched_b)]:
        for m in lst:
            print("   %-8s chi2=%.4f  %s" % (
                lbl, m["chi2"], {k: round(m["best"][k], 3) for k in keys}))
    return status


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], sys.argv[3])
    elif cmd == "compare":
        compare(sys.argv[2])
    elif cmd == "list":
        print("\n".join(CASES))
