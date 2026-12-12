"""Equivalence check: gridFit with PMOIRED_SPEEDUP off vs on.

Runs the same small ellipse grid twice in separate processes (the switch is
read from the environment), saves the best fits, and compares them.

Usage (from the repo):
    .venv/bin/python test-scripts/check_gridfit_equiv.py off
    .venv/bin/python test-scripts/check_gridfit_equiv.py on
    .venv/bin/python test-scripts/check_gridfit_equiv.py compare
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "gridfit_{}.pkl")


def run(tag):
    from common import ELLIPSE_EXPL, ELLIPSE_MODEL, load

    oi = load()
    t = time.time()
    oi.gridFit(ELLIPSE_EXPL, model=dict(ELLIPSE_MODEL), multi=False, verbose=0)
    dt = time.time() - t
    grid = oi.grid
    keep = [
        {
            "best": {k: float(v) for k, v in g["best"].items()},
            "chi2": float(g["chi2"]),
            "uncer": {k: float(v) for k, v in g["uncer"].items()},
            "index": g.get("index"),
        }
        for g in grid
    ]
    with open(OUT.format(tag), "wb") as f:
        pickle.dump({"time": dt, "grid": keep}, f)
    print("[%s] gridFit done in %.2fs, %d minima" % (tag, dt, len(keep)))


def compare():
    import numpy as np

    with open(OUT.format("off"), "rb") as f:
        a = pickle.load(f)
    with open(OUT.format("on"), "rb") as f:
        b = pickle.load(f)
    ga, gb = a["grid"], b["grid"]
    print("minima: off=%d on=%d" % (len(ga), len(gb)))
    print("time  : off=%.2fs on=%.2fs" % (a["time"], b["time"]))
    if len(ga) != len(gb):
        print("FAIL: different number of minima")
        return
    # Order of the list does not matter: match each minimum in A to the
    # minimum in B with the same fitted parameters (ignore 'index').
    keys = sorted(ga[0]["best"].keys())
    used = set()
    worst = 0.0
    unmatched = 0
    for x in ga:
        xv = np.array([x["best"][k] for k in keys])
        best_j, best_d = None, np.inf
        for j, y in enumerate(gb):
            if j in used:
                continue
            yv = np.array([y["best"][k] for k in keys])
            d = float(np.max(np.abs(xv - yv)))
            if d < best_d:
                best_j, best_d = j, d
        if best_j is None or best_d > 1e-6:
            unmatched += 1
            continue
        used.add(best_j)
        worst = max(worst, best_d, abs(x["chi2"] - gb[best_j]["chi2"]))
    print("unmatched minima: %d / %d" % (unmatched, len(ga)))
    print("max abs difference over matched best params and chi2: %.3e" % worst)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compare":
        compare()
    else:
        run(mode)
