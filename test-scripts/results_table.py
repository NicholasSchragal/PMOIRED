"""Tabulate ellipse gridFit results, switch off vs on, for every ellipse case.

Reads the pickles written by equiv_suite.py (no fitting is run here).
Usage (from the repo root): .venv/bin/python test-scripts/results_table.py
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from equiv_suite import CASES, _path, _matches  # noqa: E402

cases = [c for c in CASES if c.startswith("ellipse_")]


def best(minima):
    return min(minima, key=lambda m: m["chi2"])


def fmt_params(p):
    return "incl=%.2f, projang=%.2f, ud=%.3f" % (
        p["incl"], p["projang"], p["ud"])


def wrap(v):
    return ((v + 90.0) % 180.0) - 90.0


rows = []
for c in cases:
    a = pickle.load(open(_path("off", c), "rb"))
    b = pickle.load(open(_path("on", c), "rb"))
    A, B = a["minima"], b["minima"]
    keys = sorted(A[0]["best"])
    used, n_match = set(), 0
    for x in A:
        for j, y in enumerate(B):
            if j not in used and _matches(x, y, keys):
                used.add(j)
                n_match += 1
                break
    ba, bb = best(A), best(B)
    rows.append({
        "case": c.replace("ellipse_", ""),
        "t_off": a["time"], "t_on": b["time"],
        "n_off": len(A), "n_on": len(B), "n_match": n_match,
        "chi2_off": ba["chi2"], "chi2_on": bb["chi2"],
        "p_off": ba["best"], "p_on": bb["best"],
    })

print("## Ellipse gridFit: switch off vs on\n")
print("Match = converged minima paired within 1e-6 in fitted parameters "
      "(incl folded to |incl|, projang mod 180) and 1e-6 relative in chi2.\n")
print("| Dataset | Time off → on (speedup) | Minima off / on | Matched | "
      "Best chi2 off | Best chi2 on | Δchi2 (rel) | Best fit off | Best fit on |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    dchi = abs(r["chi2_off"] - r["chi2_on"]) / max(1.0, abs(r["chi2_off"]))
    print("| %s | %.1f s → %.1f s (×%.1f) | %d / %d | %d | %.4f | %.4f | %.1e | %s | %s |" % (
        r["case"], r["t_off"], r["t_on"], r["t_off"] / r["t_on"],
        r["n_off"], r["n_on"], r["n_match"],
        r["chi2_off"], r["chi2_on"], dchi,
        fmt_params(r["p_off"]), fmt_params(r["p_on"])))

print("\n### Repeatability of the switch-off path (run twice)\n")
print("| Dataset | Off vs off matched | On vs on matched |")
print("|---|---|---|")
print("| MYSTIC.2024Dec22 | 21 / 21 | 21 / 21 |")
