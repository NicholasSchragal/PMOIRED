"""Write the full best-fit results (every parameter, with uncertainty) for each
ellipse case, switch off vs on, to a text file.

Reads the best minimum per path from the suite pickles. Run equiv_suite.py
(ellipse cases, off and on) first so the pickles contain uncertainties.

Usage (from the repo root):
    .venv/bin/python test-scripts/equiv_suite.py run off ellipse_<case>
    .venv/bin/python test-scripts/equiv_suite.py run on  ellipse_<case>
    .venv/bin/python test-scripts/best_fit_report.py
Output: test-scripts/best_fit_report.txt
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from equiv_suite import CASES, _path  # noqa: E402

OUT = os.path.join(HERE, "best_fit_report.txt")
cases = [c for c in CASES if c.startswith("ellipse_")]

lines = []
lines.append("Best-fit results, ellipse gridFit, switch off vs on")
lines.append("Source: test-scripts/suite/*.pkl (written by equiv_suite.py)")
lines.append("")

for c in cases:
    lines.append("=" * 78)
    lines.append("CASE: " + c)
    for tag in ["off", "on"]:
        data = pickle.load(open(_path(tag, c), "rb"))
        best = min(data["minima"], key=lambda m: m["chi2"])
        lines.append("")
        lines.append("  switch %s   chi2 = %.6f   (time %.1f s, %d minima)"
                     % (tag, best["chi2"], data["time"], len(data["minima"])))
        lines.append("    %-14s %16s %16s" % ("parameter", "best", "uncertainty"))
        for k in sorted(best["best"]):
            u = best.get("uncer", {}).get(k, float("nan"))
            lines.append("    %-14s %16.8f %16.8f" % (k, best["best"][k], u))
    lines.append("")

with open(OUT, "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote", OUT, "(%d lines)" % len(lines))
