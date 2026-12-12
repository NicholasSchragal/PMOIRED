"""Profile a small ellipse gridFit in a single process (no multiprocessing).

Run from the repo with: .venv/bin/python test-scripts/profile_grid.py
"""
import cProfile
import io
import pstats
import time

from common import ELLIPSE_EXPL, ELLIPSE_MODEL, load

oi = load()

t = time.time()
oi.gridFit(ELLIPSE_EXPL, model=dict(ELLIPSE_MODEL), multi=False, verbose=0)
print("wall gridFit (single process, verbose=0): %.2fs" % (time.time() - t))
print("grid fits returned:", len(oi.grid))

pr = cProfile.Profile()
pr.enable()
oi.gridFit(ELLIPSE_EXPL, model=dict(ELLIPSE_MODEL), multi=False, verbose=0)
pr.disable()

s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
print(s.getvalue()[:6000])
