"""Benchmark the per-row convolution: original _convolve vs fast paths.

Run from the repo with: .venv/bin/python test-scripts/bench_convolve.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ntschragal/PMOIRED")
from pmoired.oimodels import _convolve  # noqa: E402
from pmoired import _speedup  # noqa: E402

rng = np.random.default_rng(1)
n_rows, n_wl = 40, 56  # typical MYSTIC block: rows x spectral channels
wl = 1.0
N = 2 * int(2 * wl) + 3
x = np.arange(N)
ker = np.exp(-((x - np.mean(x)) ** 2) / (2.0 * (wl / 2.35482) ** 2))
ker /= np.sum(ker)
Y = rng.normal(size=(n_rows, n_wl)) + 1j * rng.normal(size=(n_rows, n_wl))

REPS = 2000

t = time.perf_counter()
for _ in range(REPS):
    ref = np.array([_convolve(Y[i], ker) for i in range(n_rows)])
t_orig = (time.perf_counter() - t) / REPS

t = time.perf_counter()
for _ in range(REPS):
    got = _speedup.convolve_rows(Y, ker)
t_fast = (time.perf_counter() - t) / REPS

print("original per-row loop : %.1f us" % (t_orig * 1e6))
print("batched convolve_rows : %.1f us" % (t_fast * 1e6))
print("speedup               : %.1fx" % (t_orig / t_fast))
print("max abs diff          : %.3e" % np.max(np.abs(ref - got)))
