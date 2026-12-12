"""Check a row-batched convolution against the original per-row _convolve.

Run from the repo with: .venv/bin/python test-scripts/check_convolve_equiv.py
"""
import sys

import numpy as np
import scipy.signal

sys.path.insert(0, "/home/ntschragal/PMOIRED")
from pmoired.oimodels import _convolve  # noqa: E402


def _pad_rows(Y, k):
    """Row-wise version of the padding in _convolve (exact same index logic)."""
    a = np.concatenate([Y, Y[:, -k:][:, ::-1]], axis=1)
    b = np.concatenate([a[:, ::-1], Y[:, :k]], axis=1)
    return b[:, ::-1]


def conv_rows_batched(Y, ker):
    """Batched equivalent of _convolve applied to each row of Y."""
    k = min(len(ker), Y.shape[1])
    Yp = _pad_rows(Y, k)
    full = scipy.signal.fftconvolve(Yp, ker[None, :], mode="same", axes=1)
    return full[:, k:-k]


rng = np.random.default_rng(0)
worst = 0.0
bad_shape = 0
checked = 0
for n in [16, 31, 56, 100]:
    for wl in [1.0, 2.0, 3.5]:
        N = 2 * int(2 * wl) + 3
        x = np.arange(N)
        ker = np.exp(-((x - np.mean(x)) ** 2) / (2.0 * (wl / 2.35482) ** 2))
        ker /= np.sum(ker)
        for cplx in [False, True]:
            Y = rng.normal(size=(7, n))
            if cplx:
                Y = Y + 1j * rng.normal(size=(7, n))
            ref = np.array([_convolve(Y[i], ker) for i in range(Y.shape[0])])
            got = conv_rows_batched(Y, ker)
            checked += 1
            if ref.shape != got.shape:
                bad_shape += 1
                print("shape mismatch n=%d wl=%.1f ref=%s got=%s" % (n, wl, ref.shape, got.shape))
                continue
            worst = max(worst, float(np.max(np.abs(ref - got))))
print("cases:", checked, "shape mismatches:", bad_shape, "max abs diff: %.3e" % worst)
