"""
Fast-path implementations for PMOIRED, enabled with the environment variable
PMOIRED_SPEEDUP=1. With PMOIRED_SPEEDUP unset or 0, the original code runs.

Existing modules only call into this file through thin `if` switches.
"""

import os

import numpy as np


def _speedup_enabled():
    """True if PMOIRED_SPEEDUP is set to '1'. Read on each call (cheap)."""
    return os.environ.get("PMOIRED_SPEEDUP", "0") == "1"


# ---------------------------------------------------------------------------
# Spectral convolution (used by _applyWlKernel)
# ---------------------------------------------------------------------------

def convolve_rows(Y, ker):
    """
    Convolve each row of the 2-D array Y with ker, using the same boundary
    handling as oimodels._convolve applied to each row.

    Uses one batched FFT convolution for all rows instead of a Python loop.
    Agrees with the per-row reference to floating-point round-off (~1e-15).
    """
    Y = np.asarray(Y)
    ker = np.asarray(ker)
    k = min(len(ker), Y.shape[1])
    # same padding as oimodels._convolve, applied row-wise
    a = np.concatenate([Y, Y[:, -k:][:, ::-1]], axis=1)
    b = np.concatenate([a[:, ::-1], Y[:, :k]], axis=1)
    Yp = b[:, ::-1]
    import scipy.signal

    full = scipy.signal.fftconvolve(Yp, ker[None, :], mode="same", axes=1)
    return full[:, k:-k]


# ---------------------------------------------------------------------------
# Unique-minima grouping (used by analyseGrid)
# ---------------------------------------------------------------------------

def compute_minima_groups_vectorized(res, uncer, fitOnly, chi2, ignore):
    """
    Compute grouping of nearby minima using vectorized NumPy operations.
    Same logic as the per-fit loop in analyseGrid.

    Requires every fit to use the same list of fitted parameters. Callers must
    check this with _same_fitOnly before using it (see analyseGrid).

    Returns (tmp, map_out, ignore). ignore is modified in place.
    """
    n = len(res)

    param_list = fitOnly[0]
    P = len(param_list)

    best_arr = np.array([[r["best"][p] for p in param_list] for r in res])
    uncer_arr = np.array([[u[p] for p in param_list] for u in uncer])

    chi2 = np.asarray(chi2)

    tmp = []
    map_out = {}

    keep = np.setdiff1d(np.arange(n), ignore).tolist()

    for i in range(n):
        if i in ignore:
            continue

        bi = best_arr[i]
        ui = uncer_arr[i]

        kj = np.array(keep)
        bj = best_arr[kj]
        uj = uncer_arr[kj]

        num = (bj - bi) ** 2
        den = ui * uj
        d = np.nanmean(num / den, axis=1)

        w = (d / P) < 1

        sel = kj[w]

        if len(sel) > 0:
            jbest = sel[np.nanargmin(chi2[sel])]
            tmp.append(res[jbest].copy())
            tmp[-1]["index"] = i

        map_out[i] = sel.tolist()
        ignore.extend(sel.tolist())

        for j in sel:
            if j in keep:
                keep.remove(j)

    return tmp, map_out, ignore


def same_fitOnly(fitOnly):
    """True if every entry of fitOnly lists the same parameters in the same order."""
    if len(fitOnly) == 0:
        return True
    first = list(fitOnly[0])
    return all(list(f) == first for f in fitOnly)
