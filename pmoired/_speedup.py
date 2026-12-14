"""
Fast-path implementations for PMOIRED, enabled with the environment variable
PMOIRED_SPEEDUP=1. With PMOIRED_SPEEDUP unset or 0, the original code runs.

Existing modules only call into this file through thin `if` switches.
"""

import math
import multiprocessing
import os

import numpy as np


def _speedup_enabled():
    """True if PMOIRED_SPEEDUP is set to '1'. Read on each call (cheap)."""
    return os.environ.get("PMOIRED_SPEEDUP", "0") == "1"


# Per-feature switches. Each is read here and only here.
#   PMOIRED_SPEEDUP=1       turns on every feature that is not set explicitly
#   <FEATURE>=1             turns that feature on, even if PMOIRED_SPEEDUP is unset
#   <FEATURE>=0             turns that feature off, even if PMOIRED_SPEEDUP=1
_FEATURE_VARS = {
    "convolution": "CONVOLUTION_SPEEDUP",
    "vsingleoi": "VSINGLEOI_SPEEDUP",
    "minima": "MINIMA_SPEEDUP",
    "gridfit_batch": "GRIDFIT_BATCH_SPEEDUP",
}


# Features that stay off under PMOIRED_SPEEDUP=1 and need their own switch set to 1.
_OPT_IN = {"gridfit_batch"}


def _feature_enabled(feature):
    """True if the named speedup feature should run. See _FEATURE_VARS."""
    own = os.environ.get(_FEATURE_VARS[feature])
    if own is not None:
        return own == "1"
    if feature in _OPT_IN:
        return False
    return _speedup_enabled()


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
    if n == 0:
        # no fits: nothing to group (fitOnly[0] below would raise IndexError)
        return [], {}, ignore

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


# ---------------------------------------------------------------------------
# Per-component VsingleOI cache (used by VmodelOI for multi-component models)
# ---------------------------------------------------------------------------

import copy as _copy
from collections import OrderedDict as _OrderedDict

_VSINGLE_CACHE_SIZE = 32
_vsingle_cache = _OrderedDict()  # key -> (oi_ref, result)


def _freeze(v):
    """Hashable, exact representation of a parameter value. Raises TypeError if not possible."""
    if isinstance(v, np.ndarray):
        return ("ndarray", v.dtype.str, v.shape, v.tobytes())
    if isinstance(v, dict):
        return ("dict", tuple(sorted((k, _freeze(x)) for k, x in v.items())))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_freeze(x) for x in v))
    if isinstance(v, (str, bytes, bool, int, float, complex, type(None))):
        return (type(v).__name__, v)
    if isinstance(v, np.generic):
        return ("npgeneric", v.dtype.str, v.tobytes())
    raise TypeError("unhashable parameter type: %s" % type(v))


def _cache_bypass(param, kwargs):
    """True if the call depends on state that the key cannot capture."""
    if kwargs.get("debug") or kwargs.get("timeit"):
        return True
    if kwargs.get("allParams") is not None:
        # spectra may reference other components through allParams
        if any("SPECTRUM" in str(v) for v in param.values() if isinstance(v, str)):
            return True
    # sparse images use module-level state (_sparse_image) that the key cannot see
    for k, v in param.items():
        if "sparse" in k or (isinstance(v, str) and "sparse" in v.lower()):
            return True
    return False


def _cache_key(param, kwargs):
    keys = (
        "noT3", "_dwl", "_ffrac", "imFov", "imPix", "imX", "imY",
        "imMJD", "fullOutput",
    )
    return (
        _freeze(param),
        tuple((k, _freeze(kwargs.get(k))) for k in keys),
    )


def cached_VsingleOI(fn, oi, param, **kwargs):
    """
    Return fn(oi, param, **kwargs) from a 32-entry cache.

    Hits and misses both return a deep copy, because callers modify the
    returned dict in place. Entries are keyed on the parameter values and the
    call options, and on identity of `oi`. A hit moves the entry to the most
    recent position, so frequently reused components stay in the cache.

    Calls that depend on hidden state are not cached: debug and timeit output,
    sparse images, and spectra that reference other components.
    """
    if _cache_bypass(param, kwargs):
        return fn(oi, param, **kwargs)
    try:
        key = _cache_key(param, kwargs)
        hash(key)
    except TypeError:
        return fn(oi, param, **kwargs)

    full_key = (id(oi), key)
    hit = _vsingle_cache.get(full_key)
    if hit is not None and hit[0] is oi:
        _vsingle_cache.move_to_end(full_key)
        return _copy.deepcopy(hit[1])

    result = fn(oi, param, **kwargs)
    _vsingle_cache[full_key] = (oi, _copy.deepcopy(result))
    _vsingle_cache.move_to_end(full_key)
    while len(_vsingle_cache) > _VSINGLE_CACHE_SIZE:
        _vsingle_cache.popitem(last=False)
    return _copy.deepcopy(result)


def clear_vsingle_cache():
    _vsingle_cache.clear()


# ---------------------------------------------------------------------------
# Batched gridFit dispatch (GRIDFIT_BATCH_SPEEDUP)
# ---------------------------------------------------------------------------

# Batch size is floor(N**BATCH_POWER), but never below BATCH_MIN_SIZE.
# BATCH_POWER = 1/2 is the current setting. 1/3 and 2/3 are not tested yet.
BATCH_POWER = 0.5
BATCH_MIN_SIZE = 10


def batch_pool_size(multi, N, max_threads):
    """Pool size gridFitOI uses: min(multi, N) if multi is an int, else min(max_threads, N)."""
    if type(multi) != int:
        return min(max_threads, N)
    return min(multi, N)


def batch_plan(N, n_cores, min_batch=BATCH_MIN_SIZE, power=BATCH_POWER):
    """
    Return (size, n_batches, last_size) for N fits on n_cores workers, or None
    if N < n_cores * min_batch (then the fits are dispatched one by one).
    size = max(min_batch, floor(N**power)); the last batch holds the remainder.
    """
    if N <= 0 or n_cores <= 0 or N < n_cores * min_batch:
        return None
    r = float(N) ** power
    r_round = round(r)
    if abs(r - r_round) < 1e-9:  # guard e.g. 1e6 ** (1/3) = 99.999...
        r = r_round
    size = max(min_batch, int(math.floor(r)))
    n_batches = -(-N // size)  # ceil
    last = N - (n_batches - 1) * size
    return size, n_batches, last


def _run_batch(func, oi, chunk):
    """Worker side: run every fit of one batch on a single unpickled copy of oi."""
    return [func(oi, *args, **kwargs) for args, kwargs in chunk]


def _batch_callback(n, on_done):
    def cb(_result):
        for _ in range(n):
            on_done()
    return cb


def run_batched(func, oi, tasks, n_cores, on_done=None):
    """
    Run tasks, a list of (args, kwargs), as batches on one Pool of n_cores.
    Each task calls func(oi, *args, **kwargs). Results are returned in task
    order. on_done() is called once per finished fit (for progress display).
    Caller must check batch_plan(...) is not None first.
    """
    size, n_batches, _last = batch_plan(len(tasks), n_cores)
    pool = multiprocessing.Pool(n_cores)
    handles = []
    for b in range(n_batches):
        chunk = tasks[b * size : (b + 1) * size]
        cb = None if on_done is None else _batch_callback(len(chunk), on_done)
        handles.append(pool.apply_async(_run_batch, (func, oi, chunk), callback=cb))
    pool.close()
    pool.join()
    out = []
    for h in handles:
        out.extend(h.get(timeout=1))
    return out
