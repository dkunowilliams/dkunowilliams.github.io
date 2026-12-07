"""Automatic starting values for N quadrupole doublets.

1. Smooth the absorption (1 - T) and locate absorption dips.
2. Take up to the 2N deepest dips.
3. Try every way of building N doublets that uses every dip - two dips form a
   resolved doublet, one dip alone gives a doublet with a small splitting
   (an unresolved pair or a singlet) - solving areas and baseline linearly for
   each candidate, and keep the one with the lowest chi-square.  If there are
   too many combinations, dips are paired nested (outermost with outermost).
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

from .data import Spectrum
from .fitter import Problem
from .lineshapes import gauss_for_voigt_fwhm, WMOSS_GAUSS_FACTOR
from .model import DoubletModel


def find_dips(spec: Spectrum, max_dips: int = 16):
    """Return list of (velocity, depth, fwhm) of absorption dips, deepest first."""
    v, y = spec.velocity, spec.y
    step = float(np.median(np.abs(np.diff(v)))) or 1.0
    a = 1.0 - y
    sm = gaussian_filter1d(a, 1.2)
    noise = float(np.median(spec.sigma)) / np.sqrt(2.5)
    peaks, props = find_peaks(sm, prominence=max(4 * noise, 1e-6))
    if peaks.size == 0:
        i = int(np.argmax(sm))
        return [(float(v[i]), float(sm[i]), 0.3)]
    widths = peak_widths(sm, peaks, rel_height=0.5)[0] * step
    order = np.argsort(props["prominences"])[::-1][:max_dips]
    return [(float(v[peaks[i]]), float(props["prominences"][i]), float(np.clip(widths[i], 0.12, 1.5)))
            for i in order]


def _pairings(idx):
    if not idx:
        yield []
        return
    a = idx[0]
    for j in range(1, len(idx)):
        rest = idx[1:j] + idx[j + 1:]
        for p in _pairings(rest):
            yield [(a, idx[j])] + p


def _candidate_sets(m: int, n: int, limit: int = 6000):
    """Ways of building n doublets from m dips so every dip is used.  A pair
    (i, i) is a doublet sitting on one dip (unresolved or singlet-like)."""
    pairs = [(i, j) for i in range(m) for j in range(i, m)]
    from math import comb
    if comb(len(pairs) + n - 1, n) > limit:
        return None
    out = []
    for combo in itertools.combinations_with_replacement(pairs, n):
        used = {i for p in combo for i in p}
        if len(used) == m:
            out.append(list(combo))
    return out


def auto_guess(spec: Spectrum, model: DoubletModel, refine: int = 8) -> DoubletModel:
    """Set delta, dEQ, widths and areas of ``model`` (in place) and return it.

    ``refine`` = number of best candidates polished by a short TRF fit
    (0 = use the raw dip positions only)."""
    n = model.n
    if n == 0:
        return model
    dips = find_dips(spec)
    lines = sorted([list(d) for d in dips[:2 * n]], key=lambda d: d[0])
    m = len(lines)
    candidates = _candidate_sets(m, n)
    if candidates is None:          # too many dips/doublets: nested pairing
        while len(lines) < 2 * n:
            lines.sort(key=lambda d: d[1] * d[2], reverse=True)
            pos, dep, wid = lines[0]
            off = max(0.25 * wid, 0.08)
            lines[0] = [pos - off, dep, max(wid * 0.7, 0.15)]
            lines.append([pos + off, dep, max(wid * 0.7, 0.15)])
        lines.sort(key=lambda d: d[0])
        candidates = [[(i, len(lines) - 1 - i) for i in range(n)]]

    gl = model.params["gammaL"].value
    scored = []
    for pairing in candidates:
        trial = model.copy()
        order = sorted(pairing, key=lambda p: -(lines[p[0]][1] + lines[p[1]][1]))
        for k, (i, j) in enumerate(order, start=1):
            vi, vj = lines[i][0], lines[j][0]
            if i == j:      # doublet on a single dip: small splitting, narrower lines
                w = max(0.6 * lines[i][2], 0.15)
                dq = max(0.25 * lines[i][2], 0.05)
            else:
                w = 0.5 * (lines[i][2] + lines[j][2])
                dq = abs(vj - vi)
            _set_doublet(trial, k, 0.5 * (vi + vj), dq, w, gl)
        prob = Problem(spec, trial, varpro=True)
        vals = prob.full_vals(prob.x0)
        chi2 = float(np.sum(prob.residuals_vals(vals) ** 2))
        scored.append((chi2, trial, vals))
    scored.sort(key=lambda t: t[0])
    best = scored[0]
    if refine:
        # Short local fits from the most promising candidates (a mini
        # multi-start) - picks the right pairing far more reliably.
        from .fitter import Fitter
        for chi2, trial, vals in scored[:refine]:
            r = Fitter(spec, trial, "trf", max_evals=60 * (trial.n + 1)).run()
            if r.chi2 < best[0]:
                best = (r.chi2, trial, r.values)
    _, trial, vals = best
    for name, p in trial.params.items():
        model.params[name].value = vals[name] if name in vals else p.value
    return model


def _set_doublet(model: DoubletModel, k: int, delta: float, deq: float, width: float, gl: float):
    p = model.params
    for name, val in ((f"D{k}.delta", delta), (f"D{k}.deq", deq)):
        if p[name].free and model.tie_root(name) == name:
            p[name].value = float(np.clip(val, p[name].lo, p[name].hi))
    if model.shape == "voigt":
        g = gauss_for_voigt_fwhm(width, gl)
        if model.voigt_convention == "wmoss":
            g /= WMOSS_GAUSS_FACTOR
        width = max(g, 0.05)
    for side in ("wL", "wR"):
        name = f"D{k}.{side}"
        if p[name].free and model.tie_root(name) == name:
            p[name].value = float(np.clip(width, max(p[name].lo, 0.05), p[name].hi))
