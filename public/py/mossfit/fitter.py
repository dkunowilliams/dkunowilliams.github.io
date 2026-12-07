"""Least-squares fitting engine with interchangeable optimisers.

Every optimiser minimises the *same* objective, the WMOSS chi-square

    chi2 = sum_i ((D_i - T_i) / sigma_i)^2 ,   chi2_red = chi2 / (N - N_free)

over the same free parameters, in the same scaled coordinates, starting from
the same initial guess.  Differences between methods are therefore only
differences in how they search, and their results are directly comparable
(see ``compare_methods``).

Linear parameters (baseline, slope, doublet areas) can be solved exactly at
every step by a bounded linear least-squares sub-problem ("variable
projection").  This is what WMOSS does (LINFIT.FOR: "the initial values of the
floating relative areas have no effect since the final values of linear
parameters are determined by a non-iterative procedure"), it makes all
optimisers far more robust, and it is on by default.

Every improvement of the best chi-square is stored as a :class:`Frame`, which
drives the live animation and the GIF/MP4 export.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import optimize

from .data import Spectrum
from .model import LABELS, DoubletModel

METHODS: dict[str, str] = {
    "lm": "Levenberg-Marquardt (unbounded; WMOSS method -2 / MINPACK LMDIF)",
    "trf": "Trust Region Reflective least squares (bounded; WMOSS method 2)",
    "dogbox": "Dogbox least squares (bounded)",
    "nelder-mead": "Nelder-Mead simplex (bounded; WMOSS method 1 / AMOEBA)",
    "powell": "Powell conjugate directions (bounded, derivative free)",
    "l-bfgs-b": "L-BFGS-B quasi-Newton on chi2 (bounded; cf. WMOSS method 3)",
    "differential-evolution": "Differential evolution global search + TRF polish",
    "dual-annealing": "Dual annealing global search + TRF polish",
}
LSQ_METHODS = ("lm", "trf", "dogbox")
SCALAR_METHODS = ("nelder-mead", "powell", "l-bfgs-b")
GLOBAL_METHODS = ("differential-evolution", "dual-annealing")

# Typical step size of each kind of parameter (mm/s or dimensionless); the
# optimisers work in units of these so that all methods see a well-scaled
# problem.
_SCALE = {"delta": 0.1, "deq": 0.1, "width": 0.05, "ratio": 0.2, "gammaL": 0.05,
          "base": 0.01, "slope": 1e-3, "area": None}


class FitStopped(Exception):
    """Raised inside the objective when the user presses Stop."""


@dataclass
class Frame:
    nfev: int
    chi2: float
    chi2_red: float
    values: dict
    stage: str = ""


@dataclass
class FitResult:
    method: str
    success: bool
    message: str
    chi2: float
    chi2_red: float
    dof: int
    nfev: int
    n_free: int
    values: dict
    errors: dict
    fractions: list                      # [(fraction, error)] per doublet
    frames: list
    elapsed: float
    model: DoubletModel
    spectrum: Spectrum
    stopped: bool = False
    corr: np.ndarray | None = None
    corr_names: list = field(default_factory=list)
    initial_values: dict = field(default_factory=dict)

    def at_bound(self, name: str, tol: float = 1e-4) -> bool:
        """True if a free parameter ended on (or within tol of) a bound."""
        m = self.model
        root = m.tie_root(name)
        p = m.params[root]
        if not p.free:
            return False
        v = self.values[root]
        lo = 0.0 if p.kind in ("width", "deq") and p.lo <= 0 else p.lo
        return (np.isfinite(lo) and abs(v - lo) < tol) or (np.isfinite(p.hi) and abs(v - p.hi) < tol)

    # -------------------------------------------------------------- report
    def table(self) -> list[dict]:
        rows = []
        m = self.model
        for name, p in m.params.items():
            if name == "gammaL" and m.shape != "voigt":
                continue
            root = m.tie_root(name)
            status = ("free" if m.params[root].free else "fixed") if root == name else f"= {root}"
            rows.append({"name": name, "value": self.values[name],
                         "error": self.errors.get(name), "status": status})
        return rows

    def report(self) -> str:
        m = self.model
        s = self.spectrum
        lines = []
        lines.append("mossfit - quadrupole doublet fit")
        lines.append("=" * 64)
        lines.append(f"Spectrum      : {s.name}  ({s.n} points, "
                     f"{s.velocity.min():.3f} .. {s.velocity.max():.3f} mm/s)")
        lines.append(f"Line shape    : {m.shape}"
                     + (f" (Lorentz FWHM {self.values['gammaL']:.3f} mm/s, width = "
                        f"{'Gaussian FWHM' if m.voigt_convention == 'fwhm' else 'WMOSS Gaussian parameter'})"
                        if m.shape == "voigt" else " (widths are Lorentzian FWHM)"))
        lines.append(f"Area norm.    : {m.area_norm}")
        lines.append(f"Optimizer     : {self.method} - {METHODS.get(self.method, '')}")
        lines.append(f"Status        : {'stopped by user' if self.stopped else self.message}")
        lines.append(f"chi2          : {self.chi2:.4f}   reduced chi2 = {self.chi2_red:.4f}"
                     f"   (dof = {self.dof}, free = {self.n_free})")
        lines.append(f"Evaluations   : {self.nfev}   time {self.elapsed:.2f} s")
        lines.append("")
        if any(self.at_bound(n) for n in m.params):
            lines.append("Note: '(bound)' = parameter finished on a limit; its error is not meaningful.")
        hdr = f"{'#':>3} {'delta':>16} {'dEQ':>16} {'width L':>16} {'width R':>16} {'A_R/A_L':>8} {'area %':>13}"
        lines.append("Doublets (mm/s; errors are 1 sigma, scaled by sqrt(max(1, chi2_red)))")
        lines.append(hdr)
        v, e = self.values, self.errors

        def fmt(name, w=16):
            err = e.get(name)
            root = m.tie_root(name)
            if root != name:
                txt = f"{v[name]:.4f} (={root.split('.')[-1]})"
            elif not m.params[name].free:
                txt = f"{v[name]:.4f} (fixed)"
            elif self.at_bound(name):
                txt = f"{v[name]:.4f} (bound)"
            elif err is None or not np.isfinite(err):
                txt = f"{v[name]:.4f}"
            else:
                txt = f"{v[name]:.4f}±{err:.4f}"
            return txt.rjust(w)

        for k in range(1, m.n + 1):
            f, fe = self.fractions[k - 1]
            lines.append(f"{k:>3} {fmt(f'D{k}.delta')} {fmt(f'D{k}.deq')} "
                         f"{fmt(f'D{k}.wL')} {fmt(f'D{k}.wR')} {abs(v[f'D{k}.ratio']):>8.3f} "
                         f"{100 * f:>6.2f} ± {100 * (fe or 0):<4.2f}"
                         + ("   <- area went to 0: this doublet is not needed" if f < 1e-4 else ""))
        lines.append("")
        lines.append("All parameters")
        for row in self.table():
            err = row["error"]
            es = f"{err:.5g}" if err is not None and np.isfinite(err) and err > 0 else "-"
            if self.at_bound(row["name"]):
                es = "at bound"
            lines.append(f"  {row['name']:<10} {LABELS.get(row['name'].split('.')[-1], ''):<18}"
                         f" {row['value']:>12.6g}  ± {es:<10} [{row['status']}]")
        if s.meta:
            lines.append("")
            lines.append("Data: " + ", ".join(f"{k}={v}" for k, v in s.meta.items()))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "method": self.method, "success": self.success, "message": self.message,
            "chi2": self.chi2, "chi2_red": self.chi2_red, "dof": self.dof,
            "nfev": self.nfev, "n_free": self.n_free, "elapsed_s": self.elapsed,
            "stopped": self.stopped,
            "values": self.values,
            "errors": {k: (None if v is None or not np.isfinite(v) else v) for k, v in self.errors.items()},
            "area_fractions": [{"doublet": k + 1, "fraction": f, "error": fe}
                               for k, (f, fe) in enumerate(self.fractions)],
            "model": self.model.to_dict(),
            "spectrum": {"name": self.spectrum.name, "meta": self.spectrum.meta},
        }


def absorption_window(spec: Spectrum, margin: float = 1.0) -> tuple[float, float]:
    """Velocity range that contains the absorption (plus ``margin`` mm/s).

    Used to bound line centres for every optimiser alike, so that global
    searches do not waste effort on empty parts of a wide velocity scan.
    """
    from scipy.ndimage import gaussian_filter1d
    v = spec.velocity
    a = gaussian_filter1d(1.0 - spec.y, 1.5)
    noise = float(np.median(spec.sigma))
    thr = max(0.08 * float(a.max()), 3.0 * noise / np.sqrt(3.0))
    idx = np.nonzero(a > thr)[0]
    if idx.size == 0:
        return float(v.min()), float(v.max())
    return (max(float(v.min()), float(v[idx[0]]) - margin),
            min(float(v.max()), float(v[idx[-1]]) + margin))


# ==========================================================================
class Problem:
    """Maps between model parameters and the optimiser's free vector."""

    def __init__(self, spectrum: Spectrum, model: DoubletModel, varpro: bool = True,
                 mask: np.ndarray | None = None):
        self.spec = spectrum
        self.model = model
        self.varpro = varpro
        m = np.ones(spectrum.n, bool) if mask is None else np.asarray(mask, bool)
        self.mask = m
        self.v = spectrum.velocity
        self.y = spectrum.y
        self.w = 1.0 / spectrum.sigma
        self.npts = int(m.sum())

        names = model.names
        used = [n for n in names if not (n == "gammaL" and model.shape != "voigt")]
        roots = {n: model.tie_root(n) for n in names}
        free_roots = []
        for n in used:
            r = roots[n]
            if model.params[r].free and r not in free_roots:
                free_roots.append(r)
        self.lin_slots = [r for r in free_roots if model.params[r].linear] if varpro else []
        self.nl_slots = [r for r in free_roots if r not in self.lin_slots]
        self.all_slots = [r for r in free_roots]            # for errors
        self.roots = roots
        self.fixed = {n: model.params[n].value for n in names}

        vmin, vmax = absorption_window(spectrum)
        span = vmax - vmin
        self.x0 = np.array([model.params[r].value for r in self.nl_slots], float)
        lo, hi, sc = [], [], []
        for r in self.nl_slots:
            p = model.params[r]
            plo, phi = p.lo, p.hi
            if p.kind == "delta":
                plo, phi = max(plo, vmin), min(phi, vmax)
            elif p.kind == "deq":
                phi = min(phi, span)
            if p.value < plo or p.value > phi:      # never exclude the start value
                plo, phi = min(plo, p.value), max(phi, p.value)
            lo.append(plo)
            hi.append(phi)
            s = _SCALE.get(p.kind)
            if s is None:
                s = max(abs(p.value) * 0.2, 1e-3)
            sc.append(s)
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        self.scale = np.array(sc, float)
        # Keep the start inside the bounds (strictly for TRF).
        eps = 1e-9 * np.maximum(1.0, np.abs(self.x0))
        self.x0 = np.clip(self.x0, np.where(np.isfinite(self.lo), self.lo + eps, -np.inf),
                          np.where(np.isfinite(self.hi), self.hi - eps, np.inf))
        self.lin_lo = np.array([model.params[r].lo for r in self.lin_slots], float)
        self.lin_hi = np.array([model.params[r].hi for r in self.lin_slots], float)

    # ------------------------------------------------------------- mapping
    @property
    def n_free_total(self) -> int:
        return len(self.nl_slots) + len(self.lin_slots)

    @property
    def dof(self) -> int:
        return max(self.npts - self.n_free_total, 1)

    def u_to_x(self, u):
        return self.x0 + np.asarray(u, float) * self.scale

    def x_to_u(self, x):
        return (np.asarray(x, float) - self.x0) / self.scale

    def u_bounds(self, finite: bool = False):
        lo = (self.lo - self.x0) / self.scale
        hi = (self.hi - self.x0) / self.scale
        if finite:
            lo, hi = self._finite(lo, hi)
        return lo, hi

    def _finite(self, lo, hi):
        lo, hi = lo.copy(), hi.copy()
        for i, r in enumerate(self.nl_slots):
            p = self.model.params[r]
            width = {"area": 4.0 * max(abs(p.value), 0.01) / self.scale[i],
                     "base": 0.3 / self.scale[i], "slope": 0.05 / self.scale[i]}.get(p.kind, 10.0)
            if not np.isfinite(lo[i]):
                lo[i] = -width
            if not np.isfinite(hi[i]):
                hi[i] = width
        return lo, hi

    def values_from_x(self, x, lin=None) -> dict:
        vals = dict(self.fixed)
        for r, xv in zip(self.nl_slots, x):
            vals[r] = float(xv)
        if lin is not None:
            for r, a in zip(self.lin_slots, lin):
                vals[r] = float(a)
        for n, r in self.roots.items():
            if r != n:
                vals[n] = vals[r]
        return vals

    def x_from_values(self, vals: dict) -> np.ndarray:
        return np.array([vals[r] for r in self.nl_slots], float)

    # ------------------------------------------------------------- physics
    def solve_linear(self, vals: dict) -> dict:
        """Fill in the optimal linear parameters for the given non-linear ones."""
        if not self.lin_slots:
            return vals
        cols = self.model.linear_columns(self.v, vals)
        offset = np.zeros_like(self.v)
        M = np.zeros((self.v.size, len(self.lin_slots)))
        idx = {r: j for j, r in enumerate(self.lin_slots)}
        for name, col in cols.items():
            r = self.roots[name]
            if r in idx:
                M[:, idx[r]] += col
            else:
                offset += vals[name] * col
        mk = self.mask
        A = M[mk] * self.w[mk, None]
        b = (self.y[mk] - offset[mk]) * self.w[mk]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.any(coef < self.lin_lo - 1e-12) or np.any(coef > self.lin_hi + 1e-12):
            res = optimize.lsq_linear(A, b, bounds=(self.lin_lo, self.lin_hi), method="bvls")
            coef = res.x
        vals = dict(vals)
        for r, a in zip(self.lin_slots, coef):
            vals[r] = float(a)
        for n, r in self.roots.items():
            if r != n:
                vals[n] = vals[r]
        return vals

    def residuals_vals(self, vals: dict) -> np.ndarray:
        total, _, _ = self.model.evaluate(self.v, vals)
        r = (self.y - total) * self.w
        return r[self.mask]

    def full_vals(self, x) -> dict:
        vals = self.values_from_x(x)
        return self.solve_linear(vals) if self.varpro else vals


# ==========================================================================
class Fitter:
    """Run one fit.  Thread-safe to drive from a GUI (use ``stop()``)."""

    def __init__(self, spectrum: Spectrum, model: DoubletModel, method: str = "trf",
                 varpro: bool = True, max_evals: int | None = None, restarts: int = 0,
                 seed: int | None = 0, mask=None, error_scaling: str = "chi2",
                 on_frame: Callable[[Frame], None] | None = None,
                 frame_min_rel_improvement: float = 1e-7, reseed: bool = True):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}; choose from {list(METHODS)}")
        self.spec = spectrum
        self.model = model.copy()
        self.method = method
        self.varpro = varpro
        self.restarts = int(restarts)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.mask = mask
        self.error_scaling = error_scaling
        self.on_frame = on_frame
        self.min_rel = frame_min_rel_improvement
        self.reseed = reseed
        self.reseed_log: list[str] = []
        self._stop = threading.Event()
        self.frames: list[Frame] = []
        self.nfev = 0
        self.best_chi2 = math.inf
        self.best_vals: dict | None = None
        self.stage = ""
        self.prob = Problem(spectrum, self.model, varpro, mask)
        n = len(self.prob.nl_slots) + (0 if varpro else 0)
        default = 40000 if method in GLOBAL_METHODS else 400 * (n + 2) + 2000
        self.max_evals = int(max_evals) if max_evals else default

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------ objective
    def _evaluate(self, u) -> np.ndarray:
        if self._stop.is_set():
            raise FitStopped()
        x = self.prob.u_to_x(u)
        vals = self.prob.full_vals(x)
        r = self.prob.residuals_vals(vals)
        if not np.all(np.isfinite(r)):
            r = np.full(self.prob.npts, 1e6)
        chi2 = float(r @ r)
        self.nfev += 1
        if chi2 < self.best_chi2 * (1 - self.min_rel) or self.best_vals is None:
            self.best_chi2 = chi2
            self.best_vals = vals
            fr = Frame(self.nfev, chi2, chi2 / self.prob.dof, dict(vals), self.stage)
            self.frames.append(fr)
            if self.on_frame is not None:
                self.on_frame(fr)
        if self.nfev >= 5 * self.max_evals * (1 + self.restarts) + 10000:
            raise _Budget()   # safety net only; optimisers honour max_evals
        return r

    def _chi2(self, u) -> float:
        r = self._evaluate(u)
        return float(r @ r)

    # ------------------------------------------------------------ local runs
    def _local(self, method: str, u0: np.ndarray, budget: int):
        p = self.prob
        lo, hi = p.u_bounds()
        n = u0.size
        if n == 0:
            self._evaluate(u0)
            return u0, "no free non-linear parameters"
        if method in LSQ_METHODS:
            if method == "lm":
                if p.npts < n:
                    method = "trf"
                else:
                    r = optimize.least_squares(self._evaluate, u0, method="lm",
                                               max_nfev=budget, xtol=1e-10, ftol=1e-12,
                                               gtol=1e-10)
                    return r.x, r.message
            u0c = np.clip(u0, lo + 1e-10, hi - 1e-10)
            r = optimize.least_squares(self._evaluate, u0c, method=method, bounds=(lo, hi),
                                       max_nfev=budget, xtol=1e-10, ftol=1e-12, gtol=1e-10,
                                       x_scale=1.0)
            return r.x, r.message
        bounds = list(zip(np.where(np.isfinite(lo), lo, None), np.where(np.isfinite(hi), hi, None)))
        u0c = np.clip(u0, lo, hi)
        if method == "nelder-mead":
            simplex = np.vstack([u0c] + [u0c + np.eye(n)[i] for i in range(n)])
            simplex = np.clip(simplex, lo, hi)
            r = optimize.minimize(self._chi2, u0c, method="Nelder-Mead", bounds=bounds,
                                  options={"maxfev": budget, "initial_simplex": simplex,
                                           "xatol": 1e-6, "fatol": 1e-9,
                                           "adaptive": n > 4})
            return r.x, r.message
        if method == "powell":
            r = optimize.minimize(self._chi2, u0c, method="Powell", bounds=bounds,
                                  options={"maxfev": budget, "xtol": 1e-6, "ftol": 1e-11})
            return r.x, r.message
        if method == "l-bfgs-b":
            r = optimize.minimize(self._chi2, u0c, method="L-BFGS-B", bounds=bounds,
                                  options={"maxfun": budget, "ftol": 1e-13, "gtol": 1e-9,
                                           "eps": 1e-7, "maxls": 40})
            return r.x, r.message
        raise ValueError(method)

    # ------------------------------------------------------------ main entry
    def run(self) -> FitResult:
        t0 = time.perf_counter()
        p = self.prob
        u0 = np.zeros(len(p.nl_slots))
        message, stopped, success = "", False, True
        initial = p.full_vals(p.u_to_x(u0))
        try:
            self.stage = "initial guess"
            self._evaluate(u0)
            if self.method in GLOBAL_METHODS:
                self._run_global(u0)
                self.stage = "polish (TRF)"
                ub = p.x_to_u(p.x_from_values(self.best_vals))
                _, message = self._local("trf", ub, max(2000, 200 * (u0.size + 1)))
                message = f"global search + TRF polish: {message}"
            else:
                self.stage = self.method
                _, message = self._local(self.method, u0, self.max_evals)
                for i in range(self.restarts):
                    # WMOSS "N Anneal": restart from a random point inside the bounds.
                    self.stage = f"restart {i + 1}/{self.restarts}"
                    ur = self._random_start() if u0.size else u0
                    self._local(self.method, ur, self.max_evals)
                if self.restarts:
                    message += f" (+{self.restarts} random restarts)"
            if self.reseed:
                self._reseed_collapsed(self.method if self.method not in GLOBAL_METHODS else "trf")
                if self.reseed_log:
                    message += "; " + "; ".join(self.reseed_log)
        except FitStopped:
            stopped, success, message = True, False, "stopped by user"
        except _Budget:
            message = f"maximum number of evaluations ({self.max_evals}) reached"
        except Exception as exc:          # keep best-so-far on numerical failure
            success, message = False, f"optimizer error: {exc!r}"
        elapsed = time.perf_counter() - t0
        return self._finish(success, message, stopped, elapsed, initial)

    def _reseed_collapsed(self, method: str, max_rounds: int = 3) -> None:
        """Re-seed doublets whose area collapsed to zero.

        With non-negative areas, a doublet that loses all its area has zero
        gradient and can never move again, so a local optimiser stalls.  The
        collapsed doublet is moved to the largest absorption the current fit
        misses (from the smoothed residuals) and the local fit is resumed; the
        result is kept only if chi-square improves.  Applied identically for
        every optimiser.
        """
        from scipy.ndimage import gaussian_filter1d
        from scipy.signal import find_peaks
        p, m = self.prob, self.model
        for _ in range(max_rounds):
            vals = self.best_vals
            areas = {k: abs(vals[f"D{k}.area"]) for k in range(1, m.n + 1)}
            tot = sum(areas.values()) or 1.0
            dead = [k for k, a in areas.items() if a / tot < 1e-3
                    and p.roots[f"D{k}.delta"] in p.nl_slots]
            if not dead or self.best_chi2 / p.dof < 1.05:
                return
            k = dead[0]
            total, _, _ = m.evaluate(p.v, vals)
            miss = gaussian_filter1d(total - p.y, 1.5)       # >0 where absorption is missing
            pk, pr = find_peaks(miss, prominence=0)
            if pk.size == 0:
                return
            order = np.argsort(pr["prominences"])[::-1]
            v1 = p.v[pk[order[0]]]
            noise = 3.0 * float(np.median(p.spec.sigma)) / np.sqrt(3.0)
            second = pr["prominences"][order[1]] if pk.size > 1 else 0.0
            if second > max(0.2 * pr["prominences"][order[0]], noise):
                v2 = p.v[pk[order[1]]]
                delta, deq = 0.5 * (v1 + v2), abs(v2 - v1)
            else:
                delta, deq = v1, 0.2
            new = dict(vals)
            for key, val in ((f"D{k}.delta", delta), (f"D{k}.deq", deq), (f"D{k}.wL", 0.3)):
                r = p.roots[key]
                if r in p.nl_slots:
                    i = p.nl_slots.index(r)
                    new[r] = float(np.clip(val, p.lo[i], p.hi[i]))
            before = self.best_chi2
            self.stage = f"re-seed doublet {k}"
            u = p.x_to_u(p.x_from_values(new))
            self._local(method, u, self.max_evals)
            if self.best_chi2 < before * (1 - 1e-6):
                self.reseed_log.append(f"re-seeded collapsed doublet {k} at {delta:.2f} mm/s")
            else:
                return

    def _random_start(self) -> np.ndarray:
        """Uniform random point inside the (finite) bounds; line widths are
        drawn from a physically sensible range (<= 1 mm/s)."""
        p = self.prob
        lo, hi = p.u_bounds(finite=True)
        hi = hi.copy()
        for i, r in enumerate(p.nl_slots):
            if p.model.params[r].kind == "width":
                hi[i] = min(hi[i], (1.0 - p.x0[i]) / p.scale[i])
        hi = np.maximum(hi, lo)
        return self.rng.uniform(lo, hi)

    def _run_global(self, u0):
        p = self.prob
        lo, hi = p.u_bounds(finite=True)
        bounds = list(zip(lo, hi))
        if u0.size == 0:
            return
        x0 = np.clip(u0, lo, hi)
        if self.method == "differential-evolution":
            self.stage = "differential evolution"
            popsize = 15
            maxiter = max(10, self.max_evals // (popsize * u0.size) - 1)
            # 'rand1bin' explores more than the default 'best1bin' and in our
            # tests escapes the deceptive pairings of overlapping doublets.
            optimize.differential_evolution(self._chi2, bounds, x0=x0, popsize=popsize,
                                            maxiter=maxiter, tol=1e-8, atol=0, polish=False,
                                            seed=self.seed, init="latinhypercube",
                                            strategy="rand1bin", updating="immediate",
                                            mutation=(0.5, 1.0), recombination=0.7)
        else:
            self.stage = "dual annealing"
            optimize.dual_annealing(self._chi2, bounds, x0=x0, maxfun=self.max_evals,
                                    seed=self.seed)

    # ------------------------------------------------------------ results
    def _finish(self, success, message, stopped, elapsed, initial) -> FitResult:
        p = self.prob
        vals = dict(self.best_vals if self.best_vals is not None else initial)
        for k, prm in self.model.params.items():      # sign-free parameters
            if prm.kind in ("deq", "width", "ratio", "gammaL"):
                vals[k] = abs(vals[k])
        chi2 = self.best_chi2 if np.isfinite(self.best_chi2) else float(np.sum(p.residuals_vals(vals) ** 2))
        dof = p.dof
        chi2_red = chi2 / dof
        errors, fractions, corr = self._uncertainties(vals, chi2_red)
        model = self.model.copy()
        model.set_values(vals)
        return FitResult(self.method, success, message, chi2, chi2_red, dof, self.nfev,
                         p.n_free_total, dict(vals), errors, fractions, list(self.frames),
                         elapsed, model, self.spec, stopped, corr, list(p.all_slots),
                         initial_values=dict(initial))

    def _uncertainties(self, vals: dict, chi2_red: float):
        """Covariance from the full Jacobian over *all* free parameters (linear
        ones included), computed identically for every optimiser."""
        m = self.model
        slots = list(self.prob.all_slots)
        prob = self.prob
        names = m.names
        roots = prob.roots
        n = len(slots)
        errors = {k: 0.0 for k in names}
        if n == 0:
            return errors, self._fractions(vals, None, slots), None
        x = np.array([vals[s] for s in slots], float)
        steps = []
        for s in slots:
            p = m.params[s]
            base = _SCALE.get(p.kind) or max(abs(p.value), 1e-3) * 0.2
            steps.append(1e-4 * base)

        def resid(xv):
            vv = dict(vals)
            for s, xi in zip(slots, xv):
                vv[s] = float(xi)
            for nm, r in roots.items():
                if r != nm:
                    vv[nm] = vv[r]
            return prob.residuals_vals(vv)

        J = np.empty((prob.npts, n))
        for i, h in enumerate(steps):
            e = np.zeros(n)
            e[i] = h
            J[:, i] = (resid(x + e) - resid(x - e)) / (2 * h)
        try:
            cov = np.linalg.pinv(J.T @ J)
        except np.linalg.LinAlgError:
            return {k: math.nan for k in names}, self._fractions(vals, None, slots), None
        factor = max(1.0, chi2_red) if self.error_scaling == "chi2" else 1.0
        cov = cov * factor
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        for nm in names:
            r = roots[nm]
            if r in slots:
                errors[nm] = float(sd[slots.index(r)])
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = cov / np.outer(sd, sd)
        return errors, self._fractions(vals, cov, slots), corr

    def _fractions(self, vals, cov, slots):
        m = self.model
        k_n = m.n
        if k_n == 0:
            return []

        def frac(vv):
            a = np.array([abs(vv[f"D{k}.area"]) for k in range(1, k_n + 1)])
            s = a.sum()
            return a / s if s > 0 else np.full(k_n, np.nan)

        f0 = frac(vals)
        if cov is None:
            return [(float(f), None) for f in f0]
        G = np.zeros((k_n, len(slots)))
        roots = self.prob.roots
        for j, s in enumerate(slots):
            if m.params[s].kind != "area":
                continue
            h = max(abs(vals[s]), 1e-6) * 1e-5
            vp, vm = dict(vals), dict(vals)
            for nm, r in roots.items():
                if r == s:
                    vp[nm] = vals[s] + h
                    vm[nm] = vals[s] - h
            G[:, j] = (frac(vp) - frac(vm)) / (2 * h)
        var = np.einsum("ij,jk,ik->i", G, cov, G)
        return [(float(f), float(np.sqrt(max(v, 0)))) for f, v in zip(f0, var)]


class _Budget(Exception):
    pass


# ==========================================================================
def fit(spectrum: Spectrum, model: DoubletModel, method: str = "trf", **kw) -> FitResult:
    """Convenience wrapper: ``Fitter(spectrum, model, method, **kw).run()``."""
    return Fitter(spectrum, model, method, **kw).run()


def compare_methods(spectrum: Spectrum, model: DoubletModel, methods=None, **kw) -> list[FitResult]:
    """Fit the same data from the same start with several optimisers."""
    methods = list(METHODS) if methods is None else methods
    return [fit(spectrum, model, m, **kw) for m in methods]


def _match_doublets(ref: FitResult, r: FitResult) -> list[int]:
    """Doublet order of ``r`` that best matches ``ref`` (fits are invariant
    under relabelling of the doublets)."""
    import itertools
    n = ref.model.n

    def cost(i, j):
        return (abs(ref.values[f"D{i}.delta"] - r.values[f"D{j}.delta"])
                + abs(abs(ref.values[f"D{i}.deq"]) - abs(r.values[f"D{j}.deq"])))
    ks = list(range(1, n + 1))
    if n <= 7:
        best = min(itertools.permutations(ks), key=lambda perm: sum(cost(i, j) for i, j in zip(ks, perm)))
        return list(best)
    used, out = set(), []
    for i in ks:
        j = min((j for j in ks if j not in used), key=lambda j: cost(i, j))
        used.add(j)
        out.append(j)
    return out


def comparison_table(results: list[FitResult]) -> str:
    """Side-by-side table of several fits of the same data.  Doublets are
    matched to the lowest-chi2 fit before comparing (label-swap invariant)."""
    if not results:
        return ""
    best = min(results, key=lambda r: r.chi2)
    m = best.model
    suffixes = ["delta", "deq", "wL"]
    if any(m.tie_root(f"D{k}.wR") == f"D{k}.wR" for k in range(1, m.n + 1)):
        suffixes.append("wR")
    keys = [f"D{k}.{s}" for k in range(1, m.n + 1) for s in suffixes]
    head = f"{'method':<24}{'chi2_red':>10}{'nfev':>8}{'time s':>8}" + "".join(f"{k:>11}" for k in keys) \
        + "".join(f"{'%D' + str(k):>8}" for k in range(1, m.n + 1))
    out = [head, "-" * len(head)]
    rows = []
    for r in results:
        perm = _match_doublets(best, r)
        mapped = {f"D{i}.{s}": r.values[f"D{j}.{s}"] for i, j in zip(range(1, m.n + 1), perm)
                  for s in suffixes}
        fr = [r.fractions[j - 1][0] for j in perm]
        rows.append((r, mapped))
        out.append(f"{r.method:<24}{r.chi2_red:>10.5f}{r.nfev:>8d}{r.elapsed:>8.2f}"
                   + "".join(f"{abs(mapped[k]) if k.split('.')[1] != 'delta' else mapped[k]:>11.4f}"
                             for k in keys)
                   + "".join(f"{100 * f:>8.2f}" for f in fr))
    out.append("-" * len(head))
    out.append(f"Agreement with the lowest-chi2 fit ({best.method}); doublets matched by position:")
    out.append(f"  {'method':<24}{'delta chi2':>12}{'max |dp|/sigma':>16}  same minimum?")
    for r, mapped in rows:
        z = []
        for k in keys:
            e = best.errors.get(k) or 0
            if e > 1e-6 and not best.at_bound(k):
                z.append(abs(abs(mapped[k]) - abs(best.values[k])) / e)
        dchi = r.chi2 - best.chi2
        zmax = max(z) if z else 0.0
        same = dchi < 1e-3 * max(best.chi2, 1.0) + 0.05 and zmax < 0.5
        out.append(f"  {r.method:<24}{dchi:>12.4f}{zmax:>16.3f}  {'yes' if same else 'NO (other local minimum)'}")
    return "\n".join(out)
