"""Quadrupole-doublet model (WMOSS theoretical model 3).

Theory spectrum (relative transmission):

    T(v) = base + slope * v - sum_k  A_k * phi_k(v)

with each doublet k a pair of unit-area lines at  delta_k -/+ dEQ_k / 2

    phi_k(v) = [ L(v; delta - dEQ/2, wL) + r * L(v; delta + dEQ/2, wR) ] / (1 + r)

``r`` is the right/left area ratio (1 = symmetric doublet, each line carrying
half the area exactly as in WMOSS ULOLC3.FOR).  ``base``, ``slope`` and the
areas ``A_k`` enter linearly, like WMOSS's baselines and relative areas.

Line shape (per model):

* ``lorentzian`` – ``wL``/``wR`` are Lorentzian FWHM.
* ``voigt`` – ``wL``/``wR`` are Gaussian FWHM, convolved with a Lorentzian of
  FWHM ``gammaL`` (default 0.19 mm/s fixed, the WMOSS natural line width).
  With ``voigt_convention='wmoss'`` the width parameter follows WMOSS's own
  kernel, i.e. true Gaussian FWHM = 0.8326 * w (see lineshapes.py).

Area normalisation:

* ``continuous`` – each line integrates to 1 over the whole velocity axis.
* ``window`` – each line is normalised to unit area *inside the measured
  velocity window*, as WMOSS does (LNORM.FOR).  Only differs for broad lines
  whose tails run off the window.

Every parameter carries a value, a free/fixed flag, bounds and an optional tie
(equal to another parameter), mirroring WMOSS constraint codes.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .lineshapes import WMOSS_GAUSS_FACTOR, WMOSS_LORENTZ_FWHM, lorentzian, voigt

SHAPES = ("lorentzian", "voigt")
AREA_NORMS = ("continuous", "window")
VOIGT_CONVENTIONS = ("fwhm", "wmoss")
INF = math.inf

DOUBLET_KEYS = ("delta", "deq", "wL", "wR", "ratio", "area")
LABELS = {
    "delta": "δ (mm/s)", "deq": "ΔEQ (mm/s)", "wL": "Γ left", "wR": "Γ right",
    "ratio": "A_R/A_L", "area": "area", "base": "baseline",
    "slope": "slope", "gammaL": "Γ Lorentz (Voigt)",
}


@dataclass
class Parameter:
    name: str
    value: float
    free: bool = True
    lo: float = -INF
    hi: float = INF
    tie: str | None = None
    linear: bool = False
    kind: str = ""

    def clip(self, x: float) -> float:
        return float(min(max(x, self.lo), self.hi))

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("lo", "hi"):
            if math.isinf(d[k]):
                d[k] = None
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Parameter":
        d = dict(d)
        d["lo"] = -INF if d.get("lo") is None else float(d["lo"])
        d["hi"] = INF if d.get("hi") is None else float(d["hi"])
        return cls(**d)


class DoubletModel:
    """N quadrupole doublets + linear baseline."""

    def __init__(self, n_doublets: int = 1, shape: str = "lorentzian",
                 area_norm: str = "continuous", voigt_convention: str = "fwhm"):
        if shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}")
        self.shape = shape
        self.area_norm = area_norm
        self.voigt_convention = voigt_convention
        self.params: dict[str, Parameter] = {}
        self._add(Parameter("base", 1.0, True, -INF, INF, linear=True, kind="base"))
        self._add(Parameter("slope", 0.0, False, -INF, INF, linear=True, kind="slope"))
        self._add(Parameter("gammaL", WMOSS_LORENTZ_FWHM, False, 0.02, 2.0, kind="gammaL"))
        self.n = 0
        for i in range(n_doublets):
            self.add_doublet(delta=0.3 + 0.4 * i, deq=0.8 + 0.6 * i)

    # ----------------------------------------------------------- structure
    def _add(self, p: Parameter) -> None:
        self.params[p.name] = p

    def add_doublet(self, delta: float = 0.4, deq: float = 1.0, width: float = 0.3,
                    area: float = 0.05, ratio: float = 1.0) -> int:
        self.n += 1
        k = self.n
        wlo = 0.0 if self.shape == "voigt" else 0.05
        self._add(Parameter(f"D{k}.delta", delta, True, -6.0, 6.0, kind="delta"))
        self._add(Parameter(f"D{k}.deq", deq, True, 0.0, 6.0, kind="deq"))
        self._add(Parameter(f"D{k}.wL", width, True, wlo, 3.0, kind="width"))
        self._add(Parameter(f"D{k}.wR", width, True, wlo, 3.0, tie=f"D{k}.wL", kind="width"))
        self._add(Parameter(f"D{k}.ratio", ratio, False, 0.1, 10.0, kind="ratio"))
        self._add(Parameter(f"D{k}.area", area, True, 0.0, INF, linear=True, kind="area"))
        return k

    def remove_last_doublet(self) -> None:
        if self.n == 0:
            return
        k = self.n
        for key in DOUBLET_KEYS:
            self.params.pop(f"D{k}.{key}", None)
        for p in self.params.values():           # drop ties to removed params
            if p.tie and p.tie.startswith(f"D{k}."):
                p.tie = None
        self.n -= 1

    def set_n_doublets(self, n: int) -> None:
        while self.n < n:
            last = self.n
            if last:
                d = self.values()
                self.add_doublet(d[f"D{last}.delta"] + 0.3, d[f"D{last}.deq"] * 0.6 + 0.2,
                                 abs(d[f"D{last}.wL"]) or 0.3)
            else:
                self.add_doublet()
        while self.n > n:
            self.remove_last_doublet()

    def set_shape(self, shape: str) -> None:
        if shape not in SHAPES:
            raise ValueError(shape)
        if shape == self.shape:
            return
        from .lineshapes import gauss_for_voigt_fwhm, voigt_fwhm
        gl = self.params["gammaL"].value
        for k in range(1, self.n + 1):
            for side in ("wL", "wR"):
                p = self.params[f"D{k}.{side}"]
                if shape == "voigt":     # keep the same overall line width
                    g = gauss_for_voigt_fwhm(p.value, gl)
                    p.value = g / (WMOSS_GAUSS_FACTOR if self.voigt_convention == "wmoss" else 1.0)
                    p.lo = 0.0
                else:
                    g = p.value * (WMOSS_GAUSS_FACTOR if self.voigt_convention == "wmoss" else 1.0)
                    p.value = max(voigt_fwhm(gl, g), 0.06)
                    p.lo = max(p.lo, 0.05)
        self.shape = shape

    @property
    def names(self) -> list[str]:
        return list(self.params)

    def values(self) -> dict[str, float]:
        """Current values with ties resolved."""
        return self.resolve({k: p.value for k, p in self.params.items()})

    def resolve(self, vals: dict[str, float]) -> dict[str, float]:
        out = dict(vals)
        for name, p in self.params.items():
            root = self.tie_root(name)
            if root != name:
                out[name] = out[root]
        return out

    def tie_root(self, name: str) -> str:
        seen = set()
        while self.params[name].tie and name not in seen:
            seen.add(name)
            nxt = self.params[name].tie
            if nxt not in self.params:
                break
            name = nxt
        return name

    def set_values(self, vals: dict[str, float]) -> None:
        for k, v in vals.items():
            if k in self.params:
                self.params[k].value = float(v)

    def doublet_names(self, k: int) -> dict[str, str]:
        return {key: f"D{k}.{key}" for key in DOUBLET_KEYS}

    # ----------------------------------------------------------- physics
    def _line(self, v, center, width, gl, dv=None):
        if self.shape == "voigt":
            g = abs(width) * (WMOSS_GAUSS_FACTOR if self.voigt_convention == "wmoss" else 1.0)
            prof = voigt(v, center, gl, g)
        else:
            prof = lorentzian(v, center, width)
        if self.area_norm == "window" and dv is not None:
            s = float(np.sum(prof * dv))
            if s > 0:
                prof = prof / s
        return prof

    def basis(self, v: np.ndarray, vals: dict[str, float], k: int) -> np.ndarray:
        """Unit-area profile phi_k(v) of doublet k."""
        dv = np.abs(np.gradient(v)) if self.area_norm == "window" else None
        d = vals[f"D{k}.delta"]
        q = abs(vals[f"D{k}.deq"])
        r = abs(vals[f"D{k}.ratio"])
        gl = abs(vals["gammaL"])
        left = self._line(v, d - q / 2.0, vals[f"D{k}.wL"], gl, dv)
        right = self._line(v, d + q / 2.0, vals[f"D{k}.wR"], gl, dv)
        return (left + r * right) / (1.0 + r)

    def bases(self, v: np.ndarray, vals: dict[str, float]) -> np.ndarray:
        return np.array([self.basis(v, vals, k) for k in range(1, self.n + 1)]).reshape(self.n, -1)

    def linear_columns(self, v: np.ndarray, vals: dict[str, float]) -> dict[str, np.ndarray]:
        """T(v) = sum_j value_j * column_j over the linear parameters."""
        cols = {"base": np.ones_like(v), "slope": np.asarray(v, float)}
        phis = self.bases(v, vals)
        for k in range(1, self.n + 1):
            cols[f"D{k}.area"] = -phis[k - 1]
        return cols

    def evaluate(self, v: np.ndarray, vals: dict[str, float] | None = None):
        """Return (total, components, baseline); components[k] is the
        absorption A_k*phi_k (positive) of doublet k+1."""
        vals = self.values() if vals is None else self.resolve(vals)
        v = np.asarray(v, float)
        phis = self.bases(v, vals)
        areas = np.array([vals[f"D{k}.area"] for k in range(1, self.n + 1)])
        comps = areas[:, None] * phis if self.n else np.zeros((0, v.size))
        baseline = vals["base"] + vals["slope"] * v
        return baseline - comps.sum(axis=0), comps, baseline

    # ----------------------------------------------------------- reporting
    def line_positions(self, vals: dict[str, float] | None = None) -> list[tuple[float, float]]:
        vals = self.values() if vals is None else vals
        out = []
        for k in range(1, self.n + 1):
            d, q = vals[f"D{k}.delta"], abs(vals[f"D{k}.deq"])
            out.append((d - q / 2.0, d + q / 2.0))
        return out

    # ----------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "model": "quadrupole_doublets",
            "shape": self.shape,
            "area_norm": self.area_norm,
            "voigt_convention": self.voigt_convention,
            "n_doublets": self.n,
            "parameters": [p.to_json() for p in self.params.values()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DoubletModel":
        m = cls(0, d.get("shape", "lorentzian"), d.get("area_norm", "continuous"),
                d.get("voigt_convention", "fwhm"))
        m.params = {}
        for pj in d["parameters"]:
            p = Parameter.from_json(pj)
            m.params[p.name] = p
        m.n = int(d.get("n_doublets", sum(1 for k in m.params if k.endswith(".delta"))))
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "DoubletModel":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def copy(self) -> "DoubletModel":
        return copy.deepcopy(self)

    # ----------------------------------------------------------- convenience
    def set_equal_widths(self, on: bool) -> None:
        """Tie the right-line width to the left-line width in every doublet."""
        for k in range(1, self.n + 1):
            self.params[f"D{k}.wR"].tie = f"D{k}.wL" if on else None
            if not on:
                self.params[f"D{k}.wR"].free = self.params[f"D{k}.wL"].free

    def set_symmetric_areas(self, on: bool) -> None:
        """Fix the area ratio of every doublet to 1 (on) or let it float."""
        for k in range(1, self.n + 1):
            p = self.params[f"D{k}.ratio"]
            if on:
                p.value, p.free = 1.0, False
            else:
                p.free = True

    def set_shared_width(self, on: bool) -> None:
        """Force all doublets to share the width of doublet 1."""
        for k in range(2, self.n + 1):
            self.params[f"D{k}.wL"].tie = "D1.wL" if on else None
            if self.params[f"D{k}.wR"].tie in (None, "D1.wL", f"D{k}.wL"):
                self.params[f"D{k}.wR"].tie = f"D{k}.wL"
