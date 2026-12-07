"""Loading, folding and normalising Mössbauer spectra from text files.

Supported text layouts (comments starting with ``#``, ``%``, ``!`` or ``;`` and
any non-numeric header lines are skipped; columns may be separated by spaces,
tabs, commas or semicolons):

* **1 column** – counts per channel of an **already folded** spectrum (the
  default assumption).  A velocity scale needs either ``vmax``
  (``v = linspace(-vmax, vmax, n)``) or ``c0``/``step`` (WMOSS style:
  ``v = (channel - c0) * step``).  Raw, unfolded data from a triangular drive
  (e.g. the 512-channel Fitbauer ``.adt`` samples) can still be folded on
  request with ``fold='fold'`` (fold point auto-detected or given).
* **2 columns** – velocity (mm/s) and intensity.  The intensity may be counts,
  transmission (fraction or %) or absorption (fraction or %); it is detected
  automatically or set with ``kind``.
* **3 columns** – velocity, intensity and its uncertainty.

After loading, the spectrum is normalised the WMOSS way: the baseline "BL20"
is the mean of the first and last ``baseline_points`` (10) points and the
intensity is divided by it, so the off-resonance transmission is ~1.  For
count data the uncertainty is Poisson (sqrt(counts)); for already-normalised
data without an uncertainty column a constant noise level is estimated from the
point-to-point scatter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("auto", "counts", "transmission", "transmission_percent",
         "absorption", "absorption_percent")
FOLD_MODES = ("none", "fold", "auto")


@dataclass
class Spectrum:
    velocity: np.ndarray            # mm/s, ascending
    y: np.ndarray                   # relative transmission (baseline ~ 1)
    sigma: np.ndarray               # 1-sigma uncertainty of y
    name: str = "spectrum"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.velocity.size)

    def copy(self) -> "Spectrum":
        return Spectrum(self.velocity.copy(), self.y.copy(), self.sigma.copy(),
                        self.name, dict(self.meta))


# --------------------------------------------------------------------------
# Text parsing
# --------------------------------------------------------------------------
_SPLIT = re.compile(r"[;\t ]+")


def _parse_line(line: str) -> list[float] | None:
    s = line.strip()
    if not s or s[0] in "#%!;*":
        return None
    parts = [p for p in _SPLIT.split(s) if p]
    if len(parts) == 1 and "," in parts[0]:
        parts = [p for p in parts[0].split(",") if p]
    else:
        # A trailing/leading comma used as a separator next to spaces.
        parts = [p.strip(",") for p in parts if p.strip(",")]
    try:
        return [float(p) for p in parts]
    except ValueError:
        # Decimal commas ("0,123")?
        try:
            return [float(p.replace(",", ".")) for p in parts]
        except ValueError:
            return None


def read_numeric_table(path: str | Path) -> np.ndarray:
    """Read the numeric block of a text file as a 2-D array.

    Rows with the most common column count are kept; header/footer lines and
    comments are ignored.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = [r for r in (_parse_line(l) for l in text.splitlines()) if r]
    if not rows:
        raise ValueError(f"No numeric data found in {path}")
    counts = np.bincount([len(r) for r in rows])
    ncol = int(np.argmax(counts))
    data = np.array([r for r in rows if len(r) == ncol], dtype=float)
    if data.shape[0] < 10:
        raise ValueError(f"Only {data.shape[0]} data rows found in {path}")
    return data


# --------------------------------------------------------------------------
# Folding (triangular drive, mirror-image halves)
# --------------------------------------------------------------------------
def _sampler(counts: np.ndarray):
    """Linear interpolation C(channel) for 1-based channels with linear
    extrapolation beyond the ends."""
    c = np.asarray(counts, dtype=float)
    n = c.size
    x = np.arange(1, n + 1, dtype=float)

    def sample(ch):
        ch = np.asarray(ch, dtype=float)
        out = np.interp(ch, x, c)
        lo, hi = ch < 1, ch > n
        out = np.where(lo, c[0] + (ch - 1) * (c[1] - c[0]), out)
        out = np.where(hi, c[-1] + (ch - n) * (c[-1] - c[-2]), out)
        return out
    return sample


def symmetry_chi2(counts: np.ndarray, center: float, guard: int = 2) -> float:
    """Reduced chi-square of the differences between mirror channel pairs
    about ``center``.

    Interpolating between channels (non half-integer centres) averages
    neighbouring channels and lowers the noise of each pair by the factor
    (1-f)^2 + f^2; dividing it out keeps the search unbiased.  Without this
    the search drifts away from the true fold point for weak spectra.
    """
    n = counts.size
    s = _sampler(counts)
    d = np.arange(n // 2, dtype=float) + 0.5
    left, right = center - d, center + d
    ok = (left >= 1 + guard) & (right <= n - guard)
    if not np.any(ok):
        return np.inf
    cl, cr = s(left[ok]), s(right[ok])
    f = (center - 0.5) % 1.0
    g = (1 - f) ** 2 + f ** 2
    var = g * np.maximum(cl + cr, 1.0)
    return float(np.mean((cl - cr) ** 2 / var))


def find_fold_center(counts: np.ndarray, margin: float = 20.0) -> float:
    """Fold point (symmetry centre in 1-based channels) that best superimposes
    the two halves: half-channel grid search, then a least-squares parabola
    through the points within +/-2.5 channels of the minimum (robust when the
    absorption is weak and the symmetry chi-square is noisy)."""
    n = counts.size
    cands = np.arange(n / 2 - margin, n / 2 + margin + 1e-9, 0.5)
    vals = np.array([symmetry_chi2(counts, c) for c in cands])
    i = int(np.argmin(vals))
    sel = np.abs(cands - cands[i]) <= 2.5
    if sel.sum() >= 5:
        a, b, _ = np.polyfit(cands[sel] - cands[i], vals[sel], 2)
        if a > 0:
            x = -b / (2 * a)
            if abs(x) <= 2.5:
                return float(cands[i] + x)
    return float(cands[i])


def fold_counts(counts: np.ndarray, center: float) -> tuple[np.ndarray, np.ndarray]:
    """Fold to n/2 points (averaging mirror pairs).  Returns (folded, variance).

    Point k (0-based) averages channels ``center -/+ (k + 1/2)``; k = 0 is
    next to the fold point.  The variance accounts for the averaging of two
    channels and for the interpolation weights when the fold point is not a
    half-integer.
    """
    n = counts.size
    s = _sampler(counts)
    d = np.arange(n // 2, dtype=float) + 0.5
    folded = 0.5 * (s(center - d) + s(center + d))
    f = (center - 0.5) % 1.0
    factor = (1 - f) ** 2 + f ** 2       # sum of squared interpolation weights
    var = factor * np.maximum(folded, 1.0) / 2.0
    return folded, var


def _edge_trim(y: np.ndarray, max_trim: int = 3, rel: float = 0.15) -> int:
    """Number of points to drop at each end because of dead edge channels
    (e.g. the half-counts first channel of many .adt files)."""
    t = 0
    for _ in range(max_trim):
        r = y[t:y.size - t]
        if r.size < 20:
            break
        ref_l, ref_r = np.median(r[2:10]), np.median(r[-10:-2])
        bad_l = ref_l > 0 and abs(ref_l - r[0]) / ref_l > rel and abs(ref_l - r[1]) / ref_l < rel / 2
        bad_r = ref_r > 0 and abs(ref_r - r[-1]) / ref_r > rel and abs(ref_r - r[-2]) / ref_r < rel / 2
        if bad_l or bad_r:
            t += 1
        else:
            break
    return t


def _looks_folded_pair(counts: np.ndarray) -> tuple[bool, float]:
    """Heuristic: does a 1-column count spectrum consist of two mirror halves?"""
    n = counts.size
    if n < 64 or n % 2:
        return False, n / 2 + 0.5
    c = find_fold_center(counts)
    chi = symmetry_chi2(counts, c)       # ~1 for two mirror-image halves
    return chi < 10.0, c


# --------------------------------------------------------------------------
# Noise estimate for data without counts
# --------------------------------------------------------------------------
def estimate_noise(y: np.ndarray) -> float:
    """Robust white-noise sigma from second differences (MAD based)."""
    d2 = np.diff(np.asarray(y, dtype=float), 2)
    if d2.size < 5:
        return float(np.std(y)) or 1e-3
    mad = np.median(np.abs(d2 - np.median(d2)))
    s = 1.4826 * mad / np.sqrt(6.0)
    return float(s) if s > 0 else float(np.std(d2) / np.sqrt(6.0)) or 1e-3


def _detect_kind(y: np.ndarray) -> str:
    med = float(np.median(y))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    if med > 50 and ymax > 101.5:
        return "counts"
    if 50 < med and ymax <= 101.5 and ymin > 0:
        return "transmission_percent"
    if 0.5 < med <= 1.5:
        return "transmission"
    # Baseline near zero: absorption with dips pointing up (or down).
    if max(abs(ymin), abs(ymax)) > 1.5:
        return "absorption_percent"
    return "absorption"


# --------------------------------------------------------------------------
# Public loader
# --------------------------------------------------------------------------
def load_spectrum(path: str | Path, *, fold: str = "none", vmax: float | None = None,
                  center: float | None = None, c0: float | None = None,
                  step: float | None = None, reverse: bool = False,
                  iso_ref: float = 0.0, kind: str = "auto",
                  baseline_points: int = 10) -> Spectrum:
    """Load a spectrum from a text file and normalise it (see module doc).

    Parameters
    ----------
    fold : 'none' (default) | 'fold' | 'auto'
        Only used for 1-column channel data.  'none' = the data are already
        folded; 'fold' = fold raw mirror-image halves; 'auto' = fold only if
        the two halves are mirror images.
    vmax : float
        Maximum velocity (mm/s) of the folded / single-sweep spectrum.
    center : float
        Fold point in 1-based channels (auto-detected if None).
    c0, step : float
        WMOSS calibration (zero-velocity channel and mm/s per channel) applied
        to the folded spectrum instead of ``vmax``.
    reverse : bool
        Flip the sign of the velocity axis.
    iso_ref : float
        Velocity of the reference (e.g. alpha-Fe centroid) on the raw scale;
        it is subtracted so isomer shifts are reported versus that reference.
    kind : one of :data:`KINDS`
        Interpretation of the intensity column.
    """
    path = Path(path)
    table = read_numeric_table(path)
    meta: dict = {"file": str(path), "columns": int(table.shape[1])}
    sigma = None

    if table.shape[1] == 1:
        counts = table[:, 0]
        meta["raw_channels"] = int(counts.size)
        do_fold = fold == "fold"
        if fold == "auto":
            do_fold, _ = _looks_folded_pair(counts)
        if do_fold:
            cen = float(center) if center is not None else find_fold_center(counts)
            y, var = fold_counts(counts, cen)
            meta.update(folded=True, fold_center=round(cen, 4))
        else:
            y, var = counts.astype(float), np.maximum(counts, 1.0)
            meta["folded"] = "input (already folded)"
        npts = y.size
        if c0 is not None and step is not None:
            v = (np.arange(1, npts + 1) - float(c0)) * float(step)
            meta["velocity_scale"] = f"WMOSS c0={c0}, step={step} mm/s/ch"
        elif vmax is not None:
            v = np.linspace(-float(vmax), float(vmax), npts)
            meta["velocity_scale"] = f"vmax={vmax} mm/s"
        else:
            v = np.arange(1, npts + 1, dtype=float)
            meta["velocity_scale"] = "channels (no calibration given)"
            meta["warning"] = ("No velocity calibration: x axis is channel number. "
                               "Give vmax or c0/step.")
        sigma = np.sqrt(var)
        trim = _edge_trim(y)
        if trim:
            sl = slice(trim, npts - trim)
            v, y, sigma = v[sl], y[sl], sigma[sl]
            meta["edge_points_trimmed"] = trim
        intensity_kind = "counts"
    else:
        v = table[:, 0].copy()
        y = table[:, 1].copy()
        if table.shape[1] >= 3:
            sigma = np.abs(table[:, 2].copy())
        intensity_kind = _detect_kind(y) if kind == "auto" else kind
        if intensity_kind == "counts" and sigma is None:
            sigma = np.sqrt(np.maximum(y, 1.0))
        elif intensity_kind == "transmission_percent":
            y = y / 100.0
            sigma = None if sigma is None else sigma / 100.0
        elif intensity_kind in ("absorption", "absorption_percent"):
            scale = 100.0 if intensity_kind == "absorption_percent" else 1.0
            a = y / scale
            # Absorption peaks should point upwards; flip if they point down.
            if abs(np.min(a - np.median(a))) > abs(np.max(a - np.median(a))):
                a = -a
            y = 1.0 - a
            sigma = None if sigma is None else sigma / scale
        meta["folded"] = "input (already folded)"

    meta["intensity"] = intensity_kind

    order = np.argsort(v, kind="stable")
    v, y = v[order], y[order]
    if sigma is not None:
        sigma = sigma[order]
    if reverse:
        v = -v[::-1]
        y = y[::-1]
        sigma = None if sigma is None else sigma[::-1]

    # WMOSS "BL20" baseline: mean of the first and last points.
    nb = max(1, min(int(baseline_points), y.size // 4))
    bl = float(np.mean(np.concatenate([y[:nb], y[-nb:]])))
    if bl == 0:
        bl = 1.0
    meta["BL20"] = bl
    y = y / bl
    if sigma is None:
        s = estimate_noise(y)
        sigma = np.full_like(y, s)
        meta["sigma"] = f"estimated from scatter ({s:.3g})"
    else:
        sigma = sigma / abs(bl)
        meta["sigma"] = "Poisson (sqrt counts)" if intensity_kind == "counts" else "from file"
    sigma = np.where(sigma > 0, sigma, np.median(sigma[sigma > 0]) if np.any(sigma > 0) else 1e-3)

    if iso_ref:
        v = v - float(iso_ref)
        meta["iso_ref"] = float(iso_ref)

    return Spectrum(np.asarray(v, float), np.asarray(y, float),
                    np.asarray(sigma, float), name=path.stem, meta=meta)


def save_spectrum_txt(spec: Spectrum, path: str | Path) -> None:
    """Write velocity, normalised transmission and sigma as 3 columns."""
    hdr = f"{spec.name}\nvelocity_mm_s  transmission  sigma"
    np.savetxt(path, np.column_stack([spec.velocity, spec.y, spec.sigma]),
               fmt="%.6f  %.8f  %.8f", header=hdr)
