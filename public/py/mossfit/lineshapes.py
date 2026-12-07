"""Area-normalised line shapes used by the doublet model.

Every function returns a profile whose integral over the whole velocity axis is
1, so the *area* parameters of the model are true absorption areas
(transmission x mm/s).  This follows WMOSS (LNORM.FOR), where each line of a
quadrupole pair is generated with a prescribed area rather than a prescribed
depth.

Widths are full widths at half maximum (FWHM) in mm/s.
"""
from __future__ import annotations

import numpy as np
from scipy.special import wofz

#: Natural (source + absorber) Lorentzian FWHM used by WMOSS for its Voigt
#: lines: ``fwhml0 = 0.19`` mm/s in CONSTDEF.INC.
WMOSS_LORENTZ_FWHM = 0.19

#: WMOSS builds the Gaussian part of a Voigt line from the width parameter W
#: with the Fourier kernel exp(-(pi*k*W/2)^2) (SHAPE.FOR), i.e. a Gaussian
#: exp(-x^2/(W/2)^2).  Its true FWHM is W*sqrt(ln 2) = 0.8326*W, not W as the
#: manual states.  This factor converts a WMOSS width parameter to a true FWHM.
WMOSS_GAUSS_FACTOR = float(np.sqrt(np.log(2.0)))

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
_MIN_W = 1e-6


def lorentzian(v: np.ndarray, center: float, fwhm: float) -> np.ndarray:
    """Unit-area Lorentzian with full width ``fwhm``."""
    g = max(abs(float(fwhm)), _MIN_W) / 2.0
    x = np.asarray(v, dtype=float) - float(center)
    return (g / np.pi) / (x * x + g * g)


def gaussian(v: np.ndarray, center: float, fwhm: float) -> np.ndarray:
    """Unit-area Gaussian with full width ``fwhm``."""
    s = max(abs(float(fwhm)), _MIN_W) * _FWHM_TO_SIGMA
    x = np.asarray(v, dtype=float) - float(center)
    return np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2.0 * np.pi))


def voigt(v: np.ndarray, center: float, lorentz_fwhm: float,
          gauss_fwhm: float) -> np.ndarray:
    """Unit-area Voigt profile (Lorentzian convolved with a Gaussian).

    Evaluated exactly with the Faddeeva function.  Falls back to the pure
    Lorentzian/Gaussian when the other width is vanishingly small.
    """
    gl = abs(float(lorentz_fwhm))
    gg = abs(float(gauss_fwhm))
    if gg < 1e-5:
        return lorentzian(v, center, gl)
    if gl < 1e-6:
        return gaussian(v, center, gg)
    sigma = gg * _FWHM_TO_SIGMA
    gamma = gl / 2.0
    z = ((np.asarray(v, dtype=float) - float(center)) + 1j * gamma) / (sigma * np.sqrt(2.0))
    return np.real(wofz(z)) / (sigma * np.sqrt(2.0 * np.pi))


def voigt_fwhm(lorentz_fwhm: float, gauss_fwhm: float) -> float:
    """Approximate FWHM of a Voigt profile (Olivero & Longbothum, 0.02 %)."""
    fl, fg = abs(lorentz_fwhm), abs(gauss_fwhm)
    return 0.5346 * fl + np.sqrt(0.2166 * fl * fl + fg * fg)


def gauss_for_voigt_fwhm(total_fwhm: float, lorentz_fwhm: float) -> float:
    """Gaussian FWHM that gives a Voigt of ``total_fwhm`` (inverse of above)."""
    fv, fl = abs(total_fwhm), abs(lorentz_fwhm)
    inner = (fv - 0.5346 * fl) ** 2 - 0.2166 * fl * fl
    return float(np.sqrt(inner)) if inner > 0 else 0.0


def line(v: np.ndarray, center: float, width: float, shape: str,
         lorentz_fwhm: float = WMOSS_LORENTZ_FWHM) -> np.ndarray:
    """Dispatch: ``shape='lorentzian'`` uses ``width`` as the Lorentzian FWHM;
    ``shape='voigt'`` uses ``width`` as the Gaussian FWHM convolved with a
    Lorentzian of ``lorentz_fwhm`` (WMOSS convention)."""
    if shape == "voigt":
        return voigt(v, center, lorentz_fwhm, width)
    return lorentzian(v, center, width)
