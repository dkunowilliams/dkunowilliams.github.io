"""mossfit - Mössbauer spectrum fitting with quadrupole doublets.

Quick start::

    from mossfit import load_spectrum, DoubletModel, auto_guess, fit
    spec = load_spectrum("data.txt", vmax=12.007)
    model = auto_guess(spec, DoubletModel(2, shape="lorentzian"))
    result = fit(spec, model, method="trf")
    print(result.report())
"""
from .data import Spectrum, load_spectrum, save_spectrum_txt
from .model import DoubletModel, Parameter, SHAPES
from .fitter import (METHODS, FitResult, Fitter, Frame, compare_methods,
                     comparison_table, fit)
from .guess import auto_guess, find_dips

__version__ = "1.0.0"
__all__ = ["Spectrum", "load_spectrum", "save_spectrum_txt", "DoubletModel", "Parameter",
           "SHAPES", "METHODS", "FitResult", "Fitter", "Frame", "compare_methods",
           "comparison_table", "fit", "auto_guess", "find_dips"]
