"""eprts - the bridge between the CW EPR page and torchspin (https://github.com/follmerlab/torchspin), the PyTorch port of
EasySpin by A. H. Follmer. Spectra are simulated by torchspin.pepper and fitted by torchspin.esfit, both run unchanged in
the browser: Pyodide has no PyTorch, so ``torchnp`` (public/py/torchnp.py) provides the part of torch's API they use,
on NumPy. Files are read with torchspin.eprload (Bruker) or the text reader below; the baseline is torchspin.basecorr
(EasySpin's basecorr) fitted outside the signal; starting values come from torchspin.autoguess.estimate_parameters.

It runs inside Pyodide in a web worker (public/js/eprfit-worker.js). The page sends one JSON string per command and gets
one JSON string back; while a fit runs, progress is sent with POST (set by the worker).

Units follow EasySpin and torchspin: fields in mT, frequencies in GHz, hyperfine couplings and strains in MHz, line
widths in mT; D and E are given in cm^-1 on the page and converted to MHz here.

Commands (handle(cmd, payload_json) -> reply_json, {"ok": true, "result": ...} or {"ok": false, "error": ...}):
  load      {files, unit, freq}                  read a spectrum
  process   {order, signal, crop, mode, auto}    baseline correction and cropping of the loaded spectrum
  simulate  {model, exp, fit, scripts?}          the model's spectrum, scaled to the data when there is data
  guess     {mwFreq, harmonic, ncomp}            starting values estimated from the spectrum
  fit       {model, exp, fit}                    one esfit run (the interactive panel's Start); progress while it runs
  autofit   {model, exp, fit}                    the automatic fit (below); progress while it runs
  nuclei    {formula} | {center, sites}          nuclei to fit, from a formula or a coordination sphere
"""
import importlib.util
import json
import math
import os
import re
import sys
import time
import types

import numpy as np

import torchnp  # noqa: F401  (registers itself as torch)


def _setup_torchspin():
    """Import torchspin's modules without its package __init__ (which loads every simulator, pulse EPR included), after
    rewriting the two torch dtype attributes NumPy lacks."""
    if "torchspin" in sys.modules:
        return
    spec = importlib.util.find_spec("torchspin")
    if spec is None:
        raise ImportError("torchspin is not installed")
    root = list(spec.submodule_search_locations)[0]
    torchnp.patch_package(root)
    pkg = types.ModuleType("torchspin")
    pkg.__path__ = [root]
    pkg.__version__ = "1.0.0"
    try:
        from importlib.metadata import version
        pkg.__version__ = version("torchspin")
    except Exception:
        pass
    sys.modules["torchspin"] = pkg


_setup_torchspin()
import torchspin  # noqa: E402
from torchspin.spinsystem import SpinSystem  # noqa: E402
from torchspin.experiment import Experiment, Options  # noqa: E402
from torchspin.pepper import pepper  # noqa: E402
from torchspin.garlic import garlic  # noqa: E402
from torchspin.chili import chili, ChiliOptions  # noqa: E402
from torchspin.esfit import esfit, FitOptions  # noqa: E402
from torchspin.dataproc import basecorr  # noqa: E402
from torchspin.eprload import eprload  # noqa: E402
from torchspin.autoguess import estimate_parameters  # noqa: E402
from torchspin.isotopologues import _element_isotopes  # noqa: E402
from torchspin.nucdata import nucdata  # noqa: E402

TORCHSPIN_VERSION = torchspin.__version__
POST = None                      # set by the worker: callable(dict) that sends a message to the page
DATA_DIR = "/home/pyodide/eprdata"
DEBUG = False                    # timings of the model search on stderr (for testing)
CM1_TO_MHZ = 29979.2458          # 1 cm^-1 in MHz
G_FACTOR = 71.44773              # g = G_FACTOR * nu(GHz) / B(mT)   (h / mu_B in mT/GHz)
MHZ_PER_MT = 13.99624493          # mu_B/h in MHz/mT (A(MHz) = spacing(mT) * g * MHZ_PER_MT)
_raw = None
_proc = None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(np.asarray(x).tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, complex):
        return float(x.real)
    return x


def handle(cmd, payload):
    try:
        p = json.loads(payload) if payload else {}
        fn = COMMANDS.get(cmd)
        if fn is None:
            raise ValueError("unknown command " + str(cmd))
        return json.dumps(_jsonable({"ok": True, "result": fn(p)}))
    except Exception as error:  # the page shows the message
        return json.dumps({"ok": False, "error": (str(error) or error.__class__.__name__)[:600]})


def _num(v, default=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


# ---------------------------------------------------------------- reading files (the formats of the previous version)
FIELD_UNITS = {"g": 0.1, "gauss": 0.1, "mt": 1.0, "t": 1000.0, "kg": 100.0}


def _first(params, *keys):
    for k in keys:
        if k in params and params[k] not in (None, ""):
            return params[k]
    return None


def _read_bruker(path):
    """A Bruker BES3T (.DSC/.DTA) or ESP (.par/.spc) cw spectrum, through torchspin.eprload."""
    x, y, params = eprload(path)
    if isinstance(x, list) or np.ndim(y) != 1:
        raise ValueError("this is a 2D data set; open a single field-swept cw spectrum")
    y = np.real(np.asarray(y)).astype(float)
    x = np.asarray(x, dtype=float)
    unit = str(_first(params, "XUNI", "JUN") or "G").strip("'\" ").lower()
    if unit not in FIELD_UNITS:
        raise ValueError(f"the x axis is in '{unit}', not a magnetic field: this tool reads field-swept cw spectra")
    x = x * FIELD_UNITS[unit]
    info = {"format": "Bruker BES3T" if path.lower().endswith((".dsc", ".dta")) else "Bruker ESP", "unit_in_file": unit}
    freq = _num(_first(params, "MWFQ", "MF"))
    if freq:
        info["mwFreq"] = freq / 1e9 if freq > 1e6 else freq       # Hz in BES3T, GHz in ESP
    mod = _num(_first(params, "B0MA"))
    if mod:
        info["modAmp"] = mod * 1000.0                              # T -> mT
    else:
        mod = _num(_first(params, "RMA"))
        if mod:
            info["modAmp"] = mod / 10.0                            # G -> mT (ESP)
    harmonic = _num(_first(params, "RCHM"))
    info["harmonic"] = int(harmonic) if harmonic is not None else 1
    power = _num(_first(params, "MWPW"))
    if power:
        info["power_mW"] = power * 1000.0
    temp = _num(_first(params, "STMP", "TE"))
    if temp:
        info["temperature"] = temp
    return x, y, info


_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _read_text(path, unit="auto"):
    """Columns of numbers (field, intensity), after any header. Three or more columns: a first column that counts
    1, 2, 3, ... is an index (Bruker Xenon exports) and is skipped; then field and intensity are the next two."""
    with open(path, "rb") as f:
        text = f.read().decode("latin-1")
    rows, header, skip = [], [], 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if not rows:
                skip += 1
            continue
        tokens = [t for t in re.split(r"[,;\s]+", s) if t]
        if tokens and all(_NUMBER.match(t) for t in tokens):
            rows.append([float(t) for t in tokens])
        elif not rows:
            header.append(s)
            skip += 1
    if len(rows) < 10:
        raise ValueError("no columns of numbers found (expected field and intensity)")
    width = min(len(r) for r in rows[: min(len(rows), 50)])
    rows = [r[:width] for r in rows if len(r) >= width]
    table = np.array(rows, dtype=float)
    if width == 1:
        raise ValueError("only one column of numbers: the field axis is missing")
    col = 0
    if width >= 3 and np.allclose(table[:, 0], np.arange(table[0, 0], table[0, 0] + len(table))):
        col = 1
    x, y = table[:, col], table[:, col + 1]
    head = " ".join(header)
    freq = None
    m = re.search(r"([0-9]+\.?[0-9]*)\s*GHz", head, re.I)
    if m:
        freq = float(m.group(1))
    if unit == "auto":
        if re.search(r"\[\s*mT\s*\]|\(\s*mT\s*\)|\bmT\b", head):
            unit = "mt"
        elif re.search(r"\[\s*G\s*\]|\(\s*G\s*\)|\bGauss\b|\bG\b", head):
            unit = "g"
        else:
            unit = "guess"
    info = {"format": "text", "header_lines": skip, "index_column": col == 1, "harmonic": 1}
    if freq:
        info["mwFreq"] = freq
    return x, y, unit, info


def _uniform(x, y):
    """Sorted by field, duplicates dropped, and on an evenly spaced axis (pepper simulates on one)."""
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    keep = np.concatenate([[True], np.diff(x) > 0])
    x, y = x[keep], y[keep]
    if x.size < 10:
        raise ValueError("fewer than 10 points with different fields")
    steps = np.diff(x)
    if np.max(np.abs(steps - steps.mean())) > 1e-3 * abs(steps.mean()):
        xu = np.linspace(x[0], x[-1], x.size)
        return xu, np.interp(xu, x, y), True
    return x, y, False


def cmd_load(p):
    global _raw, _proc
    names = p.get("files") or []
    if not names:
        raise ValueError("no file given")
    paths = [os.path.join(DATA_DIR, n) for n in names]
    lower = [n.lower() for n in names]
    bruker = None
    for ext_a, ext_b in ((".dta", ".dsc"), (".spc", ".par")):
        for k in [k for k, n in enumerate(lower) if n.endswith(ext_a)]:
            base = names[k][: -len(ext_a)]
            partner = [j for j, n in enumerate(lower) if n == (base + ext_b).lower()]
            if partner:
                # eprload wants both files with the same base name and its own spelling of the extensions
                os.replace(paths[partner[0]], os.path.join(DATA_DIR, base + ext_b.upper()))
                os.replace(paths[k], os.path.join(DATA_DIR, base + ext_a.upper()))
                bruker = os.path.join(DATA_DIR, base + ext_a.upper())
                break
        if bruker:
            break
    if bruker is None:
        lone = [n for n in lower if n.endswith((".dta", ".dsc", ".spc", ".par"))]
        if lone and len(lone) == len(names):
            raise ValueError("a Bruker spectrum needs both files: choose the .DSC and the .DTA (or .par and .spc) together")
        texts = [k for k, n in enumerate(lower) if not n.endswith((".dta", ".dsc", ".spc", ".par"))]
        x, y, unit, info = _read_text(paths[texts[0]], p.get("unit") or "auto")
        name = names[texts[0]]
        if unit == "guess":
            # X-band spectra in gauss run from about 1000 to 7000 G; in mT, below about 1500
            freq = info.get("mwFreq") or _num(p.get("freq"))
            if freq:
                mid = float(np.median(x))
                g_if_gauss = G_FACTOR * freq / (mid / 10) if mid > 0 else 0
                g_if_mt = G_FACTOR * freq / mid if mid > 0 else 0
                unit = "g" if abs(math.log(max(g_if_gauss, 1e-9) / 2)) < abs(math.log(max(g_if_mt, 1e-9) / 2)) else "mt"
            else:
                unit = "g" if np.max(np.abs(x)) > 1500 else "mt"
            info["unit_guessed"] = True
        x = x * FIELD_UNITS[unit]
        info["unit_in_file"] = unit
    else:
        x, y, info = _read_bruker(bruker)
        name = os.path.basename(bruker)
    x, y, resampled = _uniform(np.asarray(x, float), np.asarray(y, float))
    info.update(resampled=resampled, points=int(x.size), name=name)
    _raw = {"x": x, "y": y, "info": info}
    _proc = None
    return {"x": x, "y": y, "info": info}


# ---------------------------------------------------------------- baseline and cropping (the previous algorithm)
def _in_ranges(x, ranges):
    sel = np.zeros(x.size, bool)
    for r in ranges or []:
        lo, hi = _num(r[0]), _num(r[1])
        if lo is None or hi is None:
            continue
        lo, hi = min(lo, hi), max(lo, hi)
        sel |= (x >= lo) & (x <= hi)
    return sel


def auto_signal(x, y):
    """Where the signal is: the field range outside which the spectrum is flat (a guess for the baseline regions).
    The spectrum is smoothed, its straight-line trend removed, and the range taken where it departs from the
    ends by more than 4 % of its full height, widened by 5 % of the sweep on each side."""
    n = x.size
    k = max(3, n // 150)
    ys = np.convolve(y, np.ones(k) / k, mode="same")
    edge = max(5, n // 20)
    ends = np.r_[0:edge, n - edge:n]
    coef = np.polyfit(x[ends], ys[ends], 1)
    d = ys - np.polyval(coef, x)
    span = np.max(d[edge:-edge]) - np.min(d[edge:-edge]) if n > 2 * edge else np.ptp(d)
    if span <= 0:
        return [float(x[0] + 0.2 * (x[-1] - x[0])), float(x[0] + 0.8 * (x[-1] - x[0]))]
    noise = np.median(np.abs(d[ends] - np.median(d[ends])))
    big = np.where(np.abs(d) > max(0.04 * span, 6 * noise))[0]
    big = big[(big > edge // 2) & (big < n - edge // 2)]
    if big.size == 0:
        return [float(x[0] + 0.2 * (x[-1] - x[0])), float(x[0] + 0.8 * (x[-1] - x[0]))]
    pad = 0.05 * (x[-1] - x[0])
    lo = max(x[0] + 0.03 * (x[-1] - x[0]), x[big[0]] - pad)
    hi = min(x[-1] - 0.03 * (x[-1] - x[0]), x[big[-1]] + pad)
    return [float(lo), float(hi)]


def cmd_process(p):
    global _proc
    if _raw is None:
        raise ValueError("no spectrum loaded")
    x, y = _raw["x"], _raw["y"]
    crop = p.get("crop")
    keep = np.ones(x.size, bool)
    if crop and _num(crop[0]) is not None and _num(crop[1]) is not None:
        lo, hi = sorted([_num(crop[0]), _num(crop[1])])
        keep = (x >= lo) & (x <= hi)
        if keep.sum() < 20:
            raise ValueError("fewer than 20 points left inside the field range")
    xc, yc = x[keep], y[keep]
    mode = p.get("mode", "poly")
    signal = p.get("signal") or []
    auto = None
    if p.get("auto"):
        auto = auto_signal(xc, yc)
        signal = [auto]
    order = int(p.get("order", 1))
    if mode == "none":
        baseline = np.zeros_like(yc)
        region = np.zeros(xc.size, bool)
    elif mode == "offset":
        region = ~_in_ranges(xc, signal)
        baseline = np.full_like(yc, np.mean(yc[region]) if region.any() else np.mean(yc))
    else:
        region = ~_in_ranges(xc, signal)
        if region.sum() <= order + 1:
            raise ValueError("too few points outside the signal regions for this polynomial order; widen the "
                             "baseline regions or lower the order")
        # EasySpin's basecorr (torchspin.dataproc.basecorr), fitted only on the points outside the signal
        _, baseline = basecorr(yc, 1, order, region)
        baseline = np.asarray(baseline, float)
    _proc = {"x": xc, "y": yc - baseline, "raw": yc, "baseline": baseline, "region": region}
    return {"x": xc, "y": yc - baseline, "raw": yc, "baseline": baseline, "region": region, "auto": auto}


# ---------------------------------------------------------------- the model
# The page sends {components: [...], params: {id: {value, fit, vary}}} with these ids per component k:
#   ck.g1..g3, ck.lwG, ck.lwL, ck.gs1..gs3 (g strain), ck.hs1..hs3 (H strain, MHz), ck.as1..as3 (A strain of one
#   nucleus, MHz), ck.D, ck.E (cm^-1), ck.nj.A1..A3 (MHz)
# A component: {S, gmode ('iso'|'axial'|'rhombic'|'auto'), lw ('gauss'|'lorentz'|'voigt'), lwtype ('lwpp'|'fwhm'),
#               strain, hstrain, astrain, asnuc, gacorr, zfs, nuclei: [{iso, count, amode}],
#               regime ('powder'|'solution'|'slow')}
# The regime chooses torchspin's simulator: 'powder' pepper (solids and frozen solutions), 'solution' garlic (isotropic
# spectra in solution: g and couplings isotropic, S = 1/2), 'slow' chili (slow rotational motion, S = 1/2 and at most one
# nucleus, with the parameter ck.logtc = log10 of the rotational correlation time in s).
# gmode 'auto' is rhombic in the spin system; the automatic fit picks iso, axial or rhombic for it.
# The weights of the components (and their common scale and a fitted baseline) are not parameters: for every set of
# nonlinear parameters they are solved by least squares, non-negative (variable projection).
_NG = {"iso": 1, "axial": 2, "rhombic": 3, "auto": 3}


def _regime(c):
    return c.get("regime") or "powder"


def _gm(c):
    return "iso" if _regime(c) == "solution" else c.get("gmode", "auto")


def _am(c, nu):
    return "iso" if _regime(c) == "solution" else nu.get("amode", "iso")


def _astrain_nucleus(c):
    if not c.get("astrain") or _regime(c) != "powder":
        return None
    nuc = [n for n in c.get("nuclei") or []]
    j = int(c.get("asnuc") or 1) - 1
    return j if 0 <= j < len(nuc) and nuc[j].get("iso") else None


def _ids(model):
    out = []
    for i, c in enumerate(model["components"]):
        pre = f"c{i + 1}."
        n = _NG[_gm(c)]
        out += [pre + f"g{j}" for j in range(1, n + 1)]
        if c.get("lw", "gauss") in ("gauss", "voigt"):
            out.append(pre + "lwG")
        if c.get("lw", "gauss") in ("lorentz", "voigt"):
            out.append(pre + "lwL")
        powder = _regime(c) == "powder"
        if c.get("strain") and powder:
            out += [pre + f"gs{j}" for j in range(1, n + 1)]
        if c.get("hstrain") and powder:
            out += [pre + f"hs{j}" for j in range(1, n + 1)]
        aj = _astrain_nucleus(c)
        if aj is not None:
            out += [pre + f"as{j}" for j in range(1, _NG[c["nuclei"][aj].get("amode", "iso")] + 1)]
        if c.get("zfs") and float(c.get("S", 0.5)) > 0.5 and powder:
            out += [pre + "D", pre + "E"]
        for jn, nu in enumerate(_nuclei(c)):
            if nu.get("iso"):
                out += [pre + f"n{jn + 1}.A{j}" for j in range(1, _NG[_am(c, nu)] + 1)]
        if _regime(c) == "slow":
            out.append(pre + "logtc")
    return out


def _nuclei(c):
    """The nuclei of a component that its simulator takes (chili: one nucleus)."""
    nuc = list(c.get("nuclei") or [])
    return nuc[:1] if _regime(c) == "slow" else nuc


def _expand(vals, mode):
    """Principal values [x, y, z] from 1 (iso), 2 ([perp, par]) or 3 values."""
    if mode == "iso":
        return [vals[0]] * 3
    if mode == "axial":
        return [vals[0], vals[0], vals[1]]
    return list(vals[:3])


def _systems(model, v, expand=False):
    """One torchspin SpinSystem per component, from the values v {id: value}. expand=True lists every equivalent
    nucleus separately instead of using SpinSystem.n: torchspin's pepper with Method='perturb' ignores n (1.0.0)."""
    out = []
    for i, c in enumerate(model["components"]):
        pre = f"c{i + 1}."
        S = float(c.get("S", 0.5)) if _regime(c) == "powder" else 0.5
        powder = _regime(c) == "powder"
        gm = _gm(c)
        n = _NG[gm]
        get = lambda key, d=0.0: float(v.get(pre + key, d))
        g = _expand([get(f"g{j}") for j in range(1, n + 1)], "iso" if n == 1 else "axial" if n == 2 else "rhombic")
        kw = {"S": [S], "g": [g]}
        shape = c.get("lw", "gauss")
        widths = [abs(get("lwG")) if shape in ("gauss", "voigt") else 0.0,
                  abs(get("lwL")) if shape in ("lorentz", "voigt") else 0.0]
        kw["lw" if c.get("lwtype") == "fwhm" else "lwpp"] = widths
        if c.get("strain") and powder:
            kw["gStrain"] = [[abs(x) for x in _expand([get(f"gs{j}") for j in range(1, n + 1)],
                                                     "iso" if n == 1 else "axial" if n == 2 else "rhombic")]]
        if c.get("hstrain") and powder:
            kw["HStrain"] = [abs(x) for x in _expand([get(f"hs{j}") for j in range(1, n + 1)],
                                                    "iso" if n == 1 else "axial" if n == 2 else "rhombic")]
        if c.get("zfs") and S > 0.5 and powder:
            kw["D"] = [[get("D") * CM1_TO_MHZ, get("E") * CM1_TO_MHZ]]
        nucs, counts, A = [], [], []
        nuclei = _nuclei(c)
        order = []
        for jn, nu in enumerate(nuclei):
            if not nu.get("iso"):
                continue
            am = _am(c, nu)
            vals = [get(f"n{jn + 1}.A{j}") for j in range(1, _NG[am] + 1)]
            nucs.append(nu["iso"])
            counts.append(max(1, int(nu.get("count", 1))))
            A.append(_expand(vals, am))
            order.append(jn)
        aj = _astrain_nucleus(c)
        if aj is not None and aj in order:
            # torchspin (like EasySpin) puts A strain on the first nucleus: move that nucleus to the front
            k = order.index(aj)
            for lst in (nucs, counts, A):
                lst.insert(0, lst.pop(k))
            am = nuclei[aj].get("amode", "iso")
            kw["AStrain"] = [abs(x) for x in _expand([get(f"as{j}") for j in range(1, _NG[am] + 1)], am)]
            if c.get("strain"):
                kw["gAStrainCorr"] = float(c.get("gacorr", 1) or 1)
        if nucs and expand and any(n_ > 1 for n_ in counts):
            nucs = [q for q, n_ in zip(nucs, counts) for _ in range(n_)]
            A = [a for a, n_ in zip(A, counts) for _ in range(n_)]
            counts = [1] * len(nucs)
        if nucs:
            kw["Nucs"] = nucs
            kw["A"] = A
            if any(n_ > 1 for n_ in counts):
                kw["n"] = counts
        if _regime(c) == "slow":
            kw["tcorr"] = 10.0 ** get("logtc", -8.0)
        out.append(SpinSystem(**kw))
    return out


def _values(model):
    return {k: float(q["value"]) for k, q in model["params"].items()}


def _sim_method(sys_, choice, stage):
    """pepper's resonance solver for one component. 'auto': exact diagonalization for spin systems without nuclei and
    for S > 1/2; for S = 1/2 with nuclei, second-order perturbation theory while searching and the exact (or, for large
    systems, hybrid) solver for the final refinement, as KNOWN_LIMITATIONS.md of torchspin advises."""
    if choice and choice != "auto":
        return choice, None
    nucs = list(sys_.Nucs or [])
    if not nucs:
        return "matrix", None
    if float(sys_.S[0]) > 0.5:
        return "matrix", None
    counts = list(sys_.n or [1] * len(nucs))
    if stage == "search":
        return "perturb", None
    states = 2
    for nuc, k in zip(nucs, counts):
        I = _spin_of(nuc)
        states *= int(round((2 * I + 1) ** k))
    if states <= 64 and all(k == 1 for k in counts):
        return "matrix", None
    # hybrid: the strongest coupled single nucleus in the exact core, the rest by perturbation theory
    A = np.abs(np.asarray(sys_.A, float)).reshape(len(nucs), -1).max(axis=1)
    singles = [j for j in range(len(nucs)) if counts[j] == 1]
    if singles:
        core = max(singles, key=lambda j: A[j])
        return "hybrid", [core + 1]
    return "perturb", None


_SPIN_CACHE = {}


def _spin_of(nuc):
    """Nuclear spin of an isotope ('14N') or of the most abundant magnetic isotope of an element ('Cu')."""
    if nuc in _SPIN_CACHE:
        return _SPIN_CACHE[nuc]
    if re.match(r"^\d", nuc):
        I = float(np.asarray(nucdata(nuc)[0]).ravel()[0])
    else:
        masses, ab = _element_isotopes(re.sub(r"^\([^)]*\)", "", nuc))
        spins = [float(np.asarray(nucdata(f"{m}{nuc}")[0]).ravel()[0]) for m in masses]
        mag = [(a, s) for a, s in zip(ab, spins) if s > 0]
        I = max(mag)[1] if mag else 0.0
    _SPIN_CACHE[nuc] = I
    return I


def _experiment(exp, x):
    e = {"mwFreq": float(exp["mwFreq"]), "Range": [float(x[0]), float(x[-1])], "nPoints": int(x.size),
         "Harmonic": int(exp.get("harmonic", 1))}
    mod = _num(exp.get("modAmp"))
    if mod and mod > 0 and e["Harmonic"] > 0:
        e["ModAmp"] = mod
    temp = _num(exp.get("temperature"))
    if temp and temp > 0:
        e["Temperature"] = temp
    return Experiment(**e)


def _axis(exp):
    if _proc is not None:
        return _proc["x"]
    n = int(_num(exp.get("nPoints"), 2048))
    return np.linspace(float(exp["rangeLo"]), float(exp["rangeHi"]), max(64, min(n, 20000)))


def _grid(exp, sys_, stage="final"):
    """Orientation grid (pepper's GridSize): the page's choice, else torchspin's default [19, 4] while searching and
    [31, 4] for the final spectra of systems with nuclei or S > 1/2."""
    gs = _num(exp.get("gridSize"))
    if gs:
        return [int(gs), 4]
    if stage == "search":
        return [19, 4]
    return [31, 4] if (sys_.Nucs or float(sys_.S[0]) > 0.5) else [19, 4]


# garlic's default accumulation (nearest field bin) does not change with small changes of g or A, which stalls the fit:
# 'linear' splits each line between two bins and is smooth in the line positions (torchspin's advice for fitting)
GARLIC_OPT = Options(AccumMethod="linear")


def _simulate_components(model, v, exp, x, stage="final"):
    systems = _systems(model, v)
    e = _experiment(exp, x)
    out = []
    for i, s in enumerate(systems):
        regime = _regime(model["components"][i])
        if regime == "solution":
            _, y = garlic(s, e, GARLIC_OPT)
            out.append(np.asarray(y, float).ravel())
            continue
        if regime == "slow":
            _, y = chili(s, e, ChiliOptions())
            out.append(np.asarray(y, float).ravel())
            continue
        method, core = _sim_method(s, exp.get("simMethod", "auto"), stage)
        if method.startswith("perturb") and s.n is not None and any(int(k) > 1 for k in s.n):
            one = {"components": [model["components"][i]], "params": {}}
            pre = f"c{i + 1}."
            vv = {k.replace(pre, "c1.", 1): x for k, x in v.items() if k.startswith(pre)}
            s = _systems(one, vv, expand=True)[0]
        kw = {"GridSize": _grid(exp, s, stage), "Verbosity": 0, "Method": method}
        if core:
            kw["HybridCoreNuclei"] = core
        _, y = pepper(s, e, Options(**kw))
        out.append(np.asarray(y, float).ravel())
    return out


def _design(n, order):
    t = np.linspace(-1.0, 1.0, n)
    return np.stack([t ** k for k in range(order + 1)], 1) if order >= 0 else np.zeros((n, 0))


def _combine(comps, data, keep, order):
    """Non-negative weights of the components and a free polynomial baseline, by least squares on the points kept."""
    from scipy.optimize import lsq_linear
    n = data.size
    P = _design(n, order)
    M = np.column_stack(comps + [P[:, k] for k in range(P.shape[1])])
    scale = np.maximum(np.abs(M[keep]).max(axis=0), 1e-300)
    lb = np.r_[np.zeros(len(comps)), np.full(P.shape[1], -np.inf)]
    r = lsq_linear(M[keep] / scale, data[keep], bounds=(lb, np.full(lb.size, np.inf)), method="bvls")
    coef = r.x / scale
    w = coef[: len(comps)]
    base = P @ coef[len(comps):] if P.shape[1] else np.zeros(n)
    return w, base


def _curves(model, exp, v, fit=None, stage="final", comps=None):
    x = _axis(exp)
    if comps is None:
        comps = _simulate_components(model, v, exp, x, stage)
    out = {"x": x}
    order = int(_num((fit or {}).get("baseline"), -1))
    if _proc is not None:
        data = _proc["y"]
        keep = ~_in_ranges(x, (fit or {}).get("exclude") or [])
        w, base = _combine(comps, data, keep, order)
        parts = [wk * ck for wk, ck in zip(w, comps)]
        total = np.sum(parts, axis=0) + base
        res = data - total
        if not np.any(np.asarray(w) > 0):
            # no positive weight fits (the model is out of place): draw it at the height of the data, for the eye only
            mx = max(max(float(np.max(np.abs(ck))) for ck in comps), 1e-300)
            parts = [ck * float(np.max(np.abs(data[keep]))) / mx for ck in comps]
            total = np.sum(parts, axis=0) + base
        out.update(total=total, components=parts, residual=res, baseline_fit=base, weights=w,
                   rmsd=float(np.sqrt(np.mean(res[keep] ** 2))), mask=bool((~keep).any()))
    else:
        mx = max(max(np.max(np.abs(c)) for c in comps), 1e-300)
        parts = [c / mx for c in comps]
        out.update(total=np.sum(parts, axis=0), components=parts, residual=None, rmsd=None, weights=[1.0] * len(comps))
    return out


def cmd_simulate(p):
    model, exp = p["model"], p["exp"]
    c = _curves(model, exp, _values(model), p.get("fit"))
    if p.get("scripts"):
        c.update(_scripts(model, exp, p.get("fit") or {}, p.get("names") or [], c))
    return c


# ---------------------------------------------------------------- starting values from the spectrum
def _ripples(x, y, freq, width=40.0):
    """Resolved structure: windows of the spectrum (40 mT, overlapping) whose high-pass part has a clear period (at least
    six cycles across the window). Neighbouring windows that agree within 8 % make one finding. Returns
    [{field, period (mT), A (MHz, the spacing at that field's g), strength}], strongest first."""
    from scipy.ndimage import gaussian_filter1d
    dx = float(x[1] - x[0])
    n = int(round(width / dx))
    if n < 48 or x.size < n or not freq:
        return []
    span = float(np.ptp(y)) or 1.0
    found = []
    for a in range(0, x.size - n + 1, max(1, n // 4)):
        seg = y[a:a + n]
        if np.ptp(seg) < 0.03 * span:
            continue
        hp = (seg - gaussian_filter1d(seg, width / 8 / dx, mode="nearest")) * np.hanning(n)
        F = np.abs(np.fft.rfft(hp, 4 * n))
        f = np.fft.rfftfreq(4 * n, dx)
        ok = (f >= 6 / width) & (f < 1 / (6 * dx))
        if not ok.any():
            continue
        i = int(np.argmax(np.where(ok, F, 0)))
        strength = float(F[i] / (np.median(F[ok]) + 1e-300))
        if strength < 8:
            continue
        found.append((float(x[a + n // 2]), 1 / float(f[i]), strength))
    groups = []
    for B, per, st in found:
        for gr in groups:
            if abs(gr[-1][0] - B) <= width and abs(gr[-1][1] - per) <= 0.08 * per:
                gr.append((B, per, st))
                break
        else:
            groups.append([(B, per, st)])
    out = []
    for gr in groups:
        if len(gr) < 2:
            continue
        wts = np.array([st for _, _, st in gr])
        B = float(np.average([b for b, _, _ in gr], weights=wts))
        per = float(np.average([q for _, q, _ in gr], weights=wts))
        g = G_FACTOR * freq / B
        out.append({"field": B, "period": per, "A": per * g * MHZ_PER_MT, "strength": float(wts.sum())})
    return sorted(out, key=lambda r: -r["strength"])


def cmd_guess(p):
    """Starting values from the spectrum: torchspin.autoguess.estimate_parameters (g values from the turning points of
    the derivative spectrum, the line width from their widths), the symmetry from how far apart the g values are, and
    any resolved hyperfine spacing."""
    if _proc is None:
        raise ValueError("open a spectrum first")
    x, y = _proc["x"], _proc["y"]
    freq = _num(p.get("mwFreq"))
    if not freq:
        raise ValueError("set the microwave frequency first")
    harmonic = int(_num(p.get("harmonic"), 1))
    yd = np.gradient(y, x) if harmonic == 0 else y
    nspec = max(1, int(_num(p.get("ncomp"), 1)))
    # only the signal region: noise at the ends of a narrow sweep would otherwise be taken for turning points
    lo, hi = auto_signal(x, yd)
    sel = (x >= lo) & (x <= hi)
    if sel.sum() < 20:
        sel = np.ones(x.size, bool)
    est = estimate_parameters(x[sel], yd[sel], freq, nSpecies=nspec)
    gs = sorted([float(g) for g in np.ravel(est.get("g", []))], reverse=True)
    lw = float(np.ravel(est.get("lwpp", [1.0]))[0])
    lw = max(0.05, lw)
    if not gs:
        raise ValueError("no clear signal found")
    while len(gs) < 3:
        gs.append(gs[-1])
    species = [gs[3 * k: 3 * k + 3] for k in range(max(1, len(gs) // 3))]
    g = species[0]
    fields = [G_FACTOR * freq / q for q in g]
    close = 1.2 * lw
    d1, d2 = abs(fields[1] - fields[0]), abs(fields[2] - fields[1])
    symmetry = "iso" if d1 < close and d2 < close else ("axial" if d1 < close or d2 < close else "rhombic")
    out = {"g": g, "lw": lw, "symmetry": symmetry, "fields": sorted(fields), "species": species,
           "giso": float(est.get("giso", np.mean(g)))}
    rip = _ripples(x, yd, freq, width=min(40.0, 0.5 * float(np.ptp(x))))
    if rip:
        out["ripples"] = rip[:3]
        line = _line_width(x, y if harmonic != 0 else yd)
        out["lw_line"] = float(max(0.01, min(line or lw, 0.8 * rip[0]["period"])))
        # resolved lines: the centre of the pattern for g (the turning points are those of single lines)
        centre = _pattern_centre(x, yd)
        if centre:
            out["giso"] = float(G_FACTOR * freq / centre)
            out["g"] = [out["giso"]] * 3
            out["fields"] = [G_FACTOR * freq / out["giso"]] * 3
            out["symmetry"] = "iso"
            out["from_centre"] = True
    return out


# ---------------------------------------------------------------- which nuclei to fit (formula or structure)
METALS = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg La Ce Pr Nd Sm Eu Gd "
             "Tb Dy Ho Er Tm Yb Lu Th U".split())
_A_METAL = {"Ti": [30, 50], "V": [180, 500], "Cr": [50, 50], "Mn": [250, 250], "Co": [100, 300], "Cu": [60, 500],
            "Mo": [100, 200], "Ru": [50, 100], "Rh": [20, 20], "Pd": [30, 30], "Ag": [50, 50], "W": [100, 150],
            "Re": [1000, 1000], "Os": [100, 100], "Ir": [50, 50], "Pt": [500, 1000], "Au": [50, 50], "Hg": [1000, 1000]}
_A_LIGAND = {"H": 10, "B": 15, "N": 40, "F": 100, "Al": 20, "P": 80, "Cl": 20, "As": 100, "Se": 50, "Br": 100, "I": 100}


def _formula_counts(text):
    """Element counts of a formula such as 'C38H45FeN2P3Si', '[Cu(NH3)4]SO4', 'CuCl2·2H2O'."""
    t = re.sub(r"[\s\[\]{}+\-]|\^?\d*[+-]$", "", str(text or ""))
    total = {}

    def parse(seg):
        out, stack, i = {}, [], 0
        cur = out
        while i < len(seg):
            ch = seg[i]
            if ch == "(":
                stack.append(cur)
                cur = {}
                i += 1
            elif ch == ")":
                m = re.match(r"\d+", seg[i + 1:])
                k = int(m.group()) if m else 1
                i += 1 + (len(m.group()) if m else 0)
                inner, cur = cur, stack.pop()
                for el, c in inner.items():
                    cur[el] = cur.get(el, 0) + c * k
            else:
                m = re.match(r"([A-Z][a-z]?)(\d*)", seg[i:])
                if not m:
                    raise ValueError(f"cannot read the formula near '{seg[i:]}'")
                cur[m.group(1)] = cur.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
                i += len(m.group())
        if stack:
            raise ValueError("unbalanced parentheses in the formula")
        return out

    for part in re.split(r"[·•*.]", t):
        m = re.match(r"^(\d+)(.*)$", part)
        mult, part = (int(m.group(1)), m.group(2)) if m else (1, part)
        for el, c in parse(part).items():
            total[el] = total.get(el, 0) + c * mult
    if not total:
        raise ValueError("type a formula")
    return total


def _nucleus_choice(el):
    """(name for Nucs, magnetic abundance, note) of element el, from torchspin's nuclear data: one isotope when it is
    (nearly) the only one, else the natural mixture (torchspin expands it into isotopologues)."""
    try:
        masses, ab = _element_isotopes(el)
    except ValueError:
        return None, 0.0, f"{el}: unknown element"
    mag = []
    for m, a in zip(masses, ab):
        I = float(np.asarray(nucdata(f"{m}{el}")[0]).ravel()[0])
        if I > 0:
            mag.append((f"{m}{el}", a))
    if not mag:
        return None, 0.0, f"{el}: no stable isotope with a nuclear spin"
    mag.sort(key=lambda t: -t[1])
    total = sum(a for _, a in mag)
    if mag[0][1] >= 0.99:
        return mag[0][0], total, f"{mag[0][0]} ({100 * mag[0][1]:.3g} %)"
    return el, total, el + " natural: " + ", ".join(f"{q} {100 * f:.3g} %" for q, f in mag)


def cmd_nuclei(p):
    out, skipped, notes = [], [], []

    def add(el, count, metal, why):
        name, abund, note = _nucleus_choice(el)
        if name is None or abund < 0.05:
            skipped.append(f"{el} ×{count}: " + (note if name is None else f"only {100 * abund:.2g} % magnetic isotopes"))
            return
        if metal:
            out.append({"iso": name, "count": count, "amode": "axial", "A": _A_METAL.get(el, [100, 100]),
                        "note": f"{why}; {note}"})
        else:
            out.append({"iso": name, "count": count, "amode": "iso", "A": [_A_LIGAND.get(el, 30)], "note": f"{why}; {note}"})

    if p.get("sites") is not None:
        center = p.get("center")
        if center:
            add(center, 1, True, "the metal")
        for site in p["sites"]:
            el, k = site["el"], int(site.get("count", 1))
            add(el, k, el in METALS, f"bonded to {center} at {float(site.get('dist', 0)):.2f} Å")
        if p.get("formula"):
            notes.append(f"Structure: {p['formula']}; the first coordination sphere of {center}.")
        if p.get("metals", 1) > 1:
            notes.append(f"The molecule has {p['metals']} metal atoms; the first one was taken as the spin center.")
    else:
        counts = _formula_counts(p.get("formula"))
        for el in [el for el in counts if el in METALS]:
            add(el, min(counts[el], 2), True, "metal" + (f" ×{counts[el]}" if counts[el] > 1 else ""))
        for el, k in counts.items():
            if el in METALS:
                continue
            if el in ("C", "O"):
                skipped.append(f"{el} ×{k}: " + ("1.1 % 13C" if el == "C" else "0.04 % 17O"))
                continue
            if el == "H":
                skipped.append(f"H ×{k}: unresolved couplings, part of the line width")
                continue
            if k > 6:
                skipped.append(f"{el} ×{k}: too many to be all bonded to the spin center (counter-ion or periphery?); "
                               "add the bonded ones by hand")
                continue
            add(el, k, False, "in the formula")
        notes.append("From a formula alone it is not known which atoms are bonded to the spin center: remove the ones "
                     "that are not, or use a structure.")
    return {"nuclei": out, "skipped": skipped, "notes": notes}


# ---------------------------------------------------------------- fitting with torchspin.esfit
METHODS = {"global": "particle swarm, then Nelder–Mead (global)", "simplex": "Nelder–Mead simplex",
           "trf": "trust-region reflective least squares", "levmar": "Levenberg–Marquardt", "lbfgsb": "L-BFGS-B",
           "powell": "Powell", "swarm": "particle swarm", "genetic": "genetic algorithm",
           "montecarlo": "Monte Carlo with annealing", "grid": "grid search"}
POSITIVE = re.compile(r"\.(lwG|lwL|gs\d|hs\d|as\d)$")
WIDTHS = re.compile(r"\.(lwG|lwL|gs\d|hs\d|as\d)$")
COUPLING = re.compile(r"\.n\d+\.A\d$")


def _bounds(model, ids):
    lb, ub = [], []
    for k in ids:
        q = model["params"][k]
        v, d = float(q["value"]), abs(float(q.get("vary", 0) or 0))
        lo, hi = v - d, v + d
        if POSITIVE.search(k):
            lo = max(lo, 0.0)
        if re.search(r"\.lw[GL]$", k):
            lo = max(lo, 1e-4)        # a line width of zero is a stick spectrum, which cannot be modulated
        if re.search(r"\.g\d$", k):
            lo = max(lo, 0.1)
        if COUPLING.search(k) and v >= 0:
            lo = max(lo, 0.0)
        if k.endswith(".logtc"):
            lo, hi = max(lo, -11.0), min(hi, -6.0)
        lb.append(lo)
        ub.append(hi)
    return np.array(lb), np.array(ub)


class _Problem:
    """The fit of a model to the corrected spectrum: free parameter ids, the model function esfit calls (simulate all
    components, then solve weights and baseline), and progress reporting to the page."""

    def __init__(self, model, exp, fit, free, stage="final", label=""):
        if _proc is None:
            raise ValueError("open a spectrum to fit")
        self.model, self.exp, self.fit, self.free = model, exp, fit, list(free)
        self.x = _proc["x"]
        self.keep = ~_in_ranges(self.x, fit.get("exclude") or [])
        if self.keep.sum() < 20:
            raise ValueError("fewer than 20 points left to fit outside the excluded ranges")
        self.data = _proc["y"][self.keep]
        self.order = int(_num(fit.get("baseline"), -1))
        self.base = _values(model)
        self.stage, self.label = stage, label
        self.n_sim = 0
        self.t0 = time.time()
        self.trace = TRACE
        self.best = (math.inf, None)

    def values(self, p):
        v = dict(self.base)
        for k, x in zip(self.free, np.asarray(p, float).ravel()):
            v[k] = float(x)
        return v

    def __call__(self, p):
        v = self.values(p)
        comps = _simulate_components(self.model, v, self.exp, self.x, self.stage)
        self.n_sim += 1
        w, base = _combine(comps, _proc["y"], self.keep, self.order)
        total = (np.sum([wk * ck for wk, ck in zip(w, comps)], axis=0) + base)[self.keep]
        r = float(np.sqrt(np.mean((self.data - total) ** 2)))
        if r < self.best[0]:
            self.best = (r, v)
            if not self.trace or r < self.trace[-1][1]:
                self.trace.append([TOTAL[0] + self.n_sim, r, time.time() - START[0]])
                if len(self.trace) > 4000:
                    del self.trace[1:2000:2]
        return total

    def progress(self, info):
        now = time.time()
        best_x = info.get("best_x")
        best_f = info.get("best_f")
        n = int(info.get("n_evaluations") or 0)
        best = min(self.best[0], self.trace[-1][1]) if self.trace else self.best[0]
        if math.isfinite(best) and (not self.trace or self.trace[-1][1] != best or now - START[0] - self.trace[-1][2] > 2):
            self.trace.append([TOTAL[0] + self.n_sim, best, now - START[0]])
        if POST is None or now - LAST_POST[0] < 1.0:
            return True
        LAST_POST[0] = now
        v = self.best[1] if self.best[1] is not None else (self.values(best_x) if best_x is not None else self.base)
        try:
            c = _curves(self.model, self.exp, v, self.fit, self.stage)
        except Exception:
            return True
        POST({"type": "progress", "values": {k: v[k] for k in self.free}, "allValues": v, "rmsd": c.get("rmsd"),
              "nSims": TOTAL[0] + self.n_sim, "elapsed": now - START[0], "stage": self.label,
              "curves": {"x": c["x"], "total": c["total"], "components": c["components"], "residual": c["residual"]},
              "trace": self.trace[-400:], "gmodes": [cc.get("gmode") for cc in self.model["components"]]})
        return True


TOTAL = [0]          # simulations made by earlier stages of the running fit (for the progress line)
LAST_POST = [0.0]    # when progress was last sent to the page (at most once a second, over all stages)
TRACE = []           # [simulations, best rmsd, seconds] over all stages of the running fit (the page's rmsd trace)
START = [time.time()]


def _run_esfit(prob, method, lb, ub, p0, fit, max_iter=None, target=None, uncert=True):
    opts = FitOptions(method=method, target=target or fit.get("target") or "fcn", autoscale="lsq", baseline=-1,
                      max_iter=int(max_iter or _num(fit.get("maxIter"), 0) or 400), seed=_seed(fit),
                      compute_uncertainties=uncert, progress=prob.progress, progress_interval=0.5,
                      max_time=_num(fit.get("maxTime")))
    if method in ("global", "swarm"):
        opts.swarm_size = int(max(10, min(30, 6 + 3 * len(p0))))
    if method == "genetic":
        opts.ga_population = int(max(16, min(50, 8 + 4 * len(p0))))
    p0 = np.clip(np.asarray(p0, float), lb, ub)
    r = esfit(prob.data, prob, p0=p0, lb=lb, ub=ub, options=opts)
    TOTAL[0] += prob.n_sim
    prob.n_sim = 0
    return r


def _seed(fit):
    s = _num(fit.get("seed"))
    return int(s) if s is not None else None


def _at_bound(p, lb, ub):
    span = np.maximum(ub - lb, 1e-12)
    return (np.abs(p - lb) < 1e-3 * span) | (np.abs(ub - p) < 1e-3 * span)


def _result(model, exp, fit, free, r, prob, extra=None):
    v = prob.values(r.pfit)
    c = _curves(model, exp, v, fit, "final")
    lb, ub = _bounds(model, free)
    std = np.asarray(r.pstd, float) if r.pstd is not None else np.full(len(free), np.nan)
    at = _at_bound(np.asarray(r.pfit, float), lb, ub)
    table = {}
    for j, k in enumerate(free):
        s = float(std[j]) if j < std.size else float("nan")
        table[k] = {"std": s, "ci95": [v[k] - 1.96 * s, v[k] + 1.96 * s], "at_bound": bool(at[j])}
    if prob.trace:
        prob.trace.append([TOTAL[0], min(prob.trace[-1][1], c["rmsd"]), time.time() - START[0]])
    out = {"values": {k: v[k] for k in free}, "allValues": v, "table": table, "curves": c, "rmsd": c["rmsd"],
           "nSims": TOTAL[0], "elapsed": time.time() - START[0], "at_bound": [k for j, k in enumerate(free) if at[j]],
           "weights": c["weights"], "method": r.algorithm, "r_squared": float(getattr(r, "r_squared", float("nan"))),
           "interrupted": bool(getattr(r, "interrupted", False)), "trace": prob.trace[-400:]}
    if extra:
        out.update(extra)
    out["report"] = _report(model, exp, fit, out)
    return out


def _free(model, fit):
    ids = _ids(model)
    fixed = set(fit.get("fixed") or [])
    return [k for k in ids if model["params"][k].get("fit", True) and k not in fixed
            and float(model["params"][k].get("vary", 0) or 0) > 0]


def cmd_fit(p):
    """One esfit run with the chosen method (the interactive panel's Start), from the current values."""
    model, exp, fit = p["model"], p["exp"], p.get("fit") or {}
    free = _free(model, fit)
    if not free:
        raise ValueError("no parameter to fit: untick fix (with a range above zero) for at least one")
    TOTAL[0] = 0
    START[0] = time.time()
    TRACE.clear()
    LAST_POST[0] = 0.0
    method = fit.get("method") or "global"
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    stage = "final" if fit.get("simStage") != "search" else "search"
    prob = _Problem(model, exp, fit, free, stage, METHODS[method])
    lb, ub = _bounds(model, free)
    p0 = np.array([float(model["params"][k]["value"]) for k in free])
    r = _run_esfit(prob, method, lb, ub, p0, fit)
    return _result(model, exp, fit, free, r, prob)


# ---------------------------------------------------------------- the automatic fit
def _with_symmetry(model, k, sym, v):
    """A copy of the model whose component k has g symmetry sym, its g (and strain) values merged accordingly."""
    m = json.loads(json.dumps(model))
    c = m["components"][k]
    old = _NG[_gm(c)]
    pre = f"c{k + 1}."
    g = [v.get(pre + f"g{j}") for j in range(1, old + 1)]
    g = _expand(g, "iso" if old == 1 else "axial" if old == 2 else "rhombic")
    new = {"iso": [np.mean(g)], "axial": None, "rhombic": g}[sym]
    if sym == "axial":
        # the two closest principal values make g_perp
        srt = sorted(g)
        if srt[1] - srt[0] < srt[2] - srt[1]:
            new = [(srt[0] + srt[1]) / 2, srt[2]]
        else:
            new = [(srt[1] + srt[2]) / 2, srt[0]]
    for kind in ("g", "gs", "hs"):
        vals = [v.get(pre + f"{kind}{j}") for j in range(1, old + 1)]
        if vals[0] is None:
            continue
        for j in range(1, 4):
            m["params"].pop(pre + f"{kind}{j}", None)
        vals = new if kind == "g" else _expand(vals, "iso" if old == 1 else "axial" if old == 2 else "rhombic")
        if kind != "g":
            vals = {"iso": [np.mean(vals)], "axial": [np.mean(vals[:2]), vals[2]], "rhombic": vals}[sym]
        ref = model["params"].get(pre + f"{kind}1", {"vary": 0.02, "fit": True})
        for j, x in enumerate(vals, 1):
            m["params"][pre + f"{kind}{j}"] = {"value": float(x), "fit": ref.get("fit", True), "vary": ref.get("vary", 0.02)}
    c["gmode"] = sym
    return m


def _bic(rss, n, k):
    return n * math.log(max(rss, 1e-300) / n) + k * math.log(n)


# ---------------------------------------------------------------- the automatic model search
# The automatic fit can search for the spin system itself: families of models (one line of any g symmetry, radicals in
# solution with sets of equivalent nuclei, slow-motion nitroxides, metal centres with a resolved metal hyperfine
# coupling, high-spin Fe(III), and pairs of these) are fitted briefly, ranked by the Bayesian information criterion, and
# the best is refined. Each family uses the torchspin simulator suited to it (pepper, garlic or chili).
DEFAULT_SEARCH_NUCLEI = "1H, 14N, Cu, 51V, 55Mn"


def _pattern_centre(x, y):
    """Field at the centre of a resolved derivative pattern: halfway between its first strong maximum and its last strong
    minimum (the outermost lines of a symmetric hyperfine pattern), or None."""
    from scipy.signal import find_peaks
    span = float(np.ptp(y)) or 1.0
    mx, _ = find_peaks(y, prominence=0.15 * span)
    mn, _ = find_peaks(-y, prominence=0.15 * span)
    if not mx.size or not mn.size or mn[-1] <= mx[0]:
        return None
    return 0.5 * float(x[mx[0]] + x[mn[-1]])


def _line_width(x, y):
    """Peak-to-peak width of single resolved lines: the median distance from a maximum of the derivative spectrum to
    the next minimum, over the strong ones."""
    from scipy.signal import find_peaks
    span = float(np.ptp(y)) or 1.0
    mx, _ = find_peaks(y, prominence=0.15 * span)
    mn, _ = find_peaks(-y, prominence=0.15 * span)
    d = []
    for i in mx:
        nxt = mn[mn > i]
        if nxt.size:
            d.append(float(x[nxt[0]] - x[i]))
    return float(np.median(d)) if d else None


def _characterise(exp, fit):
    """What the spectrum looks like: the derivative spectrum, where the signal is (its core, without padding), the noise,
    the width of single lines, the centre of the pattern, resolved structure."""
    x, y = _proc["x"], _proc["y"]
    harmonic = int(_num(exp.get("harmonic"), 1))
    if harmonic == 0:
        yd = np.gradient(y, x)
    elif harmonic == 2:
        yd = np.cumsum(y) * float(x[1] - x[0])
        yd = yd - np.linspace(yd[0], yd[-1], yd.size)
    else:
        yd = y
    freq = float(exp["mwFreq"])
    keep = ~_in_ranges(x, fit.get("exclude") or [])
    n = x.size
    k = max(1, n // 400)
    ys = np.convolve(yd, np.ones(k) / k, mode="same")
    lo, hi = auto_signal(x, yd)
    outside = ~((x >= lo) & (x <= hi))
    noise = float(np.std(yd[outside & keep])) if (outside & keep).sum() > 20 else 0.02 * float(np.ptp(yd))
    span = float(np.ptp(ys))
    big = np.where(np.abs(ys - np.median(ys[outside])) > max(0.03 * span, 4 * noise) if outside.any() else
                   np.abs(ys) > 0.03 * span)[0]
    a, b = (int(big[0]), int(big[-1])) if big.size else (0, n - 1)
    core = [float(x[a]), float(x[b])]
    width = max(core[1] - core[0], 4 * float(x[1] - x[0]))
    sel = (x >= core[0]) & (x <= core[1])
    lw = _line_width(x[sel], yd[sel]) or 0.15 * width
    centre = _pattern_centre(x[sel], yd[sel]) or 0.5 * (core[0] + core[1])
    strongest = float(x[int(np.argmax(np.abs(ys)))])
    rip = _ripples(x, yd, freq, width=min(40.0, 0.5 * float(np.ptp(x))))
    return {"x": x, "yd": yd, "freq": freq, "core": core, "width": width, "lw": float(max(lw, 2 * float(x[1] - x[0]))),
            "centre": centre, "g_centre": G_FACTOR * freq / centre, "strongest": strongest,
            "g_hi": G_FACTOR * freq / max(core[0], 1e-3), "g_lo": G_FACTOR * freq / core[1], "noise": noise,
            "ripples": rip}


def _P(value, vary, fit=True):
    return {"value": float(value), "vary": float(abs(vary)), "fit": bool(fit)}


def _component(regime="powder", S="0.5", gmode="iso", lw="gauss", nuclei=None, **extra):
    c = {"S": str(S), "gmode": gmode, "lw": lw, "lwtype": "lwpp", "strain": False, "hstrain": False, "astrain": False,
         "asnuc": 1, "gacorr": "1", "zfs": False, "nuclei": nuclei or [], "regime": regime}
    c.update(extra)
    return c


def _one(comp, params):
    """A one-component model from a component and its parameters given without the 'c1.' prefix."""
    return {"components": [comp], "params": {"c1." + k: q for k, q in params.items()}}


def _merge(models):
    """One model holding the components of several (their parameter ids renumbered)."""
    out = {"components": [], "params": {}}
    for m in models:
        for i, c in enumerate(m["components"]):
            k = len(out["components"]) + 1
            out["components"].append(json.loads(json.dumps(c)))
            pre = f"c{i + 1}."
            for pid, q in m["params"].items():
                if pid.startswith(pre):
                    out["params"][f"c{k}." + pid[len(pre):]] = dict(q)
    return out


def _with_values(model, v):
    m = json.loads(json.dumps(model))
    for k in _ids(m):
        if k in v:
            m["params"][k]["value"] = float(v[k])
    return m


def _quick(model, exp, fit, label, method="simplex", iters=None, target="fcn"):
    """A short fit of a candidate model: (BIC, rmsd, model with the fitted values)."""
    free = _free(model, fit)
    prob = _Problem(model, exp, fit, free, "search", label)
    n = int(prob.keep.sum())
    if free:
        lb, ub = _bounds(model, free)
        p0 = np.array([float(model["params"][k]["value"]) for k in free])
        _run_esfit(prob, method, lb, ub, p0, fit, max_iter=iters or (40 + 15 * len(free)), target=target, uncert=False)
    else:
        prob(np.zeros(0))
        TOTAL[0] += prob.n_sim
    prob.progress({})
    rmsd, v = prob.best
    k = len(free) + len(model["components"])            # the weights count too
    return _bic(rmsd ** 2 * n, n, k), rmsd, _with_values(model, v or prob.base)


def _seed_g(ch):
    """Principal g values from torchspin's estimate_parameters on the core of the signal, sorted high to low."""
    x, yd = ch["x"], ch["yd"]
    sel = (x >= ch["core"][0]) & (x <= ch["core"][1])
    try:
        est = estimate_parameters(x[sel], yd[sel], ch["freq"], nSpecies=1)
        gs = sorted([float(g) for g in np.ravel(est.get("g", []))], reverse=True)[:3]
    except Exception:
        gs = []
    while len(gs) < 3:
        gs.append(gs[-1] if gs else ch["g_centre"])
    lo, hi = min(ch["g_lo"], ch["g_hi"]), max(ch["g_lo"], ch["g_hi"])
    return [float(min(max(g, lo), hi)) for g in gs]


def _line_families(ch):
    """S = 1/2 without resolved hyperfine structure: one line of each g symmetry, and rhombic with g strain."""
    g = _seed_g(ch)
    lw = ch["lw"]
    gspan = max(0.004, 0.7 * (ch["g_hi"] - ch["g_lo"]))
    out = [("one line, isotropic g", "line", _one(_component("powder", gmode="iso", lw="voigt"),
                                                  {"g1": _P(ch["g_centre"], gspan), "lwG": _P(lw, 1.5 * lw),
                                                   "lwL": _P(0.3 * lw, 1.5 * lw)}))]
    if ch["width"] > 2.5 * lw:
        perp, par = (0.5 * (g[1] + g[2]), g[0]) if abs(g[1] - g[2]) < abs(g[0] - g[1]) else (0.5 * (g[0] + g[1]), g[2])
        out.append(("one line, axial g", "line", _one(_component("powder", gmode="axial"),
                                                      {"g1": _P(perp, gspan), "g2": _P(par, gspan),
                                                       "lwG": _P(lw, 1.5 * lw)})))
        out.append(("one line, rhombic g", "line", _one(_component("powder", gmode="rhombic"),
                                                        {"g1": _P(g[0], gspan), "g2": _P(g[1], gspan),
                                                         "g3": _P(g[2], gspan), "lwG": _P(lw, 1.5 * lw)})))
        gs = max(0.002, 0.3 * (ch["g_hi"] - ch["g_lo"]))
        out.append(("one line, rhombic g with g strain", "line",
                    _one(_component("powder", gmode="rhombic", strain=True),
                         {"g1": _P(g[0], gspan), "g2": _P(g[1], gspan), "g3": _P(g[2], gspan),
                          "lwG": _P(0.5 * lw, lw), "gs1": _P(gs, gs), "gs2": _P(gs, gs), "gs3": _P(gs, gs)})))
    return out


def _spin_ok(nuc):
    try:
        return _spin_of(nuc) > 0
    except Exception:
        return False


def _split_nuclei(text):
    """The nuclei to try, from the page's list: light nuclei (for radicals) and metals (for metal centres)."""
    light, metals, bad = [], [], []
    for t in re.split(r"[\s,;]+", str(text or "")):
        t = t.strip()
        if not t:
            continue
        el = re.sub(r"^\d+", "", t)
        if not _spin_ok(t):
            bad.append(t)
        elif el in METALS:
            metals.append(t)
        else:
            light.append(t)
    return light, metals, bad


def _parallel_lines(ch, I):
    """The low-field parallel hyperfine lines of an axial metal centre (Cu(II): four, I = 3/2): maxima of the derivative
    spectrum below the strong perpendicular feature. Returns (g parallel, A parallel in MHz) or None."""
    from scipy.signal import find_peaks
    x, yd = ch["x"], ch["yd"]
    lw = ch["lw"]
    sel = (x >= ch["core"][0]) & (x < ch["strongest"] - 3 * lw)
    if sel.sum() < 10:
        return None
    xs, ys = x[sel], yd[sel]
    span = float(np.ptp(yd)) or 1.0
    pk, _ = find_peaks(ys, prominence=max(0.02 * span, 3 * ch["noise"]), distance=max(2, int(lw / (x[1] - x[0]))))
    if pk.size < 2:
        return None
    pos = xs[pk][:int(2 * I + 1)]
    d = float(np.median(np.diff(pos)))
    if d <= 0:
        return None
    centre = float(pos[0]) + I * d                 # the first line is at centre - I * A
    gpar = G_FACTOR * ch["freq"] / centre
    return gpar, d * gpar * MHZ_PER_MT


def _metal_families(ch, metals):
    """Metal centres with a resolved metal hyperfine coupling (frozen solutions and powders): Cu(II), VO(2+), Mn(II) and
    any other metal nucleus asked for, axial g and A, with g strain."""
    out = []
    lw = ch["lw"]
    g = _seed_g(ch)
    gperp = G_FACTOR * ch["freq"] / ch["strongest"]
    if not 1.85 < gperp < 2.35:
        return out                     # these S = 1/2 metal centres have their strong (perpendicular) feature near g = 2
    for nuc in metals:
        el = re.sub(r"^\d+", "", nuc)
        I = _spin_of(nuc)
        if el == "Cu":
            if ch["width"] < 15 or ch["g_hi"] < 2.1:
                continue
            gpar = min(2.5, max(gperp + 0.12, 0.5 * (ch["g_hi"] + gperp)))
            apar = 500.0
            seen = _parallel_lines(ch, I)
            if seen and 2.1 < seen[0] < 2.6 and 200 < seen[1] < 800:
                gpar, apar = seen
            comp = _component("powder", gmode="axial", strain=True, nuclei=[{"iso": nuc, "count": 1, "amode": "axial"}])
            prm = {"g1": _P(gperp, 0.03), "g2": _P(gpar, 0.05 if seen else 0.15), "lwG": _P(lw, 1.5 * lw),
                   "gs1": _P(0.005, 0.005), "gs2": _P(0.01, 0.01), "n1.A1": _P(60, 60),
                   "n1.A2": _P(apar, 0.25 * apar if seen else 250)}
            out.append((f"Cu(II): axial g and {nuc} hyperfine", "metal", _one(comp, prm)))
        elif el == "V":
            if ch["width"] < 30:
                continue
            comp = _component("powder", gmode="axial", strain=True, nuclei=[{"iso": nuc, "count": 1, "amode": "axial"}])
            prm = {"g1": _P(1.98, 0.03), "g2": _P(1.94, 0.04), "lwG": _P(lw, 1.5 * lw), "gs1": _P(0.003, 0.003),
                   "gs2": _P(0.003, 0.003), "n1.A1": _P(200, 80), "n1.A2": _P(520, 120)}
            out.append((f"vanadyl: axial g and {nuc} hyperfine", "metal", _one(comp, prm)))
        elif el == "Mn":
            if ch["width"] < 30:
                continue
            # the six allowed lines of Mn(II) (the -1/2 <-> +1/2 transitions), simulated as an effective S = 1/2
            comp = _component("solution", nuclei=[{"iso": nuc, "count": 1, "amode": "iso"}], lw="voigt")
            prm = {"g1": _P(ch["g_centre"], 0.01), "lwG": _P(lw, 1.5 * lw), "lwL": _P(0.3 * lw, 1.5 * lw),
                   "n1.A1": _P(260, 60)}
            out.append((f"Mn(II): six {nuc} lines (effective S = 1/2)", "metal", _one(comp, prm)))
        else:
            if ch["width"] < 10:
                continue
            a = _A_METAL.get(el, [100, 300])
            # the outer lines are at most the width of the signal apart: (2I) A_par < width
            apar = min(max(a), 0.8 * ch["width"] * 2.0 * MHZ_PER_MT / max(2 * I, 1))
            comp = _component("powder", gmode="axial", strain=True, nuclei=[{"iso": nuc, "count": 1, "amode": "axial"}])
            prm = {"g1": _P(gperp, 0.08), "g2": _P(g[0], 0.15), "lwG": _P(lw, 1.5 * lw), "gs1": _P(0.005, 0.005),
                   "gs2": _P(0.005, 0.005), "n1.A1": _P(0.3 * apar, 0.3 * apar), "n1.A2": _P(apar, 0.8 * apar)}
            out.append((f"metal centre: axial g and {nuc} hyperfine", "metal", _one(comp, prm)))
    return out


def _highspin_families(ch):
    """High-spin Fe(III) (S = 5/2) with large zero-field splitting: rhombic (g ≈ 4.3) and axial (g ≈ 6 and 2)."""
    out = []
    if ch["g_hi"] < 3.5:
        return out
    lw = max(ch["lw"], 2.0)
    base = {"g1": _P(2.0, 0.02), "lwG": _P(lw, 1.5 * lw), "D": _P(1.0, 0.5, fit=False)}
    out.append(("high-spin Fe(III), rhombic (g ≈ 4.3)", "highspin",
                _one(_component("powder", S="2.5", gmode="iso", zfs=True), dict(base, E=_P(0.29, 0.045)))))
    if ch["g_hi"] > 5.0:
        out.append(("high-spin Fe(III), axial (g ≈ 6 and 2)", "highspin",
                    _one(_component("powder", S="2.5", gmode="iso", zfs=True), dict(base, E=_P(0.02, 0.02)))))
    return out


def _nitroxide_family(ch, light, hint=None):
    """A nitroxide (or other 14N/15N radical) in slow motion: chili with rhombic g, axial A and the correlation time."""
    if not (1.5 < ch["width"] < 14.0 and 1.99 < ch["g_centre"] < 2.02):
        return []
    nuc = "15N" if "15N" in light else "14N"
    if nuc not in light:
        return []
    scale = 1.4 if nuc == "15N" else 1.0
    dg = 0.0
    if hint:                                   # isotropic g and coupling from the radical search
        giso, aiso = hint
        dg = giso - (2.0088 + 2.0061 + 2.0027) / 3
        if aiso:
            scale = aiso / ((17 + 17 + 95) / 3)
    lw = min(max(ch["lw"], 0.02), 0.3)
    comp = _component("slow", gmode="rhombic", nuclei=[{"iso": nuc, "count": 1, "amode": "axial"}])
    prm = {"g1": _P(2.0088 + dg, 0.002), "g2": _P(2.0061 + dg, 0.002), "g3": _P(2.0027 + dg, 0.002),
           "lwG": _P(lw, 1.5 * lw), "n1.A1": _P(17 * scale, 12 * scale), "n1.A2": _P(95 * scale, 25 * scale),
           "logtc": _P(-8.5, 1.8)}
    return [(f"{nuc} radical (nitroxide) in slow or intermediate motion", "slow", _one(comp, prm))]


def _shifted_fit(y, data, keep, max_shift):
    """The best match of a simulated spectrum y to the data when y may be moved along the field axis by up to max_shift
    points (a change of g) and scaled: (rmsd, shift in points). Cross-correlation by FFT: for a scale chosen by least
    squares, rss = |d|^2 - (d . y_s)^2 / |y_s|^2, with |y_s| taken as |y| (the shifted part is small)."""
    d = np.where(keep, data, 0.0)
    n = d.size
    m = 1 << int(math.ceil(math.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(d, m) * np.conj(np.fft.rfft(y, m)), m)
    shifts = np.r_[0:max_shift + 1, -max_shift:0]
    vals = cc[shifts % m]
    j = int(np.argmax(vals))
    yy = float(np.dot(y, y)) or 1.0
    rss = float(np.dot(d, d)) - max(vals[j], 0.0) ** 2 / yy
    return math.sqrt(max(rss, 0.0) / max(int(keep.sum()), 1)), int(shifts[j])


def _radical_search(ch, exp, fit, light, prefix="radical"):
    """A radical in solution (garlic): sets of equivalent nuclei are added one at a time. For each nucleus asked for and
    each number of equivalent nuclei, couplings on a logarithmic grid (from a fraction of the line width up to what the
    width of the signal allows) are simulated; the best few are refined (Nelder-Mead) with everything found before, and
    the best set is kept if it lowers the BIC by more than 10. Up to five sets."""
    x = ch["x"]
    data = _proc["y"]
    keep = ~_in_ranges(x, fit.get("exclude") or [])
    order = int(_num(fit.get("baseline"), -1))
    e = _experiment(exp, x)
    lw = ch["lw"]
    g0 = ch["g_centre"]
    mhz = g0 * MHZ_PER_MT                                 # MHz per mT at this g
    dx = float(x[1] - x[0])
    max_shift = int(max(3, 0.25 * ch["width"] / dx))
    model = _one(_component("solution", lw="gauss"), {"g1": _P(g0, max(0.002, 0.5 * ch["width"] / ch["centre"] * g0)),
                                                       "lwG": _P(lw, 1.5 * lw)})
    best = _quick(model, exp, fit, f"{prefix}: one line")
    def children(best):
        """The parent model with one more set of equivalent nuclei: the best few sets, each refined."""
        v = _values(best[2])
        cur = best[2]["components"][0]["nuclei"]
        # resolved structure is scanned with the narrow width of single lines; the fit widens them again if needed
        v["c1.lwG"] = min(float(v.get("c1.lwG", lw)), lw) if "c1.lwG" in v else lw
        trials = []
        for nuc in light:
            I = _spin_of(nuc)
            nmax = 12 if nuc == "1H" else (6 if I == 0.5 else 4)
            for cnt in range(1, nmax + 1):
                amin = max(0.25 * lw * mhz, 0.15)
                amax = 1.1 * ch["width"] * mhz / (2 * I * cnt)
                if amax <= amin:
                    continue
                nuclei = cur + [{"iso": nuc, "count": cnt, "amode": "iso"}]
                m = {"components": [dict(best[2]["components"][0], nuclei=nuclei)], "params": dict(best[2]["params"])}
                spread = 2 * I * cnt                       # outermost line of this set: spread/2 * A from the centre
                key = f"c1.n{len(nuclei)}.A1"

                def score(A, extra):
                    vv = dict(v)
                    vv[key] = float(A)
                    if extra > 0:                         # broadened lines: a smooth landscape for the coarse grid
                        vv["c1.lwG"] = math.hypot(vv["c1.lwG"], extra)
                    try:
                        _, y = garlic(_systems(m, vv)[0], e, GARLIC_OPT)
                    except Exception:
                        return None
                    TOTAL[0] += 1
                    return _shifted_fit(np.asarray(y, float).ravel(), data, keep, max_shift)

                # coarse: 8 % steps, each simulation broadened by the error a half step makes in the outer lines
                coarse = []
                for A in np.geomspace(amin, amax, max(3, int(math.ceil(math.log(amax / amin) / math.log(1.08))) + 1)):
                    r = score(A, 0.04 * A * spread / 2 / mhz)
                    if r:
                        coarse.append((r[0], float(A)))
                coarse.sort()
                # fine: around the best three, steps that move the outer lines by a third of a line width
                best_t = None
                for _, A0 in coarse[:3]:
                    step = max(lw * mhz / 3 / max(spread / 2, 0.5), 1e-3)
                    lo_, hi_ = A0 / 1.09, A0 * 1.09
                    k = int(min(40, max(3, (hi_ - lo_) / step)))
                    for A in np.linspace(lo_, hi_, k):
                        r = score(A, 0.0)
                        if r and (best_t is None or r[0] < best_t[0]):
                            best_t = (r[0], float(A), r[1])
                if best_t:
                    trials.append((best_t[0], nuc, cnt, best_t[1], best_t[2]))
        if not trials:
            return []
        trials.sort()
        cands = []
        for r, nuc, cnt, A, sh in trials[:4]:
            nuclei = cur + [{"iso": nuc, "count": cnt, "amode": "iso"}]
            m = {"components": [dict(best[2]["components"][0], nuclei=nuclei)],
                 "params": json.loads(json.dumps(best[2]["params"]))}
            j = len(nuclei)
            m["params"][f"c1.n{j}.A1"] = _P(A, 0.3 * A)
            # the shift that matched best moves the centre: B -> B + shift, g -> g B / (B + shift)
            gv = m["params"]["c1.g1"]["value"]
            bc = G_FACTOR * ch["freq"] / gv
            m["params"]["c1.g1"]["value"] = G_FACTOR * ch["freq"] / (bc + sh * dx)
            if "c1.lwG" in m["params"]:
                m["params"]["c1.lwG"]["value"] = v["c1.lwG"]
            for q in range(1, j):
                a = m["params"][f"c1.n{q}.A1"]
                a["vary"] = max(0.15 * abs(a["value"]), 0.1)
            m["params"]["c1.g1"]["vary"] = 0.0015
            text = " + ".join(f"{nu['count']} × {nu['iso']}" if nu["count"] > 1 else nu["iso"] for nu in nuclei)
            cands.append(_quick(m, exp, fit, f"{prefix}: {text}", iters=30 + 12 * (j + 2)) + (text,))
        return cands

    # beam search: the two best models of each size are extended, so that one set that stands in for two (9 x 1H at
    # 9 MHz for 2 x 1H at 18 MHz and 1H at 9 MHz) does not end the search. A further set must lower the BIC and the
    # rmsd by 3 % at least: where the model misses something systematic (line widths that differ from line to line, a
    # second species) the BIC alone keeps adding tiny couplings.
    beams, overall = [best], best
    for step in range(5):
        kids = []
        for parent in beams:
            if parent[1] < 1.15 * ch["noise"]:
                continue                                   # the residual is noise already
            kids += [c[:3] for c in children(parent) if c[0] < parent[0] - 10 and c[1] < 0.97 * parent[1]]
        if not kids:
            break
        kids.sort(key=lambda t: t[0])
        beams = kids[:2]
        if beams[0][0] < overall[0]:
            overall = beams[0]
    best = overall
    # the line shape: Gaussian, Lorentzian or both
    shapes = [best]
    for shape in ("lorentz", "voigt"):
        m = json.loads(json.dumps(best[2]))
        m["components"][0]["lw"] = shape
        lwv = m["params"]["c1.lwG"]["value"]
        if shape == "lorentz":
            m["params"]["c1.lwL"] = _P(lwv, 1.5 * lwv)
            del m["params"]["c1.lwG"]
        else:
            m["params"]["c1.lwG"] = _P(0.7 * lwv, lwv)
            m["params"]["c1.lwL"] = _P(0.4 * lwv, lwv)
        shapes.append(_quick(m, exp, fit, f"{prefix}: {shape} lines", iters=60))
    return min(shapes, key=lambda t: t[0])


def _describe(model):
    parts = []
    for c in model["components"]:
        nuc = " + ".join(f"{nu['count']} × {nu['iso']}" if int(nu.get("count", 1)) > 1 else nu["iso"]
                         for nu in _nuclei(c) if nu.get("iso"))
        what = {"powder": "pepper", "solution": "garlic", "slow": "chili"}[_regime(c)]
        sym = "" if _regime(c) == "solution" else f", g {_gm(c)}"
        parts.append(f"S = {c.get('S', 0.5)}{sym}" + (f", {nuc}" if nuc else "") + f" ({what})")
    return "; ".join(parts)


def _model_search(exp, fit):
    """Try the families of models that suit the spectrum; returns (best model, ranking, notes)."""
    ch = _characterise(exp, fit)
    light, metals, bad = _split_nuclei(fit.get("nuclei") or DEFAULT_SEARCH_NUCLEI)
    notes = []
    if bad:
        notes.append("not nuclei with a spin, left out: " + ", ".join(bad))
    tried = []

    budget = float(_num(fit.get("searchTime"), 240) or 240)

    def run(label, family, model, method="simplex", iters=None, target="fcn"):
        if tried and time.time() - START[0] > budget:
            notes.append(f"{label}: not tried (the search had used its {budget:.0f} s)")
            return
        t0, n0 = time.time(), TOTAL[0]
        try:
            res = _quick(model, exp, fit, label, method=method, iters=iters, target=target)
        except Exception as error:
            notes.append(f"{label}: {str(error)[:120]}")
            return
        if DEBUG:
            print(f"  [{time.time() - t0:6.1f} s, {TOTAL[0] - n0} sims] rmsd {res[1]:.4g}  {label}", file=sys.stderr)
        tried.append({"label": label, "family": family, "bic": res[0], "rmsd": res[1], "model": res[2]})

    for label, family, model in _line_families(ch):
        run(label, family, model)
    hint = None
    if light and ch["width"] < 30 and 1.9 < ch["g_centre"] < 2.2:
        try:
            res = _radical_search(ch, exp, fit, light)
            v = _values(res[2])
            hint = (v["c1.g1"], v.get("c1.n1.A1"))
            tried.append({"label": "radical in solution: " + (_describe(res[2])), "family": "radical", "bic": res[0],
                          "rmsd": res[1], "model": res[2]})
        except Exception as error:
            notes.append(f"radical search: {str(error)[:120]}")
    for label, family, model in _nitroxide_family(ch, light, hint):
        # the correlation time: start from the best of a few, from fast to slow motion
        x, data = ch["x"], _proc["y"]
        keep = ~_in_ranges(x, fit.get("exclude") or [])
        order = int(_num(fit.get("baseline"), -1))
        starts = []
        for ltc in (-10.5, -9.5, -8.5, -7.5):
            v = _values(model)
            v["c1.logtc"] = ltc
            try:
                y = _simulate_components(model, v, exp, x, "search")
            except Exception:
                continue
            TOTAL[0] += 1
            w, base = _combine(y, data, keep, order)
            starts.append((float(np.sqrt(np.mean((data - w[0] * y[0] - base)[keep] ** 2))), ltc))
        if starts:
            model["params"]["c1.logtc"]["value"] = min(starts)[1]
        run(label, family, model, iters=120)
    for label, family, model in _metal_families(ch, metals):
        run(label, family, model, method="global", iters=14, target="int")
    for label, family, model in _highspin_families(ch):
        run(label, family, model, iters=80)
    if not tried:
        raise ValueError("no model could be fitted: " + "; ".join(notes))
    tried.sort(key=lambda t: t["bic"])
    best = tried[0]
    # two components: the best with each of the next best of another kind or another g
    if fit.get("twoComponents", True) and best["rmsd"] > 1.3 * ch["noise"]:
        others = [t for t in tried[1:] if t["family"] != best["family"] or t["family"] == "line"][:3]
        for t in others:
            pair = _merge([best["model"], t["model"]])
            label = f"two components: {best['label']} + {t['label']}"
            run(label, "pair", pair, iters=40 + 10 * len(_free(pair, fit)))
        tried.sort(key=lambda t: t["bic"])
        best = tried[0]
    return best, tried, notes, ch


def _is_default_model(model):
    """The spin system the page starts with (one S = 1/2 component, no nuclei, strains or zero-field splitting)."""
    if len(model["components"]) != 1:
        return False
    c = model["components"][0]
    return (float(c.get("S", 0.5)) == 0.5 and not [n for n in c.get("nuclei") or [] if n.get("iso")]
            and not c.get("strain") and not c.get("hstrain") and not c.get("zfs") and _regime(c) == "powder")


def cmd_autofit(p):
    """The automatic fit, built from torchspin's esfit.
    0. Model search (when asked, or when the spin system is still the page's default): families of models are fitted
       briefly and ranked by the Bayesian information criterion (see _model_search); the best becomes the model.
    1. g symmetry: components with g 'detect' are fitted quickly as isotropic, axial and rhombic, and the symmetry with
       the lowest Bayesian information criterion is kept.
    2. Global search: esfit 'global' (particle swarm, then Nelder-Mead) within the ± ranges, on the integral of the
       residuals (target 'int', which smooths the many narrow minima of derivative spectra, as torchspin advises).
    3. Ranges: a parameter that ends at the edge of its range gets a range twice as wide and the search is repeated
       from there (up to twice).
    4. Refinement: esfit 'trf' (trust-region least squares) on the spectrum itself (target 'fcn') with the exact
       simulations, which also gives the uncertainties.
    The component weights, overall scale and any fitted baseline are solved by least squares at every step."""
    model, exp, fit = json.loads(json.dumps(p["model"])), p["exp"], p.get("fit") or {}
    TOTAL[0] = 0
    START[0] = time.time()
    TRACE.clear()
    LAST_POST[0] = 0.0
    if _proc is None:
        raise ValueError("open a spectrum to fit")
    budget = int(_num(fit.get("maxIter"), 0) or 0)
    symmetry = {}
    found = None
    search = fit.get("search", "auto")
    if search == "on" or (search == "auto" and _is_default_model(model)):
        best, tried, notes, ch = _model_search(exp, fit)
        model = best["model"]
        top = tried[0]["bic"]
        found = {"model": _describe(model), "label": best["label"], "notes": notes,
                 "tried": [{"label": t["label"], "rmsd": t["rmsd"], "dbic": t["bic"] - top} for t in tried[:12]],
                 "noise": ch["noise"]}
    # 1. g symmetry
    autos = [k for k, c in enumerate(model["components"]) if _gm(c) == "auto"]
    if autos and fit.get("detect", True):
        for k in autos[:2]:
            best = None
            for sym in ("iso", "axial", "rhombic"):
                m = _with_symmetry(model, k, sym, _values(model))
                free = _free(m, fit)
                if not free:
                    continue
                prob = _Problem(m, exp, fit, free, "search", f"g symmetry of component {k + 1}: trying {sym}")
                lb, ub = _bounds(m, free)
                p0 = np.array([float(m["params"][q]["value"]) for q in free])
                r = _run_esfit(prob, "simplex", lb, ub, p0, fit, max_iter=40 + 15 * len(free), target="fcn",
                               uncert=False)
                v = prob.values(r.pfit)
                n = int(prob.keep.sum())
                score = _bic(float(r.rmsd) ** 2 * n, n, len(free))
                if best is None or score < best[0] - 2.0:      # a simpler symmetry wins ties
                    best = (score, sym, m, v)
            if best:
                _, sym, m, v = best
                for q in _ids(m):
                    m["params"][q]["value"] = float(v.get(q, m["params"][q]["value"]))
                model = m
                symmetry[f"c{k + 1}"] = sym
    for k, c in enumerate(model["components"]):
        if _gm(c) == "auto":
            model = _with_symmetry(model, k, "rhombic", _values(model))
    # 2. and 3. global search, widening ranges that were hit
    free = _free(model, fit)
    if not free:
        raise ValueError("no parameter to fit: untick fix (with a range above zero) for at least one")
    widened = []
    use_global = fit.get("global", True) and not found
    for round_ in range(3):
        if found:
            break                            # the model search has fitted the model already
        lb, ub = _bounds(model, free)
        p0 = np.array([float(model["params"][k]["value"]) for k in free])
        prob = _Problem(model, exp, fit, free, "search",
                        "global search" + (f" (ranges widened, round {round_ + 1})" if round_ else ""))
        if use_global:
            iters = budget or int(min(60, 16 + 4 * len(free)))
            r = _run_esfit(prob, "global", lb, ub, p0, fit, max_iter=iters, target="int", uncert=False)
        else:
            r = _run_esfit(prob, "simplex", lb, ub, p0, fit, max_iter=budget or 300, target="fcn", uncert=False)
        pf = np.asarray(r.pfit, float)
        for k, x in zip(free, pf):
            model["params"][k]["value"] = float(x)
        hit = [k for k, h in zip(free, _at_bound(pf, lb, ub)) if h]
        # a coupling or width that went to zero is not resolved: nothing to widen below zero
        hit = [k for k in hit if not ((POSITIVE.search(k) or COUPLING.search(k)) and model["params"][k]["value"] <= 1e-9)]
        if not fit.get("widen", True) or not hit or round_ == 2:
            break
        for k in hit:
            model["params"][k]["vary"] = 2.0 * float(model["params"][k]["vary"])
            if k not in widened:
                widened.append(k)
    if found:
        # ranges around the values found, for the refinement and for a later fit
        for k in free:
            q = model["params"][k]
            q["vary"] = max(float(q["vary"]), 0.25 * abs(float(q["value"])) if not re.search(r"\.g\d$", k) else 0.005)
    # 4. refinement with the exact solver
    prob = _Problem(model, exp, fit, free, "final", "refining (trust-region least squares, exact simulations)")
    lb, ub = _bounds(model, free)
    p0 = np.clip(np.array([float(model["params"][k]["value"]) for k in free]), lb, ub)
    # after a model search the values are close already: a short refinement (and the uncertainties) is enough
    iters = 20 if found else max(60, 12 * len(free))
    r = _run_esfit(prob, "trf", lb, ub, p0, fit, max_iter=iters, target="fcn", uncert=True)
    out = _result(model, exp, fit, free, r, prob, {"symmetry": symmetry, "widened": widened, "found": found,
                                                   "ranges": {k: list(map(float, b)) for k, b in
                                                              zip(free, zip(*_bounds(model, free)))}})
    out["model"] = model
    return out


# ---------------------------------------------------------------- report and scripts
def _fmt(v, digits=6):
    if v is None or not math.isfinite(v):
        return "n/a"
    return f"{v:.{digits}g}"


def _report(model, exp, fit, r):
    lines = ["CW EPR fit (torchspin " + TORCHSPIN_VERSION + ": pepper, garlic, chili and esfit, run in the browser)", ""]
    lines.append(f"Microwave frequency {_fmt(_num(exp.get('mwFreq')), 8)} GHz; harmonic {exp.get('harmonic', 1)}"
                 + (f"; modulation {_fmt(_num(exp.get('modAmp')), 4)} mT" if _num(exp.get("modAmp")) else "")
                 + (f"; {_fmt(_num(exp.get('temperature')), 4)} K" if _num(exp.get("temperature")) else ""))
    lines.append(f"Method: {r.get('method')}; {r.get('nSims')} simulations in {_fmt(r.get('elapsed'), 3)} s; "
                 f"rmsd {_fmt(r.get('rmsd'), 5)}; R² {_fmt(r.get('r_squared'), 6)}")
    if r.get("symmetry"):
        lines.append("g symmetry: " + ", ".join(f"{k} {v}" for k, v in r["symmetry"].items()))
    if r.get("widened"):
        lines.append("Ranges widened: " + ", ".join(r["widened"]))
    if r.get("found"):
        f = r["found"]
        lines.append(f"Model search: {f['label']} chosen ({f['model']}). Ranked by BIC (rmsd; ΔBIC from the best):")
        for t in f["tried"]:
            lines.append(f"  {t['label']}: rmsd {_fmt(t['rmsd'], 4)}; ΔBIC {t['dbic']:.1f}")
        for note in f.get("notes") or []:
            lines.append("  note: " + note)
    lines.append("")
    w = [float(q) for q in np.ravel(r["weights"])] if r.get("weights") is not None else []
    tot = sum(w) or 1.0
    for i, c in enumerate(model["components"]):
        pre = f"c{i + 1}."
        what = {"powder": "pepper", "solution": "garlic, isotropic in solution", "slow": "chili, slow motion"}[_regime(c)]
        lines.append(f"Component {i + 1} ({what}): S = {c.get('S', 0.5)}, g {_gm(c)}"
                     + (f", weight {100 * w[i] / tot:.1f} %" if i < len(w) and len(w) > 1 else ""))
        for k in _ids(model):
            if not k.startswith(pre):
                continue
            val = r["allValues"].get(k)
            t = r["table"].get(k)
            s = f"  {k[len(pre):]:<10s} {_fmt(val, 7):>12s}"
            if t:
                s += f" ± {_fmt(t['std'], 2)}" + ("   (at the edge of its range)" if t["at_bound"] else "")
            else:
                s += "   (fixed)"
            lines.append(s)
    lines += ["", "Simulated with torchspin (A. H. Follmer, arXiv:2610.18924, 2026), the PyTorch port of EasySpin",
              "(S. Stoll and A. Schweiger, J. Magn. Reson. 178 (2006) 42-55)."]
    return "\n".join(lines)


def _sys_kwargs(s):
    """The fields of a SpinSystem worth writing into a script."""
    out = {"S": [float(x) for x in s.S]}
    for name in ("g", "Nucs", "n", "A", "lw", "lwpp", "gStrain", "HStrain", "AStrain", "D"):
        val = getattr(s, name, None)
        if val is None or (isinstance(val, (list, tuple)) and not len(val)):
            continue
        a = np.asarray(val, dtype=object if name == "Nucs" else float)
        out[name] = a.tolist()
    if getattr(s, "AStrain", None) is not None and float(getattr(s, "gAStrainCorr", 1.0)) != 1.0:
        out["gAStrainCorr"] = float(s.gAStrainCorr)
    tc = getattr(s, "tcorr", None)
    if tc is not None and np.size(tc) and float(np.ravel(np.asarray(tc, float))[0]) > 0:
        out["tcorr"] = float(np.ravel(np.asarray(tc, float))[0])
    return out


def _pyval(v):
    if isinstance(v, float):
        return repr(float(f"{v:.8g}"))
    if isinstance(v, list):
        return "[" + ", ".join(_pyval(x) for x in v) + "]"
    if isinstance(v, str):
        return repr(v)
    return repr(v)


def _mval(v):
    if isinstance(v, (int, float)):
        return f"{v:.8g}"
    if isinstance(v, list):
        if v and isinstance(v[0], list):
            return "[" + "; ".join(" ".join(_mval(x) for x in row) for row in v) + "]"
        if v and isinstance(v[0], str):
            return "'" + ",".join(v) + "'"
        return "[" + " ".join(_mval(x) for x in v) + "]"
    return f"'{v}'"


def _scripts(model, exp, fit, names, curves):
    v = _values(model)
    systems = _systems(model, v)
    x = _axis(exp)
    w = [float(q) for q in np.ravel(curves["weights"])] if curves.get("weights") is not None else [1.0] * len(systems)
    free = _free(model, fit)
    lb, ub = _bounds(model, free) if free else (np.array([]), np.array([]))
    e = {"mwFreq": float(exp["mwFreq"]), "Range": [float(x[0]), float(x[-1])], "nPoints": int(x.size),
         "Harmonic": int(exp.get("harmonic", 1))}
    if _num(exp.get("modAmp")) and e["Harmonic"] > 0:
        e["ModAmp"] = float(exp["modAmp"])
    if _num(exp.get("temperature")):
        e["Temperature"] = float(exp["temperature"])
    # ---- torchspin (Python): the model, the spectrum, esfit and the interactive panel, in one script
    import inspect
    helpers = "\n\n".join(inspect.getsource(f) for f in (_regime, _gm, _am, _nuclei, _astrain_nucleus,
                                                                 _expand, _systems, _design, _combine))
    py = ["# CW EPR simulation and fit with torchspin (https://github.com/follmerlab/torchspin), written by the CW EPR tool",
          "# of the website: the same model, spectrum and fit, run with PyTorch. pip install \"torchspin[gui]\"",
          "# Cite: A. H. Follmer, arXiv:2610.18924 (2026); S. Stoll and A. Schweiger, J. Magn. Reson. 178 (2006) 42-55.",
          "import json", "import numpy as np", "from scipy.optimize import lsq_linear  # noqa: F401 (used by _combine)",
          "from torchspin import SpinSystem, Experiment, Options, pepper, esfit, FitOptions",
          "from torchspin.garlic import garlic", "from torchspin.chili import chili", "",
          "CM1_TO_MHZ = 29979.2458", "_NG = {'iso': 1, 'axial': 2, 'rhombic': 3, 'auto': 3}",
          "MODEL = json.loads(" + repr(json.dumps(model)) + ")",
          "NAMES = " + _pyval([n or f"component {i + 1}" for i, n in enumerate(list(names) + [""] * len(systems))][:len(systems)]),
          "FREE = " + _pyval(free), "P0 = np.array(" + _pyval([float(v[k]) for k in free]) + ")",
          "LB = np.array(" + _pyval([float(a) for a in lb]) + ")",
          "UB = np.array(" + _pyval([float(a) for a in ub]) + ")",
          f"BASELINE = {int(_num(fit.get('baseline'), -1))}  # order of the polynomial fitted with the weights (-1: none)", "",
          helpers, "",
          "exp = Experiment(" + ", ".join(f"{k}={_pyval(val)}" for k, val in e.items()) + ")",
          "opt = Options(GridSize=[31, 4], Verbosity=0)",
          "B = np.linspace(exp.Range[0], exp.Range[1], exp.nPoints)", ""]
    if _proc is not None and _proc["x"].size == x.size:
        py += ["# the baseline-corrected spectrum from the page (mT)",
               "data = np.array(" + _pyval([float(f"{q:.7g}") for q in _proc["y"]]) + ")", ""]
    else:
        py += ["data = None  # load a spectrum on the axis B, e.g. with torchspin.eprload (Bruker fields are in G)", ""]
    py += ["def simulate(c, s):",
           "    # each component with its torchspin simulator: pepper (powder), garlic (solution), chili (slow motion)",
           "    r = _regime(c)",
           "    y = garlic(s, exp, Options(AccumMethod='linear'))[1] if r == 'solution' else chili(s, exp)[1] if r == 'slow' else pepper(s, exp, opt)[1]",
           "    return np.asarray(y, float).ravel()", "",
           "def components(v):",
           "    return [simulate(c, s) for c, s in zip(MODEL['components'], _systems(MODEL, v))]", "",
           "def model(p):",
           "    v = {k: float(q['value']) for k, q in MODEL['params'].items()}",
           "    v.update(zip(FREE, map(float, p)))",
           "    comps = components(v)",
           "    w, base = _combine(comps, data, np.ones(data.size, bool), BASELINE)",
           "    return sum(wk * ck for wk, ck in zip(w, comps)) + base", "",
           "if __name__ == '__main__':",
           "    result = esfit(data, model, p0=P0, lb=LB, ub=UB, options=FitOptions(method='global', progress='text'))",
           "    print(dict(zip(FREE, result.pfit)), 'rmsd', result.rmsd)",
           "    # Interactive panel in JupyterLab (%matplotlib widget):",
           "    # from torchspin.fitgui import FitSession, FitPanel",
           "    # FitPanel(FitSession(data, model, p0=P0, lb=LB, ub=UB, names=FREE), x=B).show()"]
    # ---- EasySpin (MATLAB)
    mm = ["% CW EPR simulation with EasySpin (https://easyspin.org), written by the CW EPR tool of the website.",
          "% Cite: S. Stoll and A. Schweiger, J. Magn. Reson. 178 (2006) 42-55; A. H. Follmer, arXiv:2610.18924 (2026).",
          "clear Exp Opt"]
    for k, val in e.items():
        mm.append(f"Exp.{k} = {_mval(val)};")
    mm.append("Opt.GridSize = [31 4];")
    for i, s in enumerate(systems):
        kw = _sys_kwargs(s)
        mm.append(f"Sys{i + 1} = struct();")
        for k, val in kw.items():
            if k == "S":
                val = val[0]
            if k in ("g", "A") and isinstance(val, list) and len(val) == 1 and isinstance(val[0], list):
                val = val[0] if k == "g" else val
            if k == "D" and isinstance(val, list) and val and isinstance(val[0], list):
                val = val[0]
            mm.append(f"Sys{i + 1}.{k} = {_mval(val)};")
        if len(systems) > 1:
            tot = sum(w) or 1.0
            mm.append(f"Sys{i + 1}.weight = {w[i] / tot:.6g};")
    fn = {"powder": "pepper", "solution": "garlic", "slow": "chili"}
    regimes = [_regime(c) for c in model["components"]]
    if len(set(regimes)) == 1:
        mm.append(f"[B, spc] = {fn[regimes[0]]}(" + "{" + ", ".join(f"Sys{i + 1}" for i in range(len(systems)))
                  + "}, Exp" + (", Opt" if regimes[0] == "powder" else "") + ");")
    else:
        mm.append("spc = 0;")
        for i, r_ in enumerate(regimes):
            mm.append(f"[B, y] = {fn[r_]}(Sys{i + 1}, Exp" + (", Opt" if r_ == "powder" else "") + "); spc = spc + y;")
    mm.append("plot(B, spc); xlabel('magnetic field (mT)');")
    return {"torchspin": "\n".join(py) + "\n", "matlab": "\n".join(mm) + "\n"}


COMMANDS = {"load": cmd_load, "process": cmd_process, "simulate": cmd_simulate, "guess": cmd_guess, "fit": cmd_fit,
            "autofit": cmd_autofit, "nuclei": cmd_nuclei}
