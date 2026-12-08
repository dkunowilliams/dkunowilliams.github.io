"""eprweb - the bridge between the CW EPR fitting page and EasySpyn (easyspyn, EasySpin's simulators in Python).

It runs inside Pyodide (in a web worker; public/js/eprfit-worker.js). The page sends one JSON string per command and gets
one JSON string back; while a fit runs, progress is sent with POST (set by the worker). The spectra are simulated by
easyspyn.pepper and fitted by easyspyn.esfit, the Python ports of EasySpin's pepper and esfit; files are read with
easyspyn.eprload (Bruker BES3T .DSC/.DTA and ESP .par/.spc) or the text reader below, and the baseline is
easyspyn.basecorr (EasySpin's basecorr) fitted on the regions outside the signal.

Units follow EasySpin: fields in mT, frequencies in GHz, hyperfine couplings in MHz. Zero-field splittings D and E are
given in cm^-1 on the page and converted to MHz here.

Commands (handle(cmd, payload_json) -> reply_json, {"ok": true, "result": ...} or {"ok": false, "error": ...}):
  load      {files: [names in DATA_DIR], unit}             read a spectrum
  process   {order, signal: [[lo, hi], ...], crop: [lo, hi] | null, mode}
                                                          baseline correction and cropping of the loaded spectrum
  simulate  {model, exp}                                  the model's spectrum (scaled to the data when there is data)
  guess     {}                                            g values and line width estimated from the spectrum (S = 1/2)
  fit       {model, exp, fit}                             esfit; progress frames while it runs
  autofit   {model, exp, fit}                             the automatic fit (below); progress frames while it runs
  nuclei    {formula} | {center, sites}                   nuclei to fit, from a formula or a coordination sphere
"""
import json
import math
import os
import re
import time

os.environ.setdefault("EASYSPYN_NUMBA", "0")  # no numba in the browser: easyspyn uses its NumPy kernels

import numpy as np

import easyspyn as es

POST = None                      # set by the worker: callable(dict) that sends a message to the page
DATA_DIR = "/home/pyodide/eprdata"
CM1_TO_MHZ = 29979.2458          # 1 cm^-1 in MHz
G_FACTOR = 71.44773              # g = G_FACTOR * nu(GHz) / B(mT)   (h / mu_B in mT/GHz)
NUCLEI = ["1H", "2H", "13C", "14N", "15N", "17O", "19F", "27Al", "29Si", "31P", "33S", "35Cl", "51V", "53Cr", "55Mn",
          "57Fe", "59Co", "61Ni", "63Cu", "65Cu", "67Zn", "77Se", "95Mo", "97Mo", "99Ru", "101Ru", "103Rh", "105Pd",
          "107Ag", "109Ag", "183W", "187Re", "189Os", "193Ir", "195Pt", "197Au", "199Hg"]

# ---------------------------------------------------------------- a faster line sum for strained spectra
# With strains (gStrain, AStrain, HStrain) every line of every orientation has its own width, and pepper adds them one
# by one (EasySpin's lisum1i): about 10^5 Gaussians, seconds per spectrum without numba (as in the browser). Here the
# lines are binned by width (log spacing 8 %, each line split linearly between two bins) and by position (split
# between two points); each bin is convolved once with its pixel-integrated Gaussian, all in one FFT. The result
# matches lisum1i to about 1e-4 of the spectrum, 3 to 20 times faster. Lines narrower than 3 points, and any template
# other than pepper's Gaussian, go to the original.
_LISUM_ORIG = None


def _lisum1i_binned(T, PosT, WidT, Pos, Amp, Wid, x, ratio=1.08):
    if not (abs(PosT - 5e4) < 1 and abs(WidT - 2e4) < 1):
        return _LISUM_ORIG(T, PosT, WidT, Pos, Amp, Wid, x)
    x = np.asarray(x, float)
    Pos, Amp, Wid = (np.asarray(v, float).ravel() for v in (Pos, Amp, Wid))
    nx = x.size
    dx = x[1] - x[0]
    ok = np.isfinite(Pos) & np.isfinite(Amp) & np.isfinite(Wid) & (Amp != 0)
    w = np.maximum(np.where(Wid < 0, 0.0, Wid), dx / 100)
    narrow = ok & (w < 3 * dx)
    y = np.zeros(nx)
    if narrow.any():
        y += _LISUM_ORIG(T, PosT, WidT, Pos[narrow], Amp[narrow], w[narrow], x)
    wide = ok & ~narrow
    if not wide.any():
        return y
    p, a, w = Pos[wide], Amp[wide], w[wide]
    pad = int(np.ceil(2.6 * w.max() / dx)) + 2        # the template reaches 2.5 FWHM either side
    u = (p - x[0]) / dx + pad
    npad = nx + 2 * pad
    inside = (u >= 0) & (u < npad - 1)
    a, w, u = a[inside], w[inside], u[inside]
    if u.size == 0:
        return y
    i0 = np.floor(u).astype(np.intp)
    f = u - i0
    lr = math.log(ratio)
    lw0 = float(np.log(w.min()))
    t = (np.log(w) - lw0) / lr
    b0 = np.floor(t).astype(np.intp)
    g = t - b0
    nb = int(b0.max()) + 2
    H = np.zeros(nb * npad)
    for db, wb in ((0, 1 - g), (1, g)):
        for di, wi in ((0, 1 - f), (1, f)):
            H += np.bincount((b0 + db) * npad + i0 + di, weights=a * wb * wi, minlength=nb * npad)
    H = H.reshape(nb, npad)
    widths = np.exp(lw0 + lr * np.arange(nb))
    used = np.nonzero(H.any(axis=1))[0]
    L = 1 << int(math.ceil(math.log2(npad + pad + 1)))
    # the kernels' transforms: a Gaussian (FWHM of the bin) times the sinc of the pixel integration; the linear split
    # between two points adds a variance of about 1/6 point^2, taken off the Gaussian
    om = 2 * np.pi * np.fft.rfftfreq(L)
    sig2 = np.maximum((widths[used] / dx) ** 2 / (8 * math.log(2)) - 1 / 6, 0.09)
    Kf = np.exp(-0.5 * sig2[:, None] * om[None, :] ** 2) * np.sinc(om / (2 * np.pi))[None, :]
    out = np.fft.irfft((np.fft.rfft(H[used], n=L, axis=1) * Kf).sum(axis=0), L)
    return y + out[pad: pad + nx] / dx


def _install_lisum():
    global _LISUM_ORIG
    import sys
    kern = sys.modules.get("easyspyn.kernels")
    mod = sys.modules.get("easyspyn.pepper")
    if mod is None or kern is None or getattr(kern, "HAVE_NUMBA", False) or _LISUM_ORIG is not None:
        return
    _LISUM_ORIG = mod.lisum1i
    mod.lisum1i = _lisum1i_binned


_install_lisum()

_raw = None        # the loaded spectrum: {x (mT), y, info}
_proc = None       # after baseline and cropping: {x, y, baseline, region, info}


# ---------------------------------------------------------------- helpers
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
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
        return json.dumps({"ok": False, "error": _message(error)})


def _message(error):
    text = str(error) or error.__class__.__name__
    return text[:600]


def _num(v, default=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


# ---------------------------------------------------------------- reading files
FIELD_UNITS = {"g": 0.1, "gauss": 0.1, "mt": 1.0, "t": 1000.0, "kg": 100.0}


def _first(params, *keys):
    for k in keys:
        if k in params and params[k] not in (None, ""):
            return params[k]
    return None


def _read_bruker(path):
    """A Bruker BES3T (.DSC/.DTA) or ESP (.par/.spc) cw spectrum, through easyspyn.eprload."""
    x, y, params = es.eprload(path)
    if isinstance(x, list) or np.ndim(y) != 1:
        raise ValueError("this is a 2D data set; open a single field-swept cw spectrum")
    y = np.real(np.asarray(y, dtype=complex)).astype(float) if np.iscomplexobj(y) else np.asarray(y, dtype=float)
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
    scans = _num(_first(params, "AVGS", "JSD"))
    if scans:
        info["scans"] = int(scans)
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
    info = {"format": "text", "header": header[:5], "header_lines": skip, "index_column": col == 1}
    if freq:
        info["mwFreq"] = freq
    info["harmonic"] = 1
    return x, y, unit, info


def _uniform(x, y):
    """Sorted by field, duplicates averaged, and on an evenly spaced axis (pepper simulates on one)."""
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
        data_files = [k for k, n in enumerate(lower) if n.endswith(ext_a)]
        for k in data_files:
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
    unit_choice = p.get("unit") or "auto"
    if bruker is None:
        lone = [n for n in lower if n.endswith((".dta", ".dsc", ".spc", ".par"))]
        if lone and len(lone) == len(names):
            raise ValueError("a Bruker spectrum needs both files: choose the .DSC and the .DTA (or .par and .spc) together")
        texts = [k for k, n in enumerate(lower) if not n.endswith((".dta", ".dsc", ".spc", ".par"))]
        x, y, unit, info = _read_text(paths[texts[0]], unit_choice)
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
    info["resampled"] = resampled
    info["points"] = int(x.size)
    info["name"] = name
    _raw = {"x": x, "y": y, "info": info}
    _proc = None
    return {"x": x, "y": y, "info": info}


# ---------------------------------------------------------------- baseline and cropping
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
        # EasySpin's basecorr, fitted only on the points outside the signal (polline.m does the same)
        _, baseline = es.basecorr(yc, 1, order, region)
    _proc = {"x": xc, "y": yc - baseline, "raw": yc, "baseline": baseline, "region": region}
    return {"x": xc, "y": yc - baseline, "raw": yc, "baseline": baseline, "region": region, "auto": auto}


# ---------------------------------------------------------------- the model
# The page sends the model as {components: [...], params: {id: {value, fit, vary}}} with these ids per component k:
#   ck.weight, ck.g1..g3, ck.lwG, ck.lwL, ck.gs1..gs3 (g strain), ck.hs1..hs3 (H strain, MHz), ck.D, ck.E (cm^-1),
#   ck.nj.A1..A3 (MHz)
# A component: {name, S, gmode ('iso'|'axial'|'rhombic'|'auto'), lw ('gauss'|'lorentz'|'voigt'), lwtype ('lwpp'|'fwhm'),
#               strain (bool), hstrain (bool), zfs (bool), nuclei: [{iso, count, amode}]}
# gmode 'auto' is rhombic in the spin system; the automatic fit picks iso, axial or rhombic for it.
# A nucleus 'iso' without a mass number ('Cu') is the natural isotope mixture: its A values are those of the most
# abundant magnetic isotope (63Cu), scaled by the nuclear g values for the others (see _isotopologues).
_NG = {"iso": 1, "axial": 2, "rhombic": 3, "auto": 3}


def _gm(c):
    return "rhombic" if c.get("gmode", "rhombic") == "auto" else c.get("gmode", "rhombic")


def _ids(model):
    """Every parameter id of the model, in order."""
    out = []
    for k, c in enumerate(model["components"], start=1):
        pre = f"c{k}."
        if k > 1:
            out.append(pre + "weight")
        n = _NG[c.get("gmode", "rhombic")]
        out += [pre + f"g{i}" for i in range(1, n + 1)]
        lw = c.get("lw", "gauss")
        if lw in ("gauss", "voigt"):
            out.append(pre + "lwG")
        if lw in ("lorentz", "voigt"):
            out.append(pre + "lwL")
        if c.get("strain"):
            out += [pre + f"gs{i}" for i in range(1, n + 1)]
        if c.get("hstrain"):
            out += [pre + f"hs{i}" for i in range(1, n + 1)]
        an = _astrain_nucleus(c)
        if an is not None:
            out += [pre + f"as{i}" for i in range(1, _NG[an.get("amode", "iso")] + 1)]
        if c.get("zfs") and _S(c) > 0.5:
            out += [pre + "D", pre + "E"]
        for j, nuc in enumerate(c.get("nuclei") or [], start=1):
            if not nuc.get("iso"):
                continue
            na = _NG[nuc.get("amode", "iso")]
            out += [pre + f"n{j}.A{i}" for i in range(1, na + 1)]
    return out


def _S(c):
    return _num(c.get("S"), 0.5)


def _nuclear_states(c):
    """The number of nuclear spin states of a component (its largest isotopologue)."""
    n = 1
    for nu in c.get("nuclei") or []:
        iso = nu.get("iso")
        if not iso:
            continue
        try:
            if iso[:1].isdigit():
                spin = float(np.ravel(es.nucspin(iso))[0])
            else:
                spin = max(float(np.ravel(es.nucspin(q))[0]) for q, _, _ in _element_isotopes(iso)[0])
        except Exception:
            spin = 1.0
        n *= int(round(2 * spin + 1)) ** max(1, int(_num(nu.get("count"), 1)))
    return n


def _astrain_index(c):
    """The 0-based index of the nucleus that carries A strain, or None (no A strain, or no such nucleus)."""
    if not c.get("astrain"):
        return None
    nuclei = c.get("nuclei") or []
    j = int(_num(c.get("asnuc"), 1) or 1) - 1
    return j if 0 <= j < len(nuclei) and nuclei[j].get("iso") else None


def _astrain_nucleus(c):
    j = _astrain_index(c)
    return None if j is None else c["nuclei"][j]


def _expand(vals, mode):
    if mode == "iso":
        return [vals[0]] * 3
    if mode == "axial":
        return [vals[0], vals[0], vals[1]]      # [g_perp, g_perp, g_par] as EasySpin's [g_perp g_par]
    return list(vals[:3])


def _systems(model, v):
    """easyspyn spin systems (one dict per component) from the parameter values v (id -> value)."""
    systems = []
    for k, c in enumerate(model["components"], start=1):
        pre = f"c{k}."
        gm = _gm(c)
        n = _NG[gm]
        s = {"S": _S(c)}
        g = [v[pre + f"g{i}"] for i in range(1, n + 1)]
        s["g"] = g[0] if gm == "iso" else _expand(g, gm)
        lw = c.get("lw", "gauss")
        gauss = max(0.0, v.get(pre + "lwG", 0.0)) if lw in ("gauss", "voigt") else 0.0
        lorentz = max(0.0, v.get(pre + "lwL", 0.0)) if lw in ("lorentz", "voigt") else 0.0
        s["lw" if c.get("lwtype") == "fwhm" else "lwpp"] = [gauss, lorentz]
        if c.get("strain"):
            s["gStrain"] = _expand([max(0.0, v[pre + f"gs{i}"]) for i in range(1, n + 1)], gm)
        if c.get("hstrain"):
            s["HStrain"] = _expand([max(0.0, v[pre + f"hs{i}"]) for i in range(1, n + 1)], gm)
        if c.get("zfs") and s["S"] > 0.5:
            D = v[pre + "D"] * CM1_TO_MHZ
            E = v[pre + "E"] * CM1_TO_MHZ
            s["D"] = [D, E]
        nucs, A = [], []
        # EasySpin's AStrain applies to the first nucleus of Nucs: the strained one goes first
        sj = _astrain_index(c)
        order = list(enumerate(c.get("nuclei") or [], start=1))
        if sj is not None:
            order = [order[sj]] + order[:sj] + order[sj + 1:]
            am = c["nuclei"][sj].get("amode", "iso")
            s["AStrain"] = _expand([max(0.0, v[pre + f"as{i}"]) for i in range(1, _NG[am] + 1)], am)
            if c.get("strain"):
                s["gAStrainCorr"] = -1 if str(c.get("gacorr", "1")) == "-1" else 1
        for j, nuc in order:
            iso = nuc.get("iso")
            if not iso:
                continue
            am = nuc.get("amode", "iso")
            a = [v[pre + f"n{j}.A{i}"] for i in range(1, _NG[am] + 1)]
            for _ in range(max(1, int(_num(nuc.get("count"), 1)))):
                nucs.append(iso)
                A.append(_expand(a, am))
        if nucs:
            s["Nucs"] = ",".join(nucs)
            s["A"] = A if len(A) > 1 else A[0]
        if k > 1:
            s["weight"] = max(0.0, v.get(pre + "weight", 1.0))
        systems.append(s)
    return systems


# ---------------------------------------------------------------- natural isotope mixtures
_ISO = None


def _element_isotopes(el):
    """[(isotope, fraction, gn)] of the magnetic isotopes of element el, most abundant first, and the fraction of
    isotopes without a nuclear spin."""
    global _ISO
    if _ISO is None:
        _ISO = es.isotopes()
    mag, zero = [], 0.0
    for name, d in _ISO.items():
        if d.element != el or d.radioactive or not d.abundance:
            continue
        if d.spin > 0:
            mag.append((name, d.abundance / 100.0, d.gn))
        else:
            zero += d.abundance / 100.0
    if not mag:
        raise ValueError(f"{el} has no stable isotope with a nuclear spin")
    mag.sort(key=lambda t: -t[1])
    return mag, zero


def _compositions(n, m):
    """Every way to put n identical nuclei in m classes."""
    if m == 1:
        yield (n,)
        return
    for i in range(n, -1, -1):
        for rest in _compositions(n - i, m - 1):
            yield (i,) + rest


def _isotopologues(s, threshold=1e-3):
    """[(weight, system)]: a system whose Nucs name elements without mass numbers ('Cu') as the isotopologues of the
    natural mixture, as EasySpin does; A values given are those of the most abundant magnetic isotope and are scaled by
    the nuclear g values. Isotopologues below the threshold of abundance are left out. Other systems: [(1, s)]."""
    nucs = s.get("Nucs")
    if not nucs:
        return [(1.0, s)]
    names = [q.strip() for q in nucs.split(",")]
    if all(q[:1].isdigit() for q in names):
        return [(1.0, s)]
    A = s["A"] if len(names) > 1 else [s["A"]]
    # groups of equivalent nuclei: the same name and the same couplings, in a row
    groups = []
    for q, a in zip(names, A):
        if groups and groups[-1][0] == q and groups[-1][1] == list(a):
            groups[-1][2] += 1
        else:
            groups.append([q, list(a), 1])
    options = []   # per group: [(probability, [(isotope, A), ...], gn of its first isotope / gn of the reference)]
    for q, a, n in groups:
        if q[:1].isdigit():
            options.append([(1.0, [(q, a)] * n, 1.0)])
            continue
        mag, zero = _element_isotopes(q)
        gref = mag[0][2]
        classes = [(iso, f, [x * gn / gref for x in a]) for iso, f, gn in mag] + ([(None, zero, None)] if zero > 0 else [])
        opts = []
        for comp in _compositions(n, len(classes)):
            prob = math.factorial(n)
            for (iso, f, aa), c in zip(classes, comp):
                prob *= f ** c / math.factorial(c)
            nl = []
            for (iso, f, aa), c in zip(classes, comp):
                if iso:
                    nl += [(iso, aa)] * c
            first = next((abs(gn / gref) for (iso, f, gn), c in zip(mag, comp) if c), None)
            opts.append((prob, nl, first))
        options.append(opts)
    # AStrain belongs to the first nucleus: scaled with its isotope, dropped where that nucleus has no spin
    out = [(1.0, [], None)]
    for gi, opts in enumerate(options):
        out = [(w * pw, nl + nl2, sc if gi else sc2) for w, nl, sc in out for pw, nl2, sc2 in opts if w * pw >= threshold]
    systems = []
    for w, nl, sc in out:
        t = {key: val for key, val in s.items() if key not in ("Nucs", "A")}
        if "AStrain" in t:
            if sc is None:
                t.pop("AStrain")
                t.pop("gAStrainCorr", None)
            else:
                t["AStrain"] = [x * sc for x in t["AStrain"]]
        if nl:
            t["Nucs"] = ",".join(q for q, _ in nl)
            t["A"] = [a for _, a in nl] if len(nl) > 1 else nl[0][1]
        systems.append((w, t))
    return systems


def _pepper(s, e, opt):
    """pepper's spectrum of one system (no weight), summed over the isotopologues of natural mixtures."""
    total = None
    for w, t in _isotopologues(s):
        spec = w * np.asarray(es.pepper(t, e, opt).spec, dtype=float).ravel()
        total = spec if total is None else total + spec
    return total


def _label(model, pid, names=None):
    """A readable name for a parameter id, e.g. 'g_par (component 2)' or 'A(14N) 1 (Cu site)'."""
    m = re.match(r"^c(\d+)\.(.+)$", pid)
    k, tail = int(m.group(1)), m.group(2)
    c = model["components"][k - 1]
    who = (names[k - 1] if names and k - 1 < len(names) and names[k - 1] else None) or f"component {k}"
    gl = {"iso": ["g"], "axial": ["g_perp", "g_par"], "rhombic": ["g1", "g2", "g3"]}[_gm(c)]
    lwname = "lw FWHM" if c.get("lwtype") == "fwhm" else "lwpp"
    if tail == "weight":
        text = "weight"
    elif re.match(r"^g\d$", tail):
        text = gl[int(tail[1]) - 1]
    elif tail == "lwG":
        text = lwname + " Gauss (mT)"
    elif tail == "lwL":
        text = lwname + " Lorentz (mT)"
    elif re.match(r"^gs\d$", tail):
        text = "gStrain " + gl[int(tail[2]) - 1]
    elif re.match(r"^hs\d$", tail):
        text = "HStrain" + gl[int(tail[2]) - 1][1:] + " (MHz)"
    elif re.match(r"^as\d$", tail):
        nuc = _astrain_nucleus(c) or {"amode": "iso", "iso": "?"}
        al = {"iso": ["A"], "axial": ["A_perp", "A_par"], "rhombic": ["A1", "A2", "A3"]}[nuc.get("amode", "iso")]
        iso = nuc.get("iso") or "?"
        text = f"AStrain {al[int(tail[2]) - 1]}({iso if iso[:1].isdigit() else iso + ' nat.'}) (MHz)"
    elif tail in ("D", "E"):
        text = tail + " (cm^-1)"
    else:
        mm = re.match(r"^n(\d+)\.A(\d)$", tail)
        nuc = c["nuclei"][int(mm.group(1)) - 1]
        al = {"iso": ["A"], "axial": ["A_perp", "A_par"], "rhombic": ["A1", "A2", "A3"]}[nuc.get("amode", "iso")]
        iso = nuc.get("iso")
        iso = iso if iso[:1].isdigit() else iso + " nat."
        text = f"{al[int(mm.group(2)) - 1]}({iso}) (MHz)"
    return f"{text}, {who}"


def _values(model):
    return {pid: float(model["params"][pid]["value"]) for pid in _ids(model)}


def _experiment(exp, x):
    e = {"mwFreq": float(exp["mwFreq"]), "Range": [float(x[0]), float(x[-1])], "nPoints": int(x.size),
         "Harmonic": int(exp.get("harmonic", 1))}
    mod = _num(exp.get("modAmp"))
    if mod and mod > 0 and e["Harmonic"] > 0:
        e["ModAmp"] = mod
    temp = _num(exp.get("temperature"))
    if temp and temp > 0:
        e["Temperature"] = temp
    return e


def _sim_options(exp):
    k = int(_num(exp.get("gridSize"), 0) or 0)
    return {"GridSize": k} if k > 0 else {}


def _simulate_components(systems, e, opt, perturb=False):
    """Each system's spectrum times its weight. perturb: S = 1/2 systems by second-order perturbation theory (exact
    without nuclei, within about 0.2 % with them, and many times faster with several nuclei)."""
    out = []
    for s in systems:
        s = dict(s)
        w = s.pop("weight", 1.0)
        o = dict(opt, Method="perturb2") if perturb and float(s.get("S", 0.5)) == 0.5 else opt
        out.append(w * _pepper(s, e, o))
    return out


def _axis(exp):
    """The field axis: the processed data's, or the range typed on the page when there is no data."""
    if _proc is not None:
        return _proc["x"]
    lo, hi = _num(exp.get("rangeLo")), _num(exp.get("rangeHi"))
    n = int(_num(exp.get("nPoints"), 2048))
    if lo is None or hi is None or hi <= lo:
        raise ValueError("set the field range (or open a spectrum)")
    return np.linspace(lo, hi, max(64, min(n, 20000)))


def _scale(sim, data, mask, baseline_order):
    """The least-squares scale of the simulation (and the polynomial baseline, if fitted), as esfit does."""
    cols = [sim]
    if baseline_order is not None and baseline_order >= 0:
        t = np.linspace(-1, 1, sim.size)
        cols += [t ** i for i in range(baseline_order + 1)]
    M = np.column_stack(cols)[mask]
    coef = np.linalg.lstsq(M, data[mask], rcond=None)[0]
    full = np.column_stack(cols)
    extra = full[:, 1:] @ coef[1:] if len(coef) > 1 else np.zeros_like(sim)
    return float(coef[0]), extra


def _curves(model, exp, v, fitopts=None, perturb=False, comps=None):
    x = _axis(exp)
    e = _experiment(exp, x)
    systems = _systems(model, v)
    if comps is None:
        comps = _simulate_components(systems, e, _sim_options(exp), perturb)
    total = np.sum(comps, axis=0)
    out = {"x": x, "systems": systems, "exp": e}
    if _proc is None:
        peak = np.max(np.abs(total)) or 1.0
        out.update(total=total / peak, components=[c / peak for c in comps], scale=1 / peak)
        return out
    data = _proc["y"]
    mask = ~_in_ranges(x, (fitopts or {}).get("exclude") or exp.get("exclude") or [])
    order = (fitopts or {}).get("baseline")
    order = None if order in (None, "", "none") else int(order)
    scale, extra = _scale(total, data, mask, order)
    out.update(total=scale * total + extra, components=[scale * c for c in comps], scale=scale, fitbase=extra,
               residual=data - (scale * total + extra), mask=mask)
    r = out["residual"][mask]
    out["rmsd"] = float(np.sqrt(np.mean(r ** 2))) if r.size else None
    return out


def cmd_simulate(p):
    model, exp = p["model"], p["exp"]
    c = _curves(model, exp, _values(model), p.get("fit"), perturb=True)
    out = _public(c)
    if p.get("scripts"):
        out.update(_scripts(model, c, p.get("baseline"), p.get("fit") or {}, p.get("names")))
        if _proc is not None:
            out["torchspin"] = _torch_script(model, c, p.get("fit") or {}, p.get("names"))
    return out


def _public(c):
    keep = ("x", "total", "components", "residual", "rmsd", "scale", "fitbase", "mask")
    return {k: c[k] for k in keep if k in c}


# ---------------------------------------------------------------- starting values from the spectrum
MHZ_PER_MT = 13.99624555           # a splitting of 1 mT at g = 1, in MHz (mu_B / h)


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
        B = float(x[a + n // 2])
        found.append((B, 1 / float(f[i]), strength))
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
    """g1 > g2 > g3 of an S = 1/2 powder spectrum (first derivative): g1 at the low-field maximum, g3 at the high-field
    minimum, g2 where the derivative crosses zero between its largest maximum and minimum; the line width from the
    distance between them. A rough start for the fit, not a result."""
    if _proc is None:
        raise ValueError("open a spectrum first")
    x, y = _proc["x"], _proc["y"]
    freq = _num(p.get("mwFreq"))
    if not freq:
        raise ValueError("set the microwave frequency first")
    harmonic = int(_num(p.get("harmonic"), 1))
    n = x.size
    k = max(3, n // 300)
    ys = np.convolve(y, np.ones(k) / k, mode="same")
    if harmonic == 0:  # absorption: work on its derivative
        ys = np.gradient(ys, x)
    from scipy.signal import find_peaks, peak_widths
    span = np.ptp(ys)
    # g1: the first clear maximum (low field), g3: the last clear minimum (high field), standing at least 5 % above the baseline and 1.5 % above their surroundings
    maxima, _ = find_peaks(ys, prominence=0.015 * span, height=0.05 * span)
    minima, _ = find_peaks(-ys, prominence=0.015 * span, height=0.05 * span)
    if maxima.size == 0 or minima.size == 0:
        raise ValueError("no clear signal found")
    i1, i3 = int(maxima[0]), int(minima[-1])
    # g2: where the derivative crosses zero between its largest maximum and its largest minimum
    imax, imin = int(np.argmax(ys)), int(np.argmin(ys))
    a, b = sorted([imax, imin])
    seg = ys[a:b + 1]
    cross = np.where(np.diff(np.sign(seg)) != 0)[0]
    i2 = a + int(cross[len(cross) // 2]) if cross.size else (a + b) // 2
    g = sorted([G_FACTOR * freq / x[i] for i in (i1, i2, i3)], reverse=True)
    # line width: the half-height width of the largest maximum, as a peak-to-peak width
    width = peak_widths(ys, [imax], rel_height=0.5)[0][0] * abs(x[1] - x[0])
    lw = float(max(0.05, 0.8 * width))
    fields = sorted([float(x[i1]), float(x[i2]), float(x[i3])])
    # the symmetry: two turning points closer than about a line width are one principal value
    d1, d2 = fields[1] - fields[0], fields[2] - fields[1]
    close = 1.2 * lw
    symmetry = "iso" if d1 < close and d2 < close else ("axial" if d1 < close or d2 < close else "rhombic")
    axial = symmetry == "axial" or abs(g[0] - g[1]) < 0.01 or abs(g[1] - g[2]) < 0.01
    out = {"g": g, "lw": lw, "axial": bool(axial), "symmetry": symmetry, "fields": fields}
    rip = _ripples(x, y if harmonic != 0 else np.gradient(y, x), freq)
    if rip:
        # resolved hyperfine structure: the envelope's width is not the width of a line
        out["ripples"] = rip[:3]
        out["lw_line"] = float(max(0.05, min(lw, 0.4 * rip[0]["period"])))
    return out


# ---------------------------------------------------------------- which nuclei to fit
METALS = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg La Ce Pr Nd Sm Eu Gd "
             "Tb Dy Ho Er Tm Yb Lu Th U".split())
# rough starting couplings in MHz: metals [A_perp, A_par], ligand atoms (isotropic); a fit refines them
_A_METAL = {"Ti": [30, 50], "V": [180, 500], "Cr": [50, 50], "Mn": [250, 250], "Co": [100, 300], "Cu": [60, 500],
            "Mo": [100, 200], "Ru": [50, 100], "Rh": [20, 20], "Pd": [30, 30], "Ag": [50, 50], "W": [100, 150],
            "Re": [1000, 1000], "Os": [100, 100], "Ir": [50, 50], "Pt": [500, 1000], "Au": [50, 50], "Hg": [1000, 1000]}
_A_LIGAND = {"H": 10, "B": 15, "N": 40, "F": 100, "Al": 20, "P": 80, "Cl": 20, "As": 100, "Se": 50, "Br": 100, "I": 100}


def _formula_counts(text):
    """Element counts of a formula such as 'C38H45FeN2P3Si', '[Cu(NH3)4]SO4', 'CuCl2·2H2O'."""
    t = re.sub(r"[\s\[\]{}+\-]|\^?\d*[+-]$", "", str(text or ""))
    parts = re.split(r"[·•*.]", t)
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
                n = int(m.group()) if m else 1
                i += 1 + (len(m.group()) if m else 0)
                inner, cur = cur, stack.pop()
                for el, c in inner.items():
                    cur[el] = cur.get(el, 0) + c * n
            else:
                m = re.match(r"([A-Z][a-z]?)(\d*)", seg[i:])
                if not m:
                    raise ValueError(f"cannot read the formula near '{seg[i:]}'")
                cur[m.group(1)] = cur.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
                i += len(m.group())
        if stack:
            raise ValueError("unbalanced parentheses in the formula")
        return out

    for part in parts:
        m = re.match(r"^(\d+)(.*)$", part)
        mult, part = (int(m.group(1)), m.group(2)) if m else (1, part)
        for el, c in parse(part).items():
            total[el] = total.get(el, 0) + c * mult
    if not total:
        raise ValueError("type a formula")
    return total


def _nucleus_choice(el):
    """(name for Nucs, magnetic abundance, note) of element el: one isotope when it is (nearly) the only one, else the
    natural mixture."""
    try:
        mag, zero = _element_isotopes(el)
    except ValueError:
        return None, 0.0, f"{el}: no stable isotope with a nuclear spin"
    total = sum(f for _, f, _ in mag)
    if mag[0][1] >= 0.99:
        return mag[0][0], total, f"{mag[0][0]} ({100 * mag[0][1]:.3g} %)"
    return el, total, el + " natural: " + ", ".join(f"{q} {100 * f:.3g} %" for q, f, _ in mag)


def cmd_nuclei(p):
    """Nuclei to put in the spin system, from {formula} or from {center, sites: [{el, count, dist}]} (the first
    coordination sphere of the metal in the structure viewer). Isotopes under 5 % magnetic abundance are left out; so is
    hydrogen not bonded to the metal (its couplings are usually unresolved and go into the line width)."""
    out, skipped, notes = [], [], []

    def add(el, count, metal, why):
        name, abund, note = _nucleus_choice(el)
        if name is None or abund < 0.05:
            skipped.append(f"{el} ×{count}: " + (note if name is None else f"only {100 * abund:.2g} % magnetic isotopes"))
            return
        if metal:
            a = _A_METAL.get(el, [100, 100])
            out.append({"iso": name, "count": count, "amode": "axial", "A": a, "note": f"{why}; {note}"})
        else:
            a = _A_LIGAND.get(el, 30)
            out.append({"iso": name, "count": count, "amode": "iso", "A": [a], "note": f"{why}; {note}"})

    if p.get("sites") is not None:
        center = p.get("center")
        if center:
            add(center, 1, True, "the metal")
        for site in p["sites"]:
            el, n = site["el"], int(site.get("count", 1))
            add(el, n, el in METALS, f"bonded to {center} at {float(site.get('dist', 0)):.2f} Å")
        if p.get("formula"):
            notes.append(f"Structure: {p['formula']}; the first coordination sphere of {center}.")
        if p.get("metals", 1) > 1:
            notes.append(f"The molecule has {p['metals']} metal atoms; the first one was taken as the spin center.")
    else:
        counts = _formula_counts(p.get("formula"))
        metals = [el for el in counts if el in METALS]
        for el in metals:
            add(el, min(counts[el], 2), True, "metal" + (f" ×{counts[el]}" if counts[el] > 1 else ""))
        for el, n in counts.items():
            if el in METALS:
                continue
            if el in ("C", "O"):
                skipped.append(f"{el} ×{n}: " + ("1.1 % 13C" if el == "C" else "0.04 % 17O"))
                continue
            if el == "H":
                skipped.append(f"H ×{n}: unresolved couplings, part of the line width")
                continue
            if n > 6:
                skipped.append(f"{el} ×{n}: too many to be all bonded to the spin center (counter-ion or periphery?); add "
                               "the bonded ones by hand")
                continue
            add(el, n, False, "in the formula")
        notes.append("From a formula alone it is not known which atoms are bonded to the spin center: remove the ones "
                     "that are not, or use a structure.")
    return {"nuclei": out, "skipped": skipped, "notes": notes}


# ---------------------------------------------------------------- fitting
ALGORITHMS = {"levmar": "Levenberg-Marquardt", "simplex": "Nelder-Mead simplex", "lsqnonlin": "trust-region (lsqnonlin)",
              "swarm": "particle swarm", "genetic": "genetic algorithm", "montecarlo": "Monte Carlo", "grid": "grid search"}
TARGETS = {"fcn": "the spectrum as it is", "int": "the integral", "dint": "the double integral", "diff": "the derivative",
           "fft": "the Fourier transform"}
POSITIVE = re.compile(r"\.(weight|lwG|lwL|gs\d|hs\d|as\d)$")
SCALES = re.compile(r"\.(lwG|lwL|gs\d|hs\d|as\d)$")
COUPLING = re.compile(r"\.n\d+\.A\d$")   # a coupling that falls to 0 is unresolved: its range is not widened below 0


def _bounds(model, ids):
    free, lb, ub, x0 = [], [], [], []
    for pid in ids:
        q = model["params"][pid]
        if not q.get("fit"):
            continue
        v = float(q["value"])
        d = abs(_num(q.get("vary"), 0.0) or 0.0)
        if d <= 0:
            continue
        lo, hi = v - d, v + d
        if POSITIVE.search(pid):
            lo = max(lo, 0.0)
        if pid.endswith(".E"):
            pass
        free.append(pid)
        lb.append(lo)
        ub.append(hi)
        x0.append(min(max(v, lo), hi))
    return free, np.array(lb), np.array(ub), np.array(x0)


def cmd_fit(p):
    if _proc is None:
        raise ValueError("open a spectrum first")
    model, exp, fo = p["model"], p["exp"], p.get("fit") or {}
    ids = _ids(model)
    base_vals = _values(model)
    free, lb, ub, x0 = _bounds(model, ids)
    if not free:
        raise ValueError("no parameter is free: tick 'fit' for at least one, with a range above zero")
    x = _proc["x"]
    data = _proc["y"]
    e = _experiment(exp, x)
    sim_opt = _sim_options(exp)
    algorithm = fo.get("algorithm", "levmar")
    target = fo.get("target", "fcn")
    if algorithm not in ALGORITHMS or target not in TARGETS:
        raise ValueError("unknown algorithm or target")
    exclude = fo.get("exclude") or []
    mask = ~_in_ranges(x, exclude)
    order = fo.get("baseline")
    order = None if order in (None, "", "none") else int(order)
    counter = {"n": 0, "t0": time.perf_counter(), "last": 0.0, "best": None}

    def values_of(pvec):
        v = dict(base_vals)
        v.update({pid: float(val) for pid, val in zip(free, pvec)})
        return v

    def model_fn(pvec):
        counter["n"] += 1
        comps = _simulate_components(_systems(model, values_of(pvec)), e, sim_opt)
        return np.sum(comps, axis=0)

    def iterate(info):
        now = time.perf_counter()
        best = info.get("bestx")
        if best is not None:
            counter["best"] = np.array(best, dtype=float)
        if POST is not None and best is not None and now - counter["last"] > 0.35:
            counter["last"] = now
            try:
                c = _curves(model, exp, values_of(best), fo)
                POST({"type": "progress", "nEvals": counter["n"], "elapsed": now - counter["t0"], "rmsd": c.get("rmsd"),
                      "values": {pid: float(val) for pid, val in zip(free, best)},
                      "curves": _public(c)})
            except Exception:  # a progress frame is never worth stopping the fit for
                pass
        return False

    opt = {"Method": f"{algorithm} {target}", "AutoScale": "lsq", "Verbosity": 0, "IterFcn": iterate,
           "CalculateUncertainties": 1 if fo.get("uncertainties", True) else 0}
    if order is not None:
        opt["BaseLine"] = order
    if not mask.all():
        opt["Mask"] = mask
    seed = fo.get("seed")
    if seed not in (None, ""):
        opt["RandomSeed"] = int(seed)
    max_time = _num(fo.get("maxTime"))
    if max_time and max_time > 0:
        opt["maxTime"] = max_time / 60.0        # esfit counts minutes
    t0 = time.perf_counter()
    result = es.esfit(data, model_fn, x0, lb, ub, opt)
    elapsed = time.perf_counter() - t0

    fitted = values_of(result.pfit)
    curves = _curves(model, exp, fitted, fo)
    pstd = result.pstd if result.pstd is not None else np.full(len(free), np.nan)
    ci95 = result.ci95 if result.ci95 is not None else np.full((len(free), 2), np.nan)
    at_bound = [pid for pid, val, lo, hi in zip(free, result.pfit, lb, ub)
                if abs(val - lo) <= 1e-6 * max(1.0, abs(hi - lo)) or abs(val - hi) <= 1e-6 * max(1.0, abs(hi - lo))]
    table = {pid: {"value": float(val), "std": float(sd), "ci95": [float(a), float(b)], "start": float(s0),
                   "at_bound": pid in at_bound}
             for pid, val, sd, (a, b), s0 in zip(free, result.pfit, pstd, ci95, x0)}
    corr = None
    if result.corr is not None and len(free) > 1:
        corr = [[float(v) for v in row] for row in np.asarray(result.corr)]
    reply = {
        "values": fitted, "free": free, "table": table, "corr": corr, "at_bound": at_bound,
        "rmsd": float(result.rmsd), "ssr": float(result.ssr), "redchisquare": float(result.redchisquare),
        "nEvals": int(result.info.get("nEvals", counter["n"])), "elapsed": elapsed,
        "algorithm": ALGORITHMS[algorithm], "target": TARGETS[target],
        "message": str(result.info.get("msg", "")), "curves": _public(curves),
    }
    reply["labels"] = {pid: _label(model, pid, p.get("names")) for pid in free}
    reply["names"] = p.get("names") or []
    reply["report"] = _report(model, exp, fo, reply, curves)
    reply.update(_scripts(model, curves, p.get("baseline"), fo, p.get("names")))
    return reply


# ---------------------------------------------------------------- report and scripts
def _fmt(v, digits=6):
    if v is None or not math.isfinite(v):
        return "n/a"
    return f"{v:.{digits}g}"


def _report(model, exp, fo, r, curves):
    lines = ["CW EPR fit (" + r.get("engine", "EasySpyn: easyspyn.pepper and easyspyn.esfit, the Python ports of EasySpin") + ")", ""]
    info = (_raw or {}).get("info", {})
    if info.get("name"):
        lines.append(f"Spectrum:        {info['name']}  ({info.get('format', '')}, {curves['x'].size} points used)")
    lines.append(f"Microwave freq.: {_fmt(float(exp['mwFreq']))} GHz")
    if curves["exp"].get("ModAmp"):
        lines.append(f"Modulation:      {_fmt(curves['exp']['ModAmp'])} mT (peak to peak)")
    lines.append(f"Harmonic:        {curves['exp']['Harmonic']}")
    if curves["exp"].get("Temperature"):
        lines.append(f"Temperature:     {_fmt(curves['exp']['Temperature'])} K")
    lines.append(f"Field range:     {_fmt(curves['x'][0])} to {_fmt(curves['x'][-1])} mT")
    lines += ["", f"Algorithm:       {r['algorithm']}" + (f", residuals of {r['target']}" if r.get("target") else ""),
              f"Evaluations:     {r['nEvals']}" + (f" ({r['nSims']} pepper simulations)" if r.get('nSims') is not None else "") + f" in {r['elapsed']:.1f} s",
              f"rmsd:            {_fmt(r['rmsd'])}",
              f"reduced chi^2:   {_fmt(r['redchisquare'])} (noise estimated from the data)", ""]
    lines.append("Fitted parameters (value, standard deviation, 95 % confidence interval):")
    for pid in r["free"] + [q for q in r.get("linear", []) if q not in r["free"]]:
        t = r["table"][pid]
        flag = "   at the edge of its range" if t["at_bound"] else ""
        lines.append(f"  {r['labels'][pid]:<34} {_fmt(t['value'], 7):>12}  ± {_fmt(t['std'], 3):<10} [{_fmt(t['ci95'][0], 6)}, {_fmt(t['ci95'][1], 6)}]{flag}")
    if r.get("corr"):
        strong = []
        n = len(r["free"])
        for i in range(n):
            for j in range(i + 1, n):
                c = r["corr"][i][j]
                if c is not None and math.isfinite(c) and abs(c) > 0.8:
                    strong.append(f"  {r['labels'][r['free'][i]]} and {r['labels'][r['free'][j]]}: {c:+.3f}")
        if strong:
            lines += ["", "Strongly correlated parameters (|r| > 0.8):"] + strong
    for line in r.get("stages", []):
        lines.append(line) if line else None
    lines += ["", "Spin systems (EasySpin units: g, MHz, mT; weights relative to component 1):"]
    for k, s in enumerate(curves["systems"], start=1):
        names = r.get("names") or []
        name = (names[k - 1] if k - 1 < len(names) and names[k - 1] else None) or f"component {k}"
        lines.append(f"  Sys{k} ({name}): " + _sys_text(s))
    lines += ["", "Units: line widths in mT, [Gaussian, Lorentzian] (lwpp peak to peak, lw full width at half maximum); "
              "gStrain unitless, HStrain and AStrain in MHz (FWHM; AStrain on the first nucleus, gAStrainCorr its sign relative to gStrain); "
              f"D and E in MHz here (1 cm^-1 = {CM1_TO_MHZ} MHz)."]
    if any(not q[:1].isdigit() for sy in curves["systems"] for q in (sy.get("Nucs") or "1").split(",")):
        lines.append("Nuclei without a mass number are natural isotope mixtures: A is given for the most abundant "
                     "magnetic isotope and scaled by the nuclear g values for the others.")
    return "\n".join(lines)


def _sys_text(s):
    parts = []
    for k, v in s.items():
        if isinstance(v, list):
            v = "[" + ", ".join(_listtext(x) for x in v) + "]" if v and isinstance(v[0], list) else _listtext(v)
        elif isinstance(v, float):
            v = _fmt(v, 7)
        parts.append(f"{k} = {v}")
    return "; ".join(parts)


def _listtext(v):
    if isinstance(v, list):
        return "[" + " ".join(_fmt(float(x), 7) for x in v) + "]"
    return _fmt(float(v), 7)


def _m_value(v):
    if isinstance(v, list):
        if v and isinstance(v[0], list):
            return "[" + "; ".join(" ".join(_fmt(float(x), 7) for x in row) for row in v) + "]"
        return "[" + " ".join(_fmt(float(x), 7) for x in v) + "]"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return _fmt(float(v), 7)


def _py_value(v):
    if isinstance(v, list):
        return "[" + ", ".join(_py_value(x) for x in v) + "]"
    if isinstance(v, str):
        return repr(v)
    return _fmt(float(v), 7)


def _scripts(model, curves, baseline, fo, names=None):
    """An EasySpin (MATLAB) script and an EasySpyn (Python) script that redo this simulation: the same spin systems,
    experiment, baseline correction and least-squares scaling."""
    info = (_raw or {}).get("info", {})
    fname = info.get("name") or "spectrum.DTA"
    e = curves["exp"]
    # natural isotope mixtures are written out as their isotopologues (one weighted system each)
    systems, notes = [], []
    for k, sy in enumerate(curves["systems"]):
        isos = _isotopologues(sy)
        for w, t in isos:
            t = dict(t)
            if len(isos) > 1:
                t["weight"] = float(t.get("weight", 1.0)) * w
            name = (names[k] if names and k < len(names) and names[k] else None)
            if len(isos) > 1:
                name = (name + ", " if name else f"component {k + 1}, ") + f"isotopologue {t.get('Nucs') or 'without nuclear spin'} ({w:.4g})"
            systems.append(t)
            notes.append(name)
    bl = baseline or {}
    order = int(_num(bl.get("order"), 1) or 0)
    mode = bl.get("mode", "poly")
    signal = [[_num(a), _num(b)] for a, b in (bl.get("signal") or []) if _num(a) is not None and _num(b) is not None]
    crop = [float(curves["x"][0]), float(curves["x"][-1])]
    text_file = info.get("format") == "text"
    unit_div = {"g": 10.0, "mt": 1.0, "t": 0.001, "kg": 0.01}.get(info.get("unit_in_file", "g"), 10.0)
    labels = notes

    m = ["% CW EPR simulation, written by the CW EPR fitting tool (EasySpyn in the browser)",
         "% Needs EasySpin (https://easyspin.org).", "clear; clf;", ""]
    if text_file:
        col = "2" if info.get("index_column") else "1"
        m += [f"data = readmatrix('{fname}', 'FileType', 'text');",
              f"B = data(:, {col}) / {_fmt(unit_div)};  % field in mT",
              f"spc = data(:, {int(col) + 1});"]
    else:
        m += [f"[B, spc] = eprload('{fname}');", f"B = B(:) / {_fmt(unit_div)};  % field in mT", "spc = spc(:);"]
    m += [f"keep = B >= {_fmt(crop[0], 8)} & B <= {_fmt(crop[1], 8)};", "B = B(keep); spc = spc(keep);"]
    if mode != "none":
        sig = " | ".join(f"(B >= {_fmt(a, 8)} & B <= {_fmt(b, 8)})" for a, b in signal) or "false(size(B))"
        m += ["", "% baseline: polynomial fitted outside the signal regions (as EasySpin's basecorr)",
              f"out = ~({sig});"]
        if mode == "offset":
            m.append("spc = spc - mean(spc(out));")
        else:
            m += ["t = linspace(-1, 1, numel(B)).';", f"p = polyfit(t(out), spc(out), {order});",
                  "spc = spc - polyval(p, t);"]
    m.append("")
    for k, sy in enumerate(systems, start=1):
        if labels[k - 1]:
            m.append(f"% Sys{k}: {labels[k - 1]}")
        for key, val in sy.items():
            m.append(f"Sys{k}.{key} = {_m_value(val)};")
    m += ["", f"Exp.mwFreq = {_fmt(e['mwFreq'], 9)};  % GHz", "Exp.Range = [min(B) max(B)];  % mT", "Exp.nPoints = numel(B);",
          f"Exp.Harmonic = {e['Harmonic']};"]
    if e.get("ModAmp"):
        m.append(f"Exp.ModAmp = {_fmt(e['ModAmp'])};  % mT")
    if e.get("Temperature"):
        m.append(f"Exp.Temperature = {_fmt(e['Temperature'])};  % K")
    sys_list = "{" + ", ".join(f"Sys{k}" for k in range(1, len(systems) + 1)) + "}"
    m += ["", f"[Bsim, sim] = pepper({sys_list}, Exp);", "sim = sim(:);", "sim = sim * (sim \\ spc);  % least-squares scale",
          "", "plot(B, spc, 'k', Bsim, sim, 'r');", "xlabel('Magnetic field (mT)'); legend('data', 'simulation');", "",
          "% to refit: give the ranges to vary, e.g.", f"% Vary1.g = [0.02 0.02 0.02];  Vary1.lwpp = [1 0];",
          f"% esfit(spc, @pepper, {{{sys_list}, Exp}}, {{{{Vary1}}}});"]
    matlab = "\n".join(m) + "\n"

    py = ["# CW EPR simulation, written by the CW EPR fitting tool", "# pip install easyspyn numpy matplotlib",
          "import numpy as np", "import matplotlib.pyplot as plt", "import easyspyn as es", ""]
    if text_file:
        col = 1 if info.get("index_column") else 0
        py += [f"data = np.loadtxt({fname!r}, comments=None, skiprows={int(info.get('header_lines') or 0)})",
               f"B = data[:, {col}] / {_fmt(unit_div)}  # field in mT", f"spc = data[:, {col + 1}]"]
    else:
        py += [f"B, spc, params = es.eprload({fname!r})", f"B = np.asarray(B) / {_fmt(unit_div)}  # field in mT"]
    py += [f"keep = (B >= {_fmt(crop[0], 8)}) & (B <= {_fmt(crop[1], 8)})", "B, spc = B[keep], spc[keep]"]
    if mode != "none":
        sig = " | ".join(f"((B >= {_fmt(a, 8)}) & (B <= {_fmt(b, 8)}))" for a, b in signal) or "np.zeros(B.size, bool)"
        py += ["", "# baseline: polynomial fitted outside the signal regions", f"out = ~({sig})"]
        if mode == "offset":
            py.append("spc = spc - spc[out].mean()")
        else:
            py.append(f"spc, baseline = es.basecorr(spc, 1, {order}, out)")
    py.append("")
    for k, sy in enumerate(systems, start=1):
        if labels[k - 1]:
            py.append(f"# Sys{k}: {labels[k - 1]}")
        py.append(f"Sys{k} = {{" + ", ".join(f"{key!r}: {_py_value(val)}" for key, val in sy.items()) + "}")
    exp_items = [f"'mwFreq': {_fmt(e['mwFreq'], 9)}", "'Range': [B[0], B[-1]]", "'nPoints': B.size", f"'Harmonic': {e['Harmonic']}"]
    if e.get("ModAmp"):
        exp_items.append(f"'ModAmp': {_fmt(e['ModAmp'])}")
    if e.get("Temperature"):
        exp_items.append(f"'Temperature': {_fmt(e['Temperature'])}")
    py += ["Exp = {" + ", ".join(exp_items) + "}", "",
           "sim = es.pepper([" + ", ".join(f"Sys{k}" for k in range(1, len(systems) + 1)) + "], Exp).spec",
           "sim = sim * (sim @ spc) / (sim @ sim)  # least-squares scale", "",
           "plt.plot(B, spc, 'k', label='data')", "plt.plot(B, sim, 'r', label='simulation')",
           "plt.xlabel('Magnetic field (mT)')", "plt.legend()", "plt.show()"]
    return {"matlab": matlab, "python": "\n".join(py) + "\n"}


# ---------------------------------------------------------------- a torchspin gradient-descent script
def _iso_plan(c):
    """The isotopologues of a component as [(abundance, [[(isotope, A scale), ...] per nucleus entry])]: natural
    mixtures (no mass number) expanded as in _isotopologues, with A scaled by gn / gn of the most abundant isotope."""
    out = [(1.0, [])]
    for nuc in c.get("nuclei") or []:
        iso, n = nuc.get("iso"), max(1, int(_num(nuc.get("count"), 1)))
        if not iso:
            opts = [(1.0, [])]
        elif iso[:1].isdigit():
            opts = [(1.0, [(iso, 1.0)] * n)]
        else:
            mag, zero = _element_isotopes(iso)
            classes = [(q, f, gn / mag[0][2]) for q, f, gn in mag] + ([(None, zero, 0.0)] if zero > 0 else [])
            opts = []
            for comp in _compositions(n, len(classes)):
                prob = math.factorial(n)
                entry = []
                for (q, f, sc), cnt in zip(classes, comp):
                    prob *= f ** cnt / math.factorial(cnt)
                    if q:
                        entry += [(q, sc)] * cnt
                opts.append((prob, entry))
        out = [(w * pw, e + [ent]) for w, e in out for pw, ent in opts if w * pw >= 1e-3]
    return out


def _torch_script(model, curves, fo, names=None):
    """A Python script that fits the spectrum (as the tool baseline-corrected it) by gradient descent (Adam) with
    torchspin, whose pepper gives exact gradients by automatic differentiation: the same model, ranges and linear
    solution for the component amplitudes and fitted baseline as the automatic fit here."""
    ids = _ids(model)
    free, lb, ub, x0 = _bounds(model, ids)
    keep = [i for i, pid in enumerate(free) if not pid.endswith(".weight")]
    free = [free[i] for i in keep]
    lb, ub, x0 = np.asarray(lb, float)[keep], np.asarray(ub, float)[keep], np.asarray(x0, float)[keep]
    for i, pid in enumerate(free):
        if SCALES.search(pid):
            lb[i], ub[i] = 0.0, max(ub[i], 3 * abs(x0[i]))
    vals = _values(model)
    fixed = {pid: v for pid, v in vals.items() if pid not in free}
    x, y = _proc["x"], _proc["y"]
    e = curves["exp"]
    mask = ~_in_ranges(x, fo.get("exclude") or [])
    order = fo.get("baseline")
    order = -1 if order in (None, "", "none") else int(order)
    comps = []
    for c in model["components"]:
        # the nucleus with A strain first (EasySpin's AStrain is that of the first nucleus); "id" keeps its parameter ids
        nuclei = [dict(nu, id=j) for j, nu in enumerate(c.get("nuclei") or [], start=1)]
        sj = _astrain_index(c)
        if sj is not None:
            nuclei = [nuclei[sj]] + nuclei[:sj] + nuclei[sj + 1:]
        nuclei = [nu for nu in nuclei if nu.get("iso")]
        comps.append({"S": _S(c), "gmode": _gm(c), "lw": c.get("lw", "gauss"), "lwtype": c.get("lwtype", "lwpp"),
                      "strain": bool(c.get("strain")), "hstrain": bool(c.get("hstrain")),
                      "astrain": nuclei[0]["amode"] if sj is not None else None,
                      "gacorr": -1 if str(c.get("gacorr", "1")) == "-1" else 1,
                      "zfs": bool(c.get("zfs") and _S(c) > 0.5),
                      "nuclei": [{"amode": nu.get("amode", "iso"), "id": nu["id"]} for nu in nuclei],
                      "isotopologues": [[round(w, 6), [[[q, round(sc, 6)] for q, sc in ent] for ent in ents]]
                                        for w, ents in _iso_plan(dict(c, nuclei=nuclei))]})
    names = names or []
    labels = {pid: _label(model, pid, names) for pid in free}
    arr = lambda a: "np.array([" + ", ".join(f"{float(v):.7g}" for v in a) + "])"  # noqa: E731
    exp_items = [f"mwFreq={_fmt(e['mwFreq'], 9)}", "Range=[float(B[0]), float(B[-1])]", "nPoints=B.size",
                 f"Harmonic={e['Harmonic']}"]
    if e.get("ModAmp"):
        exp_items.append(f"ModAmp={_fmt(e['ModAmp'])}")
    if e.get("Temperature"):
        exp_items.append(f"Temperature={_fmt(e['Temperature'])}")
    ranges = [(float(a), float(b)) for a, b in (fo.get("exclude") or [])]
    keep_line = "KEEP = np.ones(B.size, bool)" + "".join(f" & ~((B >= {_fmt(min(a, b), 8)}) & (B <= {_fmt(max(a, b), 8)}))"
                                                       for a, b in ranges) + "   # points in the fit"
    lines = [
        "# Gradient-descent fit of a CW EPR spectrum with torchspin (https://github.com/follmerlab/torchspin),",
        "# the differentiable PyTorch port of EasySpin. Written by the CW EPR fitting tool.",
        "#   pip install torch torchspin matplotlib      (see torchspin's README for the PyTorch build to use)",
        "# The spectrum below is the one the tool fitted: cropped and baseline-corrected, field in mT.",
        "# torchspin's pepper gives exact gradients (autograd); Adam moves the parameters, kept inside their ranges",
        "# by a sigmoid; the component amplitudes (and a fitted baseline) are solved by linear least squares each step.",
        "# Memory: autograd keeps every line of every orientation. With strains and several nuclei that can be many GB",
        "# (a GPU helps); if it runs out, fit fewer nuclei or no strains here, or use the fit on the page.",
        "import json, math",
        "import numpy as np",
        "import torch",
        "import matplotlib.pyplot as plt",
        "from torchspin import SpinSystem, Experiment, Options, pepper",
        "",
        "torch.set_default_dtype(torch.float64)",
        "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "STEPS, LR = 300, 0.05          # Adam steps and learning rate (in the sigmoid coordinates)",
        "",
        f"B = {arr(x)}",
        f"SPC = {arr(y)}",
        keep_line,
        f"BASELINE_ORDER = {order}      # polynomial fitted with the amplitudes (-1: none)",
        "EXP = Experiment(" + ", ".join(exp_items) + ")",
        "OPT = Options(device=DEVICE)",
        "# S = 1/2 without strain: second-order perturbation theory while fitting: it is faster, and torchspin's",
        "# matrix route can differ by a few % with several equivalent nuclei.",
        "# The best values are checked with an exact (matrix, gradient-free) simulation at the end.",
        "OPT_FAST = Options(device=DEVICE, Method='perturb2')",
        "",
        "# the model: components as on the page (g symmetry, line widths, strains, nuclei and their isotopologues)",
        f"MODEL = json.loads({json.dumps(json.dumps(comps))})",
        "# free parameters: id -> (start, lower, upper); A in MHz, widths in mT, HStrain and AStrain in MHz, D and E in cm^-1",
        "FREE = {",
    ]
    for i, pid in enumerate(free):
        lines.append(f"    {pid!r}: ({_fmt(x0[i], 8)}, {_fmt(lb[i], 8)}, {_fmt(ub[i], 8)}),   # {labels[pid]}")
    lines += ["}", "FIXED = {" + ", ".join(f"{pid!r}: {_fmt(v, 8)}" for pid, v in fixed.items() if not pid.endswith('.weight')) + "}",
              "CM1_TO_MHZ = 29979.2458", ""]
    lines += [
        "",
        "def expand(v, mode):",
        "    if mode == 'iso':",
        "        return torch.stack([v[0], v[0], v[0]])",
        "    if mode == 'axial':",
        "        return torch.stack([v[0], v[0], v[1]])",
        "    return torch.stack(v[:3])",
        "",
        "",
        "def component(k, c, P, exact=False):",
        "    \"\"\"The spectrum of component k at unit weight, summed over its isotopologues.\"\"\"",
        "    pre = f'c{k + 1}.'",
        "    n = {'iso': 1, 'axial': 2, 'rhombic': 3}[c['gmode']]",
        "    get = lambda name: P[pre + name]",
        "    zero = torch.zeros((), device=DEVICE)",
        "    base = dict(S=c['S'], g=expand([get(f'g{i}') for i in range(1, n + 1)], c['gmode']))",
        "    widths = torch.stack([get('lwG') if c['lw'] in ('gauss', 'voigt') else zero,",
        "                          get('lwL') if c['lw'] in ('lorentz', 'voigt') else zero])",
        "    base['lw' if c['lwtype'] == 'fwhm' else 'lwpp'] = widths",
        "    if c['strain']:",
        "        base['gStrain'] = expand([get(f'gs{i}') for i in range(1, n + 1)], c['gmode'])",
        "    if c['hstrain']:",
        "        base['HStrain'] = expand([get(f'hs{i}') for i in range(1, n + 1)], c['gmode'])",
        "    if c['zfs']:",
        "        base['D'] = torch.stack([get('D'), get('E')]) * CM1_TO_MHZ",
        "    A = []",
        "    for nuc in c['nuclei']:",
        "        na = {'iso': 1, 'axial': 2, 'rhombic': 3}[nuc['amode']]",
        "        A.append(expand([get(f\"n{nuc['id']}.A{i}\") for i in range(1, na + 1)], nuc['amode']))",
        "    if c['astrain']:   # A strain of the first nucleus (listed first), as EasySpin's AStrain",
        "        na = {'iso': 1, 'axial': 2, 'rhombic': 3}[c['astrain']]",
        "        astrain = expand([get(f'as{i}') for i in range(1, na + 1)], c['astrain'])",
        "    systems = []",
        "    for w, entries in c['isotopologues']:",
        "        nucs, rows = [], []",
        "        for j, entry in enumerate(entries):",
        "            for iso, scale in entry:",
        "                nucs.append(iso)",
        "                rows.append(A[j] * scale)",
        "        sysk = dict(base, weight=w)",
        "        if nucs:",
        "            sysk.update(Nucs=nucs, A=torch.stack(rows))",
        "        if c['astrain'] and entries and entries[0]:   # not where that nucleus has no spin",
        "            sysk['AStrain'] = astrain * abs(entries[0][0][1])",
        "            if c['strain']:",
        "                sysk['gAStrainCorr'] = c['gacorr']",
        "        systems.append(SpinSystem(**sysk))",
        "    fast = not exact and c['S'] == 0.5 and not (c['strain'] or c['hstrain'] or c['astrain'])",
        "    _, spc = pepper(systems, EXP, OPT_FAST if fast else OPT)",
        "    return spc.reshape(-1)",
        "",
        "",
        "names = list(FREE)",
        "lo = torch.tensor([FREE[q][1] for q in names], device=DEVICE)",
        "hi = torch.tensor([FREE[q][2] for q in names], device=DEVICE)",
        "start = torch.tensor([FREE[q][0] for q in names], device=DEVICE)",
        "frac = ((start - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)",
        "u = torch.log(frac / (1 - frac)).detach().requires_grad_(True)   # sigmoid(u) maps onto [lo, hi]",
        "data = torch.tensor(SPC, device=DEVICE)",
        "keep = torch.tensor(KEEP, device=DEVICE)",
        "t = torch.linspace(-1, 1, B.size, device=DEVICE)",
        "poly = [t ** i for i in range(BASELINE_ORDER + 1)]",
        "",
        "",
        "def model_curves(u, exact=False):",
        "    P = {q: lo[i] + (hi[i] - lo[i]) * torch.sigmoid(u[i]) for i, q in enumerate(names)}",
        "    P.update({q: torch.tensor(v, device=DEVICE) for q, v in FIXED.items()})",
        "    comps = [component(k, c, P, exact) for k, c in enumerate(MODEL)]",
        "    M = torch.stack(comps + poly, dim=1)",
        "    use = list(range(M.shape[1]))",
        "    for _ in range(len(comps)):     # amplitudes >= 0: a component that comes out negative is dropped",
        "        sol = torch.linalg.lstsq(M[keep][:, use], data[keep].unsqueeze(1)).solution.squeeze(1)",
        "        neg = [j for j, a in zip(use, sol) if j < len(comps) and a < 0]",
        "        if not neg:",
        "            break",
        "        use = [j for j in use if j not in neg]",
        "    coef = torch.zeros(M.shape[1], device=DEVICE).index_put((torch.tensor(use, device=DEVICE),), sol)",
        "    return P, comps, coef, M @ coef",
        "",
        "",
        "optimizer = torch.optim.Adam([u], lr=LR)",
        "schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=LR / 25)",
        "best = (math.inf, u.detach().clone())",
        "for step in range(STEPS):",
        "    optimizer.zero_grad()",
        "    _, _, _, fit = model_curves(u)",
        "    loss = ((fit - data)[keep] ** 2).mean()",
        "    loss.backward()",
        "    optimizer.step()",
        "    schedule.step()",
        "    if loss.item() < best[0]:",
        "        best = (loss.item(), u.detach().clone())",
        "    if step % 10 == 0 or step == STEPS - 1:",
        "        print(f'step {step:4d}   rmsd {math.sqrt(loss.item()):.5g}')",
        "",
        "with torch.no_grad():",
        "    P, comps, coef, fit = model_curves(best[1], exact=True)",
        "exact = math.sqrt(((fit - data)[keep] ** 2).mean().item())",
        "print(f'\\nbest rmsd {math.sqrt(best[0]):.5g} while fitting, {exact:.5g} with exact simulations')",
        "for q in names:",
        "    print(f'{q:12s} {P[q].item():.6g}')",
        "amps = coef[:len(MODEL)].cpu().numpy()",
        "for k in range(1, len(MODEL)):",
        "    print(f'weight of component {k + 1} relative to 1: {amps[k] / amps[0]:.4g}')",
        "",
        "plt.plot(B, SPC, 'k', label='data')",
        "plt.plot(B, fit.cpu().numpy(), 'r', label='torchspin fit')",
        "plt.plot(B, SPC - fit.cpu().numpy() + 1.1 * SPC.min() - (SPC - fit.cpu().numpy()).max(), color='0.5', label='residual')",
        "plt.xlabel('Magnetic field (mT)')",
        "plt.legend()",
        "plt.show()",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the automatic fit
# A faster route than esfit for the same model (simulations are still easyspyn.pepper):
#  * each component's spectrum is cached; when only its line widths change, the cached unbroadened powder pattern is
#    convolved again (what pepper does itself for anisotropic spectra without strain), which takes milliseconds
#  * the component weights, the overall scale and a fitted baseline are linear: they are solved exactly (non-negative
#    least squares) at every step instead of being searched for, as the Mossbauer fitter does with its areas
#  * S = 1/2 components are simulated with pepper's second-order perturbation theory (Opt.Method 'perturb2') while
#    searching: 7 to 25 times faster than the matrix method, exact without nuclei and within about 0.2 % with them; the
#    last refining step uses the exact matrix method whenever a component has nuclei or S > 1/2
#  * a global start: quasi-random (Sobol) points over the +/- ranges, on a coarser field axis and orientation grid
#  * then trust-region least squares (scipy) from the best starts, first coarse, then on the full data with pepper's
#    default grid; the Jacobian is taken by finite differences with steps set by each parameter's range
from easyspyn.lineshapes import convspec as _convspec
from easyspyn.processing import fieldmod as _fieldmod

COARSE_GRID = [10, 2]
FULL_GRID = None   # pepper's default, [19, 4]


def _fwhm(s):
    """[Gaussian, Lorentzian] FWHM in mT of a system's lw or lwpp."""
    if "lw" in s:
        g, l = (list(s["lw"]) + [0.0])[:2]
        return float(g), float(l)
    g, l = (list(s.get("lwpp", [0.0, 0.0])) + [0.0])[:2]
    return float(g) * math.sqrt(2 * math.log(2)), float(l) * math.sqrt(3)


def _broaden(s0, x, fg, fl, harmonic, mod):
    """pepper's own last steps: convolution with the Lorentzian and Gaussian line shapes (FWHM fg, fl in mT), the
    derivative, and field modulation. Matches pepper exactly for spectra it builds by projection."""
    dx = x[1] - x[0]
    fg = fg if fg == 0 else max(fg, 2.05 * dx)
    fl = fl if fl == 0 else max(fl, 2.05 * dx)
    conv = 0 if mod > 0 else harmonic
    hl, hg = (conv, 0) if fl > 0 else (0, conv)
    spec = s0[None, :]
    exceeds = spec[0, 0] != 0 or spec[0, -1] != 0
    npad = int(round(max(fg, fl) / dx * 3)) if exceeds else 0
    if npad:
        spec = np.hstack([np.repeat(spec[:, :1], npad, 1), spec, np.repeat(spec[:, -1:], npad, 1)])
    for f, h, a in ((fl, hl, 0), (fg, hg, 1)):
        if f > 0:
            spec = _convspec(spec, dx, f, h, a, 0.0)
    if npad:
        spec = spec[:, npad:npad + x.size]
    out = np.asarray(spec[0], dtype=float)
    return _fieldmod(x, out, mod, harmonic) if mod > 0 else out


def _bin(x, y, n):
    """Average y into n bins along x (the coarse axis of the first stages)."""
    if x.size <= n:
        return x, y
    edges = np.linspace(0, x.size, n + 1).astype(int)
    xb = np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    yb = np.array([y[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    xu = np.linspace(xb[0], xb[-1], n)
    return xu, np.interp(xu, xb, yb)


class _Engine:
    """The model of the page on one field axis: spectra of the components (cached), linear amplitudes, residuals."""

    def __init__(self, model, exp, fo, base_vals, free, x, data, mask, grid, counter, exact=False):
        self.model, self.exp, self.base, self.free = model, exp, base_vals, free
        self.x, self.data, self.mask = x, data, mask
        self.e = _experiment(exp, x)
        self.harmonic = self.e["Harmonic"]
        self.mod = float(self.e.get("ModAmp", 0) or 0)
        self.opt = {"GridSize": grid} if grid else _sim_options(exp)
        order = fo.get("baseline")
        self.order = None if order in (None, "", "none") else int(order)
        self.counter = counter
        self.structure = None    # (sigma in points, weight): adds the high-pass part of the residual (search only)
        self.cache = {}
        self.correction = None   # per component: exact minus perturbation-theory spectrum, added to each simulation
        ncomp = len(model["components"])
        # which component weights are solved (ticked "fit"), and which are fixed
        self.solved = [True] + [bool(model["params"].get(f"c{k}.weight", {}).get("fit")) for k in range(2, ncomp + 1)]
        self.fast, self.perturb = [], []
        for c in model["components"]:
            nuclei = any(n.get("iso") for n in c.get("nuclei") or [])
            # exact (matrix) spectra only where they stay affordable: up to 32 nuclear spin states (e.g. one Cu and one
            # 14N, or one Co); beyond that second-order perturbation theory is kept (exact would take minutes each)
            self.perturb.append(_S(c) == 0.5 and (not exact or not nuclei or _nuclear_states(c) > 32))
            aniso = _gm(c) != "iso" or any(n.get("iso") and n.get("amode", "iso") != "iso" for n in c.get("nuclei") or [])
            aniso = aniso or bool(c.get("zfs") and _S(c) > 0.5)
            self.fast.append(aniso and not c.get("strain") and not c.get("hstrain") and _astrain_index(c) is None)
        t = np.linspace(-1, 1, x.size)
        self.poly = [t ** i for i in range(self.order + 1)] if self.order is not None else []

    def values(self, pvec):
        v = dict(self.base)
        v.update({pid: float(val) for pid, val in zip(self.free, pvec)})
        return v

    def component(self, k, v):
        """The spectrum of component k (0-based) at weight 1."""
        sysk = dict(_systems(self.model, v)[k])
        sysk.pop("weight", None)
        if self.fast[k]:
            fg, fl = _fwhm(sysk)
            bare = {a: b for a, b in sysk.items() if a not in ("lwpp", "lw")}
            key = (k, "s0", json.dumps(bare, sort_keys=True, default=str))
            s0 = self.cache.get(key)
            if s0 is None:
                self.counter["sims"] += 1
                s0 = _pepper(bare, dict(self.e, Harmonic=0, ModAmp=0), self._opt(k))
                self._store(key, s0)
            spec = _broaden(s0, self.x, fg, fl, self.harmonic, self.mod)
        else:
            key = (k, "full", json.dumps(sysk, sort_keys=True, default=str))
            spec = self.cache.get(key)
            if spec is None:
                self.counter["sims"] += 1
                spec = _pepper(sysk, self.e, self._opt(k))
                self._store(key, spec)
        if self.correction is not None and self.correction[k] is not None:
            spec = spec + self.correction[k]
        return spec

    def _opt(self, k):
        return dict(self.opt, Method="perturb2") if self.perturb[k] else self.opt

    def _store(self, key, value):
        if len(self.cache) > 400:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = value

    def columns(self, v):
        """The design matrix: one column per solved weight (fixed-weight components folded into component 1's),
        then the baseline polynomial."""
        comps = [self.component(k, v) for k in range(len(self.model["components"]))]
        cols = []
        first = comps[0].copy()
        for k in range(1, len(comps)):
            if not self.solved[k]:
                first = first + max(0.0, v.get(f"c{k + 1}.weight", 1.0)) * comps[k]
        cols.append(first)
        for k in range(1, len(comps)):
            if self.solved[k]:
                cols.append(comps[k])
        return comps, np.column_stack(cols + self.poly)

    def solve(self, v):
        """Amplitudes (>= 0) and baseline coefficients by linear least squares on the points in the mask."""
        from scipy.optimize import lsq_linear
        comps, M = self.columns(v)
        nc = M.shape[1] - len(self.poly)
        A, d = M[self.mask], self.data[self.mask]
        norms = np.linalg.norm(A, axis=0)
        norms[norms == 0] = 1
        lb = np.r_[np.zeros(nc), np.full(len(self.poly), -np.inf)]
        sol = lsq_linear(A / norms, d, bounds=(lb, np.full(M.shape[1], np.inf)), method="bvls")
        coef = sol.x / norms
        return comps, M, coef

    def residuals(self, pvec):
        self.counter["evals"] += 1
        v = self.values(pvec)
        _, M, coef = self.solve(v)
        r = M @ coef - self.data
        if self.structure is not None:
            # resolved structure counts as much as the envelope: a broad, averaged spectrum misses all of it
            from scipy.ndimage import gaussian_filter1d
            sig, lam = self.structure
            r = np.r_[r[self.mask], lam * (r - gaussian_filter1d(r, sig, mode="nearest"))[self.mask]]
        else:
            r = r[self.mask]
        self.counter["last_r"] = r
        return r

    def curves(self, v):
        comps, M, coef = self.solve(v)
        nc = M.shape[1] - len(self.poly)
        amps = self.amplitudes(coef)
        total = M @ coef
        fitbase = M[:, nc:] @ coef[nc:] if self.poly else np.zeros_like(total)
        return {"x": self.x, "total": total, "components": [a * c for a, c in zip(amps, comps)],
                "residual": self.data - total, "fitbase": fitbase, "mask": self.mask, "coef": coef, "M": M,
                "rmsd": float(np.sqrt(np.mean((self.data - total)[self.mask] ** 2)))}

    def amplitudes(self, coef):
        """The scale of each component in the fit (component 1 first), from the solved coefficients."""
        amps, j = [coef[0]], 1
        for k in range(1, len(self.model["components"])):
            if self.solved[k]:
                amps.append(coef[j])
                j += 1
            else:
                amps.append(coef[0] * max(0.0, self.base.get(f"c{k + 1}.weight", 1.0)))
        return amps


def _jacobian_fn(engine, lb, ub, rel):
    span = np.maximum(ub - lb, 1e-12)

    def jac(pvec):
        r0 = engine.counter.get("last_r")
        if r0 is None or r0.size == 0:
            r0 = engine.residuals(pvec)
        J = np.empty((r0.size, pvec.size))
        for i in range(pvec.size):
            h = rel * span[i]
            q = pvec.copy()
            if q[i] + h > ub[i]:
                h = -h
            q[i] += h
            J[:, i] = (engine.residuals(q) - r0) / h
        engine.residuals(pvec)  # leave last_r at pvec
        return J
    return jac


class _AutoRun:
    """Shared state of one automatic fit: the data on the full and the coarse axis, the clock, the progress frames."""

    def __init__(self, p):
        self.p, self.exp, self.fo = p, p["exp"], p.get("fit") or {}
        self.x_full, self.d_full = _proc["x"], _proc["y"]
        self.exclude = self.fo.get("exclude") or []
        self.mask_full = ~_in_ranges(self.x_full, self.exclude)
        self.counter = {"evals": 0, "sims": 0, "t0": time.perf_counter(), "last": 0.0}
        self.stages = []
        seconds = _num(self.fo.get("maxTime"))
        self.deadline = self.counter["t0"] + seconds if seconds and seconds > 0 else None
        seed = self.fo.get("seed")
        self.seed = None if seed in (None, "") else int(seed)
        self.best = None
        # resolved hyperfine structure in the spectrum: its spacings seed the couplings, and the search weighs it
        try:
            d = self.d_full if int(_num(self.exp.get("harmonic"), 1)) != 0 else np.gradient(self.d_full, self.x_full)
            self.ripples = [] if self.fo.get("structure") in (False, "off") else _ripples(self.x_full, d, _num(self.exp.get("mwFreq")))
        except Exception:
            self.ripples = []

    def out_of_time(self):
        return self.deadline is not None and time.perf_counter() > self.deadline

    def elapsed(self):
        return time.perf_counter() - self.counter["t0"]

    def note(self, text):
        if self.fo.get("algorithm") == "adam":
            text = text.replace("least squares", "gradient descent (Adam)")
        self.stages.append(f"{text}; {self.elapsed():.1f} s, {self.counter['sims']} simulations")

    def problem(self, model):
        """The free (nonlinear) parameters of a model with their bounds and start values; the weights are linear."""
        ids = _ids(model)
        base_vals = _values(model)
        free_all, lb, ub, x0 = _bounds(model, ids)
        keep = np.array([not pid.endswith(".weight") for pid in free_all], dtype=bool)
        free = [pid for pid, k in zip(free_all, keep) if k]
        linear = [pid for pid in ids if pid.endswith(".weight") and model["params"][pid].get("fit")]
        if not free and not linear:
            raise ValueError("no parameter is free: tick 'fit' for at least one, with a range above zero")
        prob = {"model": model, "ids": ids, "base": base_vals, "free": free, "linear": linear,
                "lb": np.asarray(lb, float)[keep], "ub": np.asarray(ub, float)[keep], "x0": np.asarray(x0, float)[keep]}
        # line widths and strains are scales: searched from zero to at least three times the start value, whatever the
        # +/- range, since a wrong width is the usual reason a fit settles in the wrong valley
        for i, pid in enumerate(free):
            if SCALES.search(pid):
                prob["lb"][i] = 0.0
                prob["ub"][i] = max(prob["ub"][i], 3 * abs(prob["x0"][i]))
        # the coarse axis: about 4 points per smallest line width (at least 512, at most 2048 points)
        fw = []
        for c, sysk in zip(model["components"], _systems(model, base_vals)):
            fg, fl = _fwhm(sysk)
            fw.append(max(fg, fl))
        for i, pid in enumerate(free):
            if pid.endswith((".lwG", ".lwL")):
                c = model["components"][int(pid[1:pid.index(".")]) - 1]
                factor = 1.0 if c.get("lwtype") == "fwhm" else (math.sqrt(3) if pid.endswith("L") else 1.18)
                fw.append(max(prob["lb"][i], 0.25 * prob["x0"][i]) * factor)
        wmin = max(0.05, min([w for w in fw if w > 0] or [1.0]))
        span = self.x_full[-1] - self.x_full[0]
        n_coarse = int(min(self.x_full.size, 2048, max(512, math.ceil(4 * span / wmin))))
        prob["x_c"], prob["d_c"] = _bin(self.x_full, self.d_full, n_coarse)
        prob["mask_c"] = ~_in_ranges(prob["x_c"], self.exclude)
        return prob

    def engine(self, prob, coarse, grid, exact=False):
        x, d, m = (prob["x_c"], prob["d_c"], prob["mask_c"]) if coarse else (self.x_full, self.d_full, self.mask_full)
        return _Engine(prob["model"], self.exp, self.fo, prob["base"], prob["free"], x, d, m, grid, self.counter, exact)

    def fun(self, eng, stage, prob):
        """The residuals of eng, sending a progress frame (the best values of the stage so far) now and then."""
        def f(pvec):
            r = eng.residuals(pvec)
            cost = float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0
            # the best values of the current stage (its engine), shown on the page and kept if the fit is stopped
            if self.best is None or self.best["eng"] is not eng or cost < self.best["cost"]:
                self.best = {"cost": cost, "p": np.array(pvec, float), "eng": eng}
            now = time.perf_counter()
            if POST is not None and now - self.counter["last"] > 0.35:
                self.counter["last"] = now
                c = eng.curves(eng.values(self.best["p"]))
                POST({"type": "progress", "stage": stage, "nEvals": self.counter["evals"], "nSims": self.counter["sims"],
                      "elapsed": now - self.counter["t0"], "rmsd": c["rmsd"],
                      "gmodes": [cc.get("gmode", "rhombic") for cc in prob["model"]["components"]],
                      "values": {pid: float(val) for pid, val in zip(prob["free"], self.best["p"])}, "curves": _public(c)})
            return r
        return f

    def lsq(self, eng, prob, start, stage, nfev, tol=1e-5, rel=None, lb=None, ub=None):
        """A local fit from start: trust-region least squares, or gradient descent (Adam) when that method is chosen."""
        from scipy.optimize import least_squares
        lb = prob["lb"] if lb is None else lb
        ub = prob["ub"] if ub is None else ub
        rel = rel or (5e-3 if eng.x.size < self.x_full.size else 1e-3)
        if self.fo.get("algorithm") == "adam":
            return self.adam(eng, prob, start, stage.replace("least squares", "gradient descent"), nfev, tol, rel, lb, ub)
        sol = least_squares(self.fun(eng, stage, prob), np.clip(start, lb, ub), jac=_jacobian_fn(eng, lb, ub, rel),
                            bounds=(lb, ub), method="trf", x_scale=np.maximum(ub - lb, 1e-12), max_nfev=nfev,
                            ftol=tol, xtol=tol)
        return sol

    def adam(self, eng, prob, start, stage, steps, tol, rel, lb, ub):
        """Projected gradient descent with Adam (the optimizer torchspin's examples fit with), on the parameters scaled
        to their ranges. The gradient of 1/2 sum r^2 is J^T r, with J by finite differences (no autograd in the
        browser). The learning rate falls from 0.05 to 0.002 of each range; the best point is returned."""
        from types import SimpleNamespace
        span = np.maximum(ub - lb, 1e-12)
        fun, jac = self.fun(eng, stage, prob), _jacobian_fn(eng, lb, ub, rel)
        u = (np.clip(start, lb, ub) - lb) / span
        m = np.zeros_like(u)
        v = np.zeros_like(u)
        b1, b2, eps = 0.9, 0.999, 1e-12
        best = None
        stall = 0
        n = 0
        for t in range(1, int(steps) + 1):
            if self.out_of_time():
                break
            q = lb + u * span
            r = fun(q)
            J = jac(q)
            n += 1
            loss = 0.5 * float(r @ r)
            # stop after 12 steps without a gain of at least tol (relative)
            stall = 0 if best is None or loss < best[0] * (1 - tol) else stall + 1
            if best is None or loss < best[0]:
                best = (loss, q.copy(), r.copy(), J.copy())
            if stall >= 12:
                break
            grad = (J.T @ r) * span            # in the scaled coordinates
            gnorm = np.linalg.norm(grad)
            if gnorm == 0:
                break
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad ** 2
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            lr = 0.002 + 0.048 * 0.5 * (1 + math.cos(math.pi * min(1.0, t / max(steps, 1))))
            u = np.clip(u - lr * mh / (np.sqrt(vh) + eps), 0.0, 1.0)
        if best is None:
            q = np.clip(start, lb, ub)
            r = fun(q)
            best = (0.5 * float(r @ r), q, r, jac(q))
        return SimpleNamespace(x=best[1], fun=best[2], jac=best[3], nfev=n)

    def cost(self, eng, prob, pvec, stage="global search"):
        r = self.fun(eng, stage, prob)(pvec)
        return float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0

    def structure_term(self, eng, period):
        """(sigma in points, weight) of the high-pass residual term: features narrower than about the spacing, weighted
        so that they count as much as the whole spectrum."""
        from scipy.ndimage import gaussian_filter1d
        sig = period / float(eng.x[1] - eng.x[0])
        hp = eng.data - gaussian_filter1d(eng.data, sig, mode="nearest")
        lam = float(min(10.0, np.linalg.norm(eng.data[eng.mask]) / max(np.linalg.norm(hp[eng.mask]), 1e-300)))
        return sig, lam

    def search(self, prob, global_search=True, n_starts=6, label=""):
        """Global search and local refining on the coarse axis. Returns (values, rmsd on the coarse axis)."""
        from scipy.stats import qmc
        free, lb, ub, x0 = prob["free"], prob["lb"], prob["ub"], prob["x0"]
        coarse = self.engine(prob, True, COARSE_GRID)
        if not free:
            return x0.copy(), self.cost(coarse, prob, x0)
        npar = len(free)
        couplings = [i for i, pid in enumerate(free) if COUPLING.search(pid)]
        widths = [i for i, pid in enumerate(free) if pid.endswith((".lwG", ".lwL"))]
        seeds_A, period = [], None
        if self.ripples and couplings:
            # the search weighs the high-pass part of the residual (features narrower than about the spacing) as
            # much as the whole, and starts also from couplings at the measured spacings, with narrow lines
            period = self.ripples[0]["period"]
            coarse.structure = self.structure_term(coarse, period)
            seeds_A = sorted({round(r["A"], 1) for r in self.ripples[:3]})
            for i in couplings:     # a range that does not reach a measured spacing is extended to it
                if seeds_A[-1] > ub[i]:
                    ub[i] = prob["ub"][i] = 1.3 * seeds_A[-1]
            self.note(f"{label}Resolved structure: spacing{'s' if len(seeds_A) > 1 else ''} "
                      + ", ".join(f"{r['period']:.2f} mT near {r['field']:.0f} mT (about {r['A']:.0f} MHz)" for r in self.ripples[:3])
                      + "; the search weighs it")
        width = np.maximum(ub - lb, 1e-12)
        # 1. the start values and quasi-random (Sobol) points over the ranges; fewer when a simulation is slow (strains,
        #    which cannot reuse a powder pattern): the search is given about 6 s
        t1 = time.perf_counter()
        starts = [(self.cost(coarse, prob, x0), x0.copy())]
        dt = max(time.perf_counter() - t1, 1e-4)
        n_samples = int(min(320, 28 * npar + 40, max(32, 6.0 / dt))) if global_search and self.fo.get("global") is not False else 0
        if dt > 0.05:
            n_starts = min(n_starts, 3)
        if n_samples:
            sob = qmc.Sobol(d=npar, scramble=True, seed=self.seed)
            pts = qmc.scale(sob.random(2 ** int(math.ceil(math.log2(n_samples)))), lb, ub)[:n_samples]
            for q in pts:
                if self.out_of_time():
                    break
                starts.append((self.cost(coarse, prob, q), q))
            self.note(f"{label}Global search:   {len(starts)} starting points (coarse: {prob['x_c'].size} points, grid "
                      f"{COARSE_GRID})")
        starts.sort(key=lambda t: t[0])
        if seeds_A:
            # each measured spacing as each free coupling, from the start values and the best few points so far
            base_pts = [q for _, q in starts[:4]]
            seeded = []
            for a in seeds_A:
                for i in couplings:
                    for q0 in base_pts:
                        if self.out_of_time():
                            break
                        q = q0.copy()
                        q[i] = min(max(a, lb[i]), ub[i])
                        for j in widths:
                            q[j] = min(q[j], max(lb[j], 0.4 * period))
                        seeded.append((self.cost(coarse, prob, q), q))
            starts = sorted(starts + seeded, key=lambda t: t[0])
        # distinct starts: each differs from those already taken by more than 10 % of a range in some parameter
        picked = []
        for cst, q in starts:
            if all(np.max(np.abs(q - r) / width) > 0.1 for _, r in picked):
                picked.append((cst, q))
            if len(picked) == n_starts:
                break
        # 2. a few least-squares steps from each start (enough to fall into its valley), then the best two to the end
        short = []
        for _, q in picked:
            if self.out_of_time():
                break
            try:
                sol = self.lsq(coarse, prob, q, "least squares (coarse, short)", 3 * npar + 6 if len(picked) > 2 else 12 * npar + 20)
                short.append((float(np.sqrt(np.mean(sol.fun ** 2))), sol.x))
            except Exception:
                continue
        short.sort(key=lambda t: t[0])
        results = []
        for cst, q in short[:2] if len(picked) > 2 else []:
            if self.out_of_time():
                break
            try:
                sol = self.lsq(coarse, prob, q, "least squares (coarse)", 12 * npar + 20)
                results.append((float(np.sqrt(np.mean(sol.fun ** 2))), sol.x))
            except Exception:
                continue
        results = sorted(results + short, key=lambda t: t[0]) or [starts[0]]
        cost, pbest = results[0]
        self.note(f"{label}Coarse refining: least squares from {len(picked)} start{'s' if len(picked) != 1 else ''}"
                  + (", the best two to convergence" if len(picked) > 2 else ""))
        return pbest, cost

    def refine(self, prob, pvec):
        """Least squares on the full data with pepper's default grid, wider ranges for parameters at their edges, and an
        exact (matrix) polish where perturbation theory was approximate. Returns (pvec, engine, sol, lb, ub, widened)."""
        free = prob["free"]
        lb, ub = prob["lb"].copy(), prob["ub"].copy()
        # strained components (no powder pattern to reuse) are refined on the coarse orientation grid, and corrected
        # below by their difference from the full grid, like perturbation theory from the exact spectra
        strained = [not f and (c.get("strain") or c.get("hstrain") or _astrain_index(c) is not None)
                    for f, c in zip(self.engine(prob, True, COARSE_GRID).fast, prob["model"]["components"])]
        fine = self.engine(prob, False, COARSE_GRID if any(strained) else FULL_GRID)
        exact = self.engine(prob, False, FULL_GRID, exact=True)
        if self.fo.get("structure") == "fit" and self.ripples and any(COUPLING.search(q) for q in free):
            # the user's choice: resolved structure weighs as much as the whole spectrum to the end, not only in the search
            fine.structure = self.structure_term(fine, self.ripples[0]["period"])
            self.stages.append("Resolved structure weighed in the whole fit (the rmsd reported is that of the spectrum).")
        differs = [a != b or fine.opt != exact.opt for a, b in zip(exact.perturb, fine.perturb)]
        needs_exact = any(differs)
        sol = None
        widened = []
        if free and not self.out_of_time():
            sol = self.lsq(fine, prob, pvec, "least squares (full)", 15 * len(free) + 20, tol=1e-7)
            pvec = sol.x
            self.note(f"Final refining:  least squares on all {self.x_full.size} points ({sol.nfev} steps)")
            # a parameter that ended at the edge of its range (not at zero for widths, strains): widen that side by
            # half the range and refine again, at most twice
            for _round in range(2 if self.fo.get("widen", True) else 0):
                edge = _widen(free, lb, ub, pvec, 1e-4)
                if not edge or self.out_of_time():
                    break
                widened += [pid for pid in edge if pid not in widened]
                sol = self.lsq(fine, prob, pvec, "least squares (wider ranges)", 6 * len(free) + 6, tol=1e-6, lb=lb, ub=ub)
                pvec = sol.x
                self.note(f"Wider ranges:    {', '.join(_label(prob['model'], q, self.p.get('names')) for q in edge)} "
                          f"reached the edge; refined again ({sol.nfev} steps)")
            if needs_exact and not self.out_of_time():
                # exact spectra cost far more than perturbation theory with several nuclei: take the difference
                # (exact - perturbation) at the current values, refit the fast model with that difference added, and
                # repeat once; two or three exact simulations per component instead of hundreds
                steps = 0
                for _it in range(2):
                    if self.out_of_time():
                        break
                    v = fine.values(pvec)
                    fine.correction = None
                    fine.correction = [exact.component(k, v) - fine.component(k, v) if differs[k] else None
                                       for k in range(len(prob["model"]["components"]))]
                    sol = self.lsq(fine, prob, pvec, "least squares (exact correction)", 3 * len(free) + 6, tol=1e-6, lb=lb, ub=ub)
                    steps += sol.nfev
                    moved = np.max(np.abs(sol.x - pvec) / np.maximum(ub - lb, 1e-12))
                    pvec = sol.x
                    if moved < 1e-3:
                        break
                what = []
                if any(a != b for a, b in zip(exact.perturb, fine.perturb)):
                    what.append("matrix diagonalization")
                if any(st for st in strained):
                    what.append("the full orientation grid")
                self.note(f"Exact polish:    {' and '.join(what)} at the solution, the faster model corrected by the "
                          f"difference ({steps} steps)")
        elif free:
            self.stages.append("Time limit reached before the final refining: the best coarse values are reported.")
        return pvec, (exact if needs_exact else fine), sol, lb, ub, widened


def _widen(free, lb, ub, pvec, tol):
    """Widen (in place) the side of each range where a parameter ended, by half the range (the upper bound of widths
    and strains triples; they stay >= 0; a width, strain or coupling that ended at zero is left there). Returns the ids widened."""
    edge = []
    for i, pid in enumerate(free):
        w = ub[i] - lb[i]
        if pvec[i] >= ub[i] - tol * w:
            # widths and strains are scales: their upper bound triples, other ranges grow by half
            ub[i] = 3 * ub[i] if SCALES.search(pid) and ub[i] > 0 else ub[i] + w / 2
            edge.append(pid)
        elif pvec[i] <= lb[i] + tol * w and not (POSITIVE.search(pid) and lb[i] <= 0) \
                and not (COUPLING.search(pid) and abs(lb[i]) <= 1e-9):
            lb[i] -= w / 2
            if POSITIVE.search(pid):
                lb[i] = max(lb[i], 0.0)
            edge.append(pid)
    return edge


def _with_symmetry(model, v, k, sym, pair=None):
    """A copy of the model with component k (0-based) set to g symmetry sym, its g (and strain) parameters taken from
    the rhombic values v: averaged over the pair that becomes g_perp (axial) or over all three (iso)."""
    import copy
    m = copy.deepcopy(model)
    c = m["components"][k]
    pre = f"c{k + 1}."
    old = {pid: q for pid, q in m["params"].items() if pid.startswith(pre)}
    c["gmode"] = sym
    groups = {"iso": [[0, 1, 2]], "axial": [list(pair), [i for i in range(3) if i not in pair]], "rhombic": [[0], [1], [2]]}[sym]
    for tag in ("g", "gs", "hs"):
        if tag != "g" and not c.get({"gs": "strain", "hs": "hstrain"}[tag]):
            continue
        src = [old.get(pre + f"{tag}{i + 1}") for i in range(3)]
        vals = [v.get(pre + f"{tag}{i + 1}", src[i]["value"] if src[i] else 0.0) for i in range(3)]
        for i in range(1, 4):
            m["params"].pop(pre + f"{tag}{i}", None)
        for j, grp in enumerate(groups, start=1):
            q = dict(src[grp[0]] or {"fit": True, "vary": 0.05})
            q["value"] = float(np.mean([vals[i] for i in grp]))
            q["vary"] = max((src[i] or {}).get("vary", 0) or 0 for i in grp)
            m["params"][pre + f"{tag}{j}"] = q
    return m


def _symmetry_guess(model, v, k, freq):
    """'iso', 'axial' (with the pair of g values that is g_perp) or 'rhombic' for component k of a rhombic fit: two
    principal g values count as equal when their resonance fields are closer than half the line width."""
    pre = f"c{k + 1}."
    g = [v[pre + f"g{i}"] for i in range(1, 4)]
    B = [G_FACTOR * freq / gi for gi in g]
    sysk = _systems(model, v)[k]
    fg, fl = _fwhm(sysk)
    w = math.hypot(fg, fl)
    if sysk.get("gStrain"):
        w = math.hypot(w, max(Bi * gs / gi for Bi, gs, gi in zip(B, sysk["gStrain"], g)) * 2.3548)
    order = sorted(range(3), key=lambda i: B[i])
    d1, d2 = B[order[1]] - B[order[0]], B[order[2]] - B[order[1]]
    tol = 0.5 * max(w, 1e-6)
    pair = tuple(sorted((order[0], order[1]) if d1 < d2 else (order[1], order[2])))   # the closest two
    if d1 < tol and d2 < tol:
        return "iso", pair, (d1, d2, w)
    if d1 < tol or d2 < tol:
        return "axial", pair, (d1, d2, w)
    return "rhombic", pair, (d1, d2, w)


def _merged(prob, pvec):
    v = dict(prob["base"])
    v.update({pid: float(val) for pid, val in zip(prob["free"], pvec)})
    return v


def cmd_autofit(p):
    if _proc is None:
        raise ValueError("open a spectrum first")
    import copy
    run = _AutoRun(p)
    model = copy.deepcopy(p["model"])
    exp, fo = run.exp, run.fo
    freq = float(exp["mwFreq"])
    # g symmetry is detected only where some g value is fitted: with all of them held, they stay as given (rhombic)
    auto = [k for k, c in enumerate(model["components"]) if c.get("gmode") == "auto"
            and any(q.get("fit") and float(q.get("vary") or 0) > 0
                    for pid, q in model["params"].items() if re.match(rf"^c{k + 1}\.g\d$", pid))]
    chosen = {}
    start_known = False
    if auto:
        # the g symmetry of 'auto' components, from a quick probe: the model with those components rhombic and without
        # their nuclei and strains (both go into wider lines). Where two principal values are closer than half a line
        # width, the axial (or isotropic) model is fitted too and kept unless its fit is more than 3 % worse.
        probe = copy.deepcopy(model)
        for k in auto:
            c = probe["components"][k]
            c["gmode"] = "rhombic"
            if c.get("nuclei") or c.get("strain") or c.get("hstrain") or c.get("astrain"):
                c["nuclei"], c["strain"], c["hstrain"], c["astrain"] = [], False, False, False
                for tag in ("lwG", "lwL"):
                    q = probe["params"].get(f"c{k + 1}.{tag}")
                    if q:   # free in the probe even when held fixed in the fit: they stand in for the nuclei and strains
                        q["fit"] = True
                        q["vary"] = max(float(q.get("vary") or 0), 3 * abs(float(q["value"])) + 2)
        prob_p = run.problem(probe)
        pp, cp = run.search(prob_p, label="Probe (rhombic g, no nuclei or strains): ")
        vp = _merged(prob_p, pp)
        pairs = {}
        for k in auto:
            sym, pair, (d1, d2, w) = _symmetry_guess(prob_p["model"], vp, k, freq)
            pairs[k] = pair
            verdict = "rhombic"
            for s2 in {"iso": ["iso", "axial"], "axial": ["axial"], "rhombic": []}[sym]:
                prob2 = run.problem(_with_symmetry(prob_p["model"], vp, k, s2, pair))
                p2, c2 = run.search(prob2, global_search=False, n_starts=1, label=f"Probe ({s2} g): ")
                if c2 <= cp * 1.03:
                    prob_p, pp, cp, verdict = prob2, p2, min(cp, c2), s2
                    vp = _merged(prob_p, pp)
                    break
            chosen[k] = verdict
            who = _label(prob_p["model"], f"c{k + 1}.g1", p.get("names")).split(", ", 1)[1]
            run.stages.append(f"g symmetry, {who}: {verdict} (principal resonance fields {d1:.2f} and {d2:.2f} mT "
                              f"apart, line width {w:.2f} mT)")
        # the model with the chosen symmetries (strains paired up like the g values), its g values from the probe
        for k in auto:
            model["components"][k]["gmode"] = "rhombic"
            model = _with_symmetry(model, {pid: float(q["value"]) for pid, q in model["params"].items()}, k, chosen[k], pairs[k])
            for pid, q in model["params"].items():
                if re.match(rf"^c{k + 1}\.g\d$", pid) and pid in vp:
                    q["value"] = float(vp[pid])
        # without nuclei or strains in those components the probe was the model itself: its other values are kept too
        start_known = all(not (c.get("nuclei") or c.get("strain") or c.get("hstrain") or c.get("astrain"))
                          for c in (model["components"][k] for k in auto))
        if start_known:
            for pid in _ids(model):
                if pid in vp:
                    model["params"][pid]["value"] = float(vp[pid])
    prob = run.problem(model)
    if start_known:
        pvec, cost = prob["x0"].copy(), float("inf")
    else:
        pvec, cost = run.search(prob)
    # parameters that ended at the edge of their range on the coarse axis: widen those ranges and search again
    # (the answer may lie in another valley once the range is larger)
    early = []
    for _round in range(2 if fo.get("widen", True) and prob["free"] else 0):
        edge = _widen(prob["free"], prob["lb"], prob["ub"], pvec, 2e-3)
        if not edge or run.out_of_time():
            break
        early += [q for q in edge if q not in early]
        prob["x0"] = pvec.copy()
        p2, c2 = run.search(prob, n_starts=4, label="Wider ranges (" + ", ".join(
            _label(prob["model"], q, p.get("names")) for q in edge) + "): ")
        pvec = p2 if c2 < cost or not np.isfinite(cost) else pvec
        cost = min(cost, c2) if np.isfinite(cost) else c2
    model = prob["model"]
    free, linear, base_vals = prob["free"], prob["linear"], prob["base"]
    pvec, fine, sol, lb, ub, widened = run.refine(prob, pvec)
    widened = early + [q for q in widened if q not in early]
    counter, stages, d_full, x0 = run.counter, run.stages, run.d_full, prob["x0"]
    v = fine.values(pvec)
    c = fine.curves(v)
    elapsed = time.perf_counter() - counter["t0"]

    # uncertainties: covariance s^2 (J^T J)^-1 of the nonlinear parameters at the solution, the linear ones held at
    # their optimum; the weights' from the linear problem with the nonlinear ones held
    N = int(fine.mask.sum())
    resid = c["residual"][fine.mask]
    table, corr = {}, None
    ssr = float(resid @ resid)
    if free:
        J = sol.jac if sol is not None else _jacobian_fn(fine, lb, ub, 1e-3)(pvec)
        dof = max(1, N - len(free) - c["M"].shape[1])
        s2 = ssr / dof
        try:
            cov = np.linalg.pinv(J.T @ J) * s2
            std = np.sqrt(np.clip(np.diag(cov), 0, None))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = (cov / np.outer(std, std)).tolist() if len(free) > 1 else None
        except np.linalg.LinAlgError:
            std = np.full(len(free), np.nan)
        for i, pid in enumerate(free):
            val = float(pvec[i])
            # a width, strain or coupling that went to zero ended at its natural floor, not at the edge of a range
            floor = abs(lb[i]) <= 1e-9 and (POSITIVE.search(pid) or COUPLING.search(pid))
            if floor and abs(val) <= 1e-6 * (ub[i] - lb[i]):
                val = 0.0
            at = (abs(val - lb[i]) <= 1e-4 * (ub[i] - lb[i]) and not floor) or abs(val - ub[i]) <= 1e-4 * (ub[i] - lb[i])
            table[pid] = {"value": val, "std": float(std[i]), "ci95": [val - 1.96 * float(std[i]), val + 1.96 * float(std[i])],
                          "start": float(x0[i]), "at_bound": bool(at)}
    amps = fine.amplitudes(c["coef"])
    weights = {}
    if linear:
        M = c["M"][fine.mask]
        dof = max(1, N - len(free) - M.shape[1])
        try:
            cov_lin = np.linalg.pinv(M.T @ M) * (ssr / dof)
        except np.linalg.LinAlgError:
            cov_lin = np.full((M.shape[1], M.shape[1]), np.nan)
        j = 1
        for k in range(1, len(model["components"])):
            pid = f"c{k + 1}.weight"
            if not fine.solved[k]:
                continue
            a1, ak = c["coef"][0], c["coef"][j]
            w = ak / a1 if a1 > 0 else float("nan")
            # delta method for the ratio a_k / a_1
            var = (cov_lin[j, j] / a1 ** 2 + ak ** 2 * cov_lin[0, 0] / a1 ** 4 - 2 * ak * cov_lin[0, j] / a1 ** 3) if a1 > 0 else np.nan
            sd = float(np.sqrt(max(var, 0))) if np.isfinite(var) else float("nan")
            weights[pid] = w
            table[pid] = {"value": float(w), "std": sd, "ci95": [w - 1.96 * sd, w + 1.96 * sd], "start": float(base_vals.get(pid, 1.0)),
                          "at_bound": False, "linear": True}
            j += 1
    v.update(weights)
    v.update({pid: table[pid]["value"] for pid in free if pid in table})   # zeros cleaned of round-off
    # the fit's own spectra (the last engine's, exact where it mattered), not simulated again
    curves = _curves(model, exp, v, fo, comps=[comp / a if a else comp for comp, a in zip(c["components"], fine.amplitudes(c["coef"]))])
    curves.update({k: c[k] for k in ("total", "components", "residual", "fitbase", "rmsd")})
    noise = float(1.482602 / math.sqrt(6) * np.median(np.abs(2 * d_full[2:-2] - d_full[:-4] - d_full[4:]))) if d_full.size > 5 else float("nan")
    reply = {
        "values": v, "free": free, "linear": list(weights), "table": table, "corr": corr,
        "ranges": {pid: [float(lb[i]), float(ub[i])] for i, pid in enumerate(free)}, "widened": widened,
        "at_bound": [pid for pid in free if table[pid]["at_bound"]],
        "rmsd": c["rmsd"], "ssr": ssr, "redchisquare": (ssr / N) / noise ** 2 if noise > 0 else float("nan"),
        "nEvals": counter["evals"], "nSims": counter["sims"], "elapsed": elapsed,
        "algorithm": ("automatic: global search, then gradient descent (Adam, gradients by finite differences)"
                      if fo.get("algorithm") == "adam" else
                      "automatic: global search, then trust-region least squares (scipy)") + ", weights and baseline solved exactly",
        "target": None, "message": stages[-1] if stages else "", "curves": _public(curves), "stages": [""] + stages,
        "engine": "EasySpyn's pepper for the spectra; automatic fitting by this tool",
    }
    if auto:
        reply["model"] = model
        reply["symmetry"] = {f"c{k + 1}": sym for k, sym in chosen.items()}
        for pid in _ids(model):
            model["params"][pid]["value"] = float(v.get(pid, model["params"][pid]["value"]))
    reply["labels"] = {pid: _label(model, pid, p.get("names")) for pid in free + list(weights)}
    reply["names"] = p.get("names") or []
    reply["report"] = _report(model, exp, fo, reply, curves)
    reply.update(_scripts(model, curves, p.get("baseline"), fo, p.get("names")))
    return reply


COMMANDS = {"load": cmd_load, "process": cmd_process, "simulate": cmd_simulate, "guess": cmd_guess, "fit": cmd_fit,
            "autofit": cmd_autofit, "nuclei": cmd_nuclei}
