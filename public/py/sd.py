"""Semiderivative baseline fitting for cyclic voltammograms.

A port of SD-fitter (https://github.com/davedavedavem/SD-fitter) described in
Macedo et al., Anal. Chem. 2026, 98, 6217-6225. The voltammogram is semidifferentiated
(Riemann-Liouville, Oldham and Spanier), then fitted with Pearson IV peaks plus a piecewise
R-CPE capacitive current and an optional exponential background electrolysis term.
Each peak's baseline is the total fit minus that peak, semi-integrated back to current.

The original uses lmfit; here scipy.optimize.least_squares does the same job so the code
runs in the browser (Pyodide: numpy + scipy). Input and output are JSON.
Data must follow IUPAC (oxidation positive) and come from a planar electrode under linear diffusion.
"""
import json
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, medfilt
from scipy.special import betaln, gamma, loggamma


def diff_int(y, dt, q, cache={}):
    """Riemann-Liouville differintegral of order q on a uniform time grid (Oldham and Spanier eq. 8.2.8).

    q = 1/2 gives the semiderivative, q = -1/2 the semi-integral. The weighted sum is a convolution,
    done with FFTs so a fit of several thousand points stays fast.
    """
    n = len(y)
    key = (n, round(q, 6))
    if key not in cache:
        if len(cache) > 6:
            cache.clear()
        j = np.arange(n, dtype=float)
        w = np.empty(n)
        w[0] = 1.0 / gamma(2 - q)
        w[1:] = ((j[1:] + 1) ** (1 - q) - 2 * j[1:] ** (1 - q) + (j[1:] - 1) ** (1 - q)) / gamma(2 - q)
        size = 1 << int(math.ceil(math.log2(2 * n)))
        cache[key] = (w, np.fft.rfft(w, size), size)
    w, wf, size = cache[key]
    conv = np.fft.irfft(np.fft.rfft(y, size) * wf, size)[:n]
    out = np.zeros(n)
    # N^q / t^q with t = N*dt gives dt^-q
    out[1:] = conv[1:] * dt ** (-q)
    return out


def pearson4(x, amplitude, center, sigma, expon, skew):
    """lmfit's Pearson IV line shape (area-normalised times amplitude)."""
    expon = max(expon, 0.5 + 1e-9)
    sigma = max(sigma, 1e-12)
    arg = (x - center) / sigma
    log_pref = 2 * (np.real(loggamma(expon + skew * 0.5j)) - loggamma(expon)) - betaln(expon - 0.5, 0.5)
    return (amplitude / sigma) * np.exp(log_pref - expon * np.log1p(arg ** 2) - skew * np.arctan(arg))


def _piecewise(time, t_discs, values):
    idx = np.clip(np.digitize(time, t_discs[:-1], right=True) - 1, 0, len(values) - 1)
    return np.asarray(values)[idx]


def _current_scale(i):
    top = float(np.max(np.abs(i)))
    for factor, unit in ((1e3, "mA"), (1e6, "uA"), (1e9, "nA"), (1e12, "pA")):
        if 1 > top >= 1 / factor:
            return factor
    return 1e12 if top < 1e-9 else 1.0


class _Fit:
    def __init__(self, e, i, dt, switches, scan_rate, cpe, electrolysis):
        self.e, self.dt, self.cpe, self.electrolysis = e, dt, cpe, electrolysis
        self.n = len(e)
        self.time = np.arange(self.n) * dt
        self.scan = scan_rate
        self.transform = diff_int(i, dt, 0.5)
        self.t_discs = [0.0] + [self.time[k] for k in switches] + [self.time[-1]]
        self.segments = len(self.t_discs) - 1
        self.names = []
        if cpe:
            self.names += ["Q%d" % (k + 1) for k in range(self.segments)] + ["alpha%d" % (k + 1) for k in range(self.segments)]
        if electrolysis:
            self.names += ["i0", "k"]

    def background(self, p):
        time = self.time
        cpe_current = np.zeros(self.n)
        if self.cpe:
            q_t = _piecewise(time, self.t_discs, [p["Q%d" % (k + 1)] for k in range(self.segments)])
            a_t = _piecewise(time, self.t_discs, [p["alpha%d" % (k + 1)] for k in range(self.segments)])
            for k in range(1, self.segments + 1):
                with np.errstate(invalid="ignore", divide="ignore"):
                    term1 = np.where(time >= self.t_discs[k - 1], np.maximum(time - self.t_discs[k - 1], 0) ** (1 - a_t), 0)
                    term2 = np.where(time >= self.t_discs[k], np.maximum(time - self.t_discs[k], 0) ** (1 - a_t), 0)
                cpe_current += (-1) ** (k + 1) * (term1 - term2)
            cpe_current *= q_t * self.scan / gamma(2 - a_t)
        electrolysis = np.zeros(self.n)
        if self.electrolysis:
            electrolysis = p["i0"] * np.exp(np.clip(p["k"] * self.e, -700, 700))
        return diff_int(electrolysis + cpe_current, self.dt, 0.5)


def _solve(fun, names, start, lower, upper, max_nfev=500):
    x0 = np.clip(np.array([start[k] for k in names], dtype=float), lower, upper)
    result = least_squares(fun, x0, bounds=(lower, upper), method="trf", max_nfev=max_nfev, x_scale="jac")
    return {k: float(v) for k, v in zip(names, result.x)}, result


def fit(payload):
    """Runs _fit; electrolysis "auto" tries the fit with and without the background electrolysis term and keeps the better one."""
    mode = payload.get("electrolysis", "auto")
    if mode != "auto":
        return _fit(dict(payload, electrolysis=bool(mode)))
    plain = _fit(dict(payload, electrolysis=False))
    extra = _fit(dict(payload, electrolysis=True))
    pick = extra if extra["residual_rms"] < 0.8 * plain["residual_rms"] else plain
    pick["electrolysis"] = pick is extra
    return pick


def _fit(payload):
    """payload: {e: [V], i: [A, IUPAC], switches: [index], scan_rate: V/s (positive), capacitance: bool, electrolysis: bool}"""
    e = np.asarray(payload["e"], dtype=float)
    scale = _current_scale(np.asarray(payload["i"], dtype=float))
    i = np.asarray(payload["i"], dtype=float) * scale
    n = len(e)
    switches = [int(k) for k in payload["switches"] if 0 < int(k) < n - 1]
    steps = np.abs(np.diff(e))
    step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.001
    rate = abs(float(payload["scan_rate"]))
    dt = step / rate
    scan = (e[min(100, n - 1)] - e[0]) / (min(100, n - 1) * dt)  # signed rate of the first sweep
    cpe = bool(payload.get("capacitance", True))
    electrolysis = bool(payload.get("electrolysis", False))
    f = _Fit(e, i, dt, switches, scan, cpe, electrolysis)
    transform = f.transform
    sign = 1.0 if scan > 0 else -1.0

    # ---- Step 1: background on 50 mV windows at the start, end and switching points (100 mV at the start)
    r1, r2 = max(2, int(round(0.1 / step))), max(2, int(round(0.05 / step)))
    pieces = [np.arange(0, min(r1, n))]
    if payload.get("switch_windows", False):
        for k in switches:
            pieces.append(np.arange(max(0, k - r2), min(n, k + r2)))
    pieces.append(np.arange(max(0, n - r2), n))
    subset = np.unique(np.concatenate(pieces))

    q_guess = abs(i[min(int(round(0.05 / step)), n - 1)] / scan)
    start, lower, upper = {}, [], []
    if cpe:
        for k in range(f.segments):
            start["Q%d" % (k + 1)] = q_guess
            lower.append(0.0); upper.append(np.inf)
        for k in range(f.segments):
            start["alpha%d" % (k + 1)] = 0.9
            lower.append(0.6); upper.append(1.0)
    if electrolysis:
        i0_b, k_b = sorted([0.0, sign * 10]), sorted([0.0, sign * 100])
        start["i0"], start["k"] = sign * 1e-3, sign * 1e-3
        lower += [i0_b[0], k_b[0]]; upper += [i0_b[1], k_b[1]]
    lower, upper = np.array(lower), np.array(upper)
    names = f.names
    background = {}
    if names:
        def res_subset(x):
            return (f.background(dict(zip(names, x))) - transform)[subset]
        background, _ = _solve(res_subset, names, start, lower, upper)

    # ---- Peak detection on the semiderivative
    bkg = f.background(background) if names else np.zeros(n)
    width = max(1, int(round(0.03 / step)))
    smooth = medfilt(transform, kernel_size=7)
    prom = np.max(np.abs(transform)) * 0.02
    found = np.sort(np.concatenate((
        find_peaks(smooth, prominence=prom, height=bkg, width=width)[0],
        find_peaks(-smooth, prominence=prom, height=bkg, width=width)[0],
    ))).astype(int)
    # SD-fitter warns that peaks too close to a switching potential cannot be fitted; skip those (within 40 mV)
    guard = int(round(0.04 / step))
    edges = [0, n - 1] + switches
    found = np.array([k for k in found if all(abs(k - edge) > guard for edge in edges)], dtype=int)

    # ---- Step 2: all components together
    skew0, expon0 = 0.0, 1.5
    peak_params, peak_names, p_lower, p_upper = {}, [], [], []
    kept = []
    for idx in found:
        c = len(kept) + 1
        height = transform[idx] - bkg[idx]
        fwhm = 0.09 / abs(scan)
        sigma = fwhm * math.atan2(math.e * expon0, skew0) / (math.pi * math.sqrt(2 ** (1 / expon0) - 1))
        log_pref = 2 * (np.real(loggamma(expon0 + skew0 * 0.5j)) - loggamma(expon0)) - betaln(expon0 - 0.5, 0.5)
        amp = sigma * height / math.exp(log_pref - expon0 * math.log1p((skew0 / (2 * expon0)) ** 2) - skew0 * math.atan(-skew0 / (2 * expon0)))
        values = {"amplitude": amp, "center": f.time[idx], "sigma": sigma, "expon": expon0, "skew": skew0}
        # Bounds keep the fit from trading large opposite peaks against each other (not in the original, which is unbounded)
        direction = 1.0 if transform[idx] - bkg[idx] >= 0 else -1.0
        span = 0.12 / abs(scan)  # centre may move 120 mV
        bounds = {
            "amplitude": (0.0, np.inf) if direction > 0 else (-np.inf, 0.0),
            "center": (f.time[idx] - span, f.time[idx] + span),
            "sigma": (sigma * 0.15, sigma * 6.0),
            "expon": (0.5 + 1e-6, 30.0),
            "skew": (-12.0, 12.0),
        }
        for key, value in values.items():
            name = "p%d_%s" % (c, key)
            peak_params[name] = value
            peak_names.append(name)
            p_lower.append(bounds[key][0]); p_upper.append(bounds[key][1])
        kept.append(int(idx))

    all_names = names + peak_names
    all_start = dict(background); all_start.update(peak_params)
    all_lower = np.concatenate([lower, p_lower]) if names else np.array(p_lower)
    all_upper = np.concatenate([upper, p_upper]) if names else np.array(p_upper)

    def components(p):
        comps = []
        for c in range(1, len(kept) + 1):
            comps.append(pearson4(f.time, *[p["p%d_%s" % (c, k)] for k in ("amplitude", "center", "sigma", "expon", "skew")]))
        return comps

    def total(p):
        y = f.background(p) if names else np.zeros(n)
        for comp in components(p):
            y = y + comp
        return y

    def jacobian(x):
        """Finite-difference Jacobian that re-evaluates only what each parameter touches (fast)."""
        p = dict(zip(all_names, x))
        columns = []
        base_bg = f.background(p) if names else None
        base_comps = components(p)
        for k, name in enumerate(all_names):
            h = 1.5e-8 * max(1.0, abs(x[k]))
            if x[k] + h > all_upper[k]:
                h = -h
            q = dict(p); q[name] = x[k] + h
            if name in names:
                columns.append((f.background(q) - base_bg) / h)
            else:
                c = int(name[1:name.index("_")]) - 1
                key = lambda s: q["p%d_%s" % (c + 1, s)]
                new = pearson4(f.time, key("amplitude"), key("center"), key("sigma"), key("expon"), key("skew"))
                columns.append((new - base_comps[c]) / h)
        return np.array(columns).T

    if all_names:
        x0 = np.clip(np.array([all_start[k] for k in all_names], dtype=float), all_lower, all_upper)
        result = least_squares(lambda x: total(dict(zip(all_names, x))) - transform, x0, jac=jacobian,
                               bounds=(all_lower, all_upper), method="trf", max_nfev=int(payload.get("max_nfev", 300)), x_scale="jac")
        best = {k: float(v) for k, v in zip(all_names, result.x)}
        info = {"nfev": int(result.nfev), "status": int(result.status)}
    else:
        best = {}
        info = {}
    comps = components(best)
    full = total(best)

    peaks = []
    total_current = diff_int(full, dt, -0.5)
    owns = [diff_int(comp, dt, -0.5) for comp in comps]
    # Components that sit on the same wave (same sign, peaks within 30 mV) are merged into one peak
    order = sorted(range(len(comps)), key=lambda c: e[int(np.argmax(np.abs(owns[c])))])
    groups = []
    for c in order:
        at = int(np.argmax(np.abs(owns[c])))
        sign_c = np.sign(owns[c][at])
        if groups and groups[-1]["sign"] == sign_c and abs(e[at] - groups[-1]["e"]) <= 0.03 and at // max(1, switches[0] if switches else n) == groups[-1]["part"]:
            groups[-1]["members"].append(c)
        else:
            part = at // max(1, switches[0] if switches else n)
            groups.append({"members": [c], "sign": sign_c, "e": e[at], "part": part})
    biggest = 0.0
    for g in groups:
        merged = sum(owns[c] for c in g["members"])
        at = int(np.argmax(np.abs(merged)))
        g["merged"], g["at"] = merged, at
        biggest = max(biggest, abs(merged[at]))
    for g in groups:
        merged, at = g["merged"], g["at"]
        if abs(merged[at]) < 0.10 * biggest:
            continue
        baseline = diff_int(full - sum(comps[c] for c in g["members"]), dt, -0.5)
        peaks.append({
            "index": at, "ep": float(e[at]), "ip": float(merged[at] / scale),
            "peak_y": float(i[at] / scale), "base_at_peak": float(baseline[at] / scale),
            "baseline": (baseline[: at + 1] / scale).tolist(),
        })
    unit = 1.0 / scale
    sd_view = {
        "t": f.time.tolist(), "e": e.tolist(), "switches": switches,
        "transform": (transform * unit).tolist(), "total": (full * unit).tolist(),
        "background": ((f.background(best) if names else np.zeros(n)) * unit).tolist(),
        "components": [(c * unit).tolist() for c in comps],
    }
    return {
        "ok": True, "info": info, "sd": sd_view, "peaks": peaks, "detected": [float(e[k]) for k in found], "scale": scale,
        "total": (total_current / scale).tolist(),
        "residual_rms": float(np.sqrt(np.mean((full - transform) ** 2)) / max(np.max(np.abs(transform)), 1e-30)),
    }


def sdfit(text):
    try:
        return json.dumps(fit(json.loads(text)))
    except Exception as error:  # reported to the page
        return json.dumps({"ok": False, "reason": "%s: %s" % (type(error).__name__, error), "peaks": []})
