"""mossweb - the bridge between the Mössbauer web page and the mossfit package.

It runs inside Pyodide (in a web worker). The page sends one JSON string per command and gets one JSON string back; while a fit is running,
progress frames are sent with POST (set by the worker). Nothing here changes the fitting code: the numbers come from mossfit itself.
"""
import hashlib
import json
import math
import os
import tempfile
import time

import numpy as np

from mossfit import (METHODS, DoubletModel, Fitter, auto_guess, comparison_table, load_spectrum)

POST = None            # set by the worker: callable(dict) that sends a message to the page
N_FINE = 700           # points of the smooth curves
MAX_REPLAY = 150       # frames kept for the replay
MAX_EVALS_SENT = 50000  # points kept for the fit quality graph
MAX_REPLAY_STEPS = 20000  # evaluations kept (with their parameters) for the replay
_cache = {}


class _RecordingFitter(Fitter):
    """The mossfit Fitter, unchanged, but also keeping every evaluation (not only the improvements): its reduced χ²
    for the fit quality graph and its parameters for the replay. About 14 times a second the new points and the curves of
    the latest evaluation are sent to the page, so the live animation shows the search as it happens."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evals = []          # (evaluation, reduced χ²)
        self.steps = []          # (evaluation, reduced χ², stage, parameter values in the order of self.names)
        self.names = None
        self._sent = 0
        self._last_post = 0.0
        self._last_vals = None
        evaluate_residuals = self.prob.residuals_vals

        def residuals(vals):     # the values of the evaluation, with the linear parameters already solved
            self._last_vals = vals
            return evaluate_residuals(vals)
        self.prob.residuals_vals = residuals

    def _evaluate(self, u):
        r = super()._evaluate(u)
        chi2 = float(r @ r)
        if chi2 >= 1e6 * self.prob.npts:         # the penalty value given to non-finite residuals
            return r
        chi2_red = chi2 / self.prob.dof
        vals = self._last_vals
        if self.names is None:
            self.names = list(vals)
        self.evals.append((self.nfev, chi2_red))
        self.steps.append((self.nfev, chi2_red, self.stage, [float(vals[n]) for n in self.names]))
        now = time.perf_counter()
        if POST is not None and now - self._last_post > 0.07:
            self._last_post = now
            POST({"type": "evals", "points": self.evals[self._sent:], "nfev": self.nfev, "chi2_red": chi2_red,
                  "curves": _curves(self.model_for_curves, self.spec_for_curves, dict(vals))})
            self._sent = len(self.evals)
        return r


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
    return x


def _reply(obj):
    return json.dumps(_jsonable(obj), allow_nan=False)


def _num(x):
    return None if x is None or x == "" else float(x)


_PAIR = None


def _two_columns(text):
    """The data block of a spectrum file: the last run of lines holding exactly two numbers (velocity, intensity).
    Everything before it (header text, calibration numbers) is ignored."""
    rows, block = [], []
    for line in text.splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            pair = [float(p) for p in parts] if len(parts) == 2 else None
        except ValueError:
            pair = None
        if pair is None:
            if line.strip():
                if len(block) >= len(rows):
                    rows = block
                block = []
            continue
        block.append(pair)
    if len(block) >= len(rows):
        rows = block
    if len(rows) < 10:
        raise ValueError("no block of velocity/intensity columns found (need at least 10 rows of two numbers)")
    return rows


def _spectrum(data):
    """Spectrum from {name, text, opts}; the last one is cached.
    The file holds velocity (mm/s) and intensity in percent (0 off resonance, negative absorption dips), after any header."""
    opts = data.get("opts", {})
    key = hashlib.md5((data["text"] + json.dumps(opts, sort_keys=True)).encode("utf-8", "replace")).hexdigest()
    if key in _cache:
        return _cache[key]
    rows = _two_columns(data["text"])
    path = os.path.join(tempfile.gettempdir(), "mossweb_input.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join("%r %r" % (v, y) for v, y in rows) + "\n")
    spec = load_spectrum(path, reverse=bool(opts.get("reverse")), iso_ref=_num(opts.get("iso_ref")) or 0.0,
                         kind="absorption_percent")
    spec.meta.pop("file", None)
    spec.meta["header_lines_skipped"] = len(data["text"].splitlines()) - len(rows)
    spec.name = data.get("name") or spec.name
    _cache.clear()
    _cache[key] = spec
    return spec


def _model(d):
    return DoubletModel.from_dict(d)


def _curves(model, spec, vals=None):
    """Smooth curves, data-grid residuals and the numbers shown beside the plot."""
    vals = model.values() if vals is None else model.resolve(vals)
    v = spec.velocity
    vf = np.linspace(float(v.min()), float(v.max()), max(N_FINE, v.size))
    total_f, comps_f, base_f = model.evaluate(vf, vals)
    total, _, base = model.evaluate(v, vals)
    res = (spec.y - total) / spec.sigma
    res_pct = 100 * (spec.y - total) / np.where(base != 0, base, 1)
    return {
        "vf": np.round(vf, 5), "total": np.round(total_f, 6), "base": np.round(base_f, 6),
        "doublets": [np.round(base_f - c, 6) for c in comps_f],
        "peak": [float(np.max(c)) if c.size else 0.0 for c in comps_f],
        "residual": np.round(res, 4),                # (data - fit) / sigma
        "residual_pct": np.round(res_pct, 5),        # (data - fit) in % of the baseline
    }


def _apply_toggles(m, cfg, only=None):
    def want(name):
        return only is None or only == name
    if want("wmoss"):
        m.area_norm, m.voigt_convention = ("window", "wmoss") if cfg.get("wmoss") else ("continuous", "fwhm")
    if want("equal_widths"):
        m.set_equal_widths(bool(cfg.get("equal_widths", True)))
    if want("sym_areas"):
        m.set_symmetric_areas(bool(cfg.get("sym_areas", True)))
    if want("shared_width"):
        m.set_shared_width(bool(cfg.get("shared_width", False)))
    if want("fit_gammaL"):
        m.params["gammaL"].free = bool(cfg.get("fit_gammaL", False))
    if want("fit_slope"):
        m.params["slope"].free = bool(cfg.get("fit_slope", False))


# ---------------------------------------------------------------- commands
def cmd_load(p):
    spec = _spectrum(p["data"])
    return {"velocity": spec.velocity, "y": spec.y, "sigma": spec.sigma, "name": spec.name, "meta": spec.meta}


def cmd_newmodel(p):
    """Build or adjust the model. cfg = shape, n, toggles; 'only' = the control the user just changed."""
    cfg, only = p["cfg"], p.get("only")
    prev = p.get("model")
    m = _model(prev) if prev else DoubletModel(0, cfg.get("shape", "lorentzian"))
    structure = only in (None, "shape", "n")
    m.set_shape(cfg.get("shape", "lorentzian"))
    m.set_n_doublets(int(cfg.get("n", 1)))
    _apply_toggles(m, cfg, None if structure else only)
    out = {"model": m.to_dict()}
    if p.get("data"):
        out["curves"] = _curves(m, _spectrum(p["data"]))
    return out


def cmd_curves(p):
    return {"curves": _curves(_model(p["model"]), _spectrum(p["data"]), p.get("values"))}


def cmd_guess(p):
    spec, m = _spectrum(p["data"]), _model(p["model"])
    auto_guess(spec, m)
    return {"model": m.to_dict(), "curves": _curves(m, spec)}


def _subsample(n, k):
    if n <= k:
        return list(range(n))
    idx = sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))
    return idx


def _curves_csv(res):
    s, m = res.spectrum, res.model
    total, comps, base = m.evaluate(s.velocity, res.values)
    cols = [s.velocity, s.y, s.sigma, total, base] + [base - c for c in comps] + [(s.y - total) / s.sigma, 100 * (s.y - total) / np.where(base != 0, base, 1)]
    head = ["velocity_mm_s", "data", "sigma", "total_fit", "baseline"] + [f"doublet_{k}" for k in range(1, m.n + 1)] + ["norm_residual", "residual_percent"]
    rows = [",".join(head)] + [",".join("%.8g" % c[i] for c in cols) for i in range(s.n)]
    return "\n".join(rows) + "\n"


def _result(res, model_dict, evals=None, fitter=None):
    m = _model(model_dict)
    m.set_values(res.values)
    frames = [res.frames[i] for i in _subsample(len(res.frames), MAX_REPLAY)]
    table = []
    for row in res.table():
        row = dict(row)
        row["atBound"] = bool(res.at_bound(row["name"]))
        table.append(row)
    return {
        "method": res.method, "success": res.success, "stopped": res.stopped, "message": res.message,
        "chi2": res.chi2, "chi2_red": res.chi2_red, "dof": res.dof, "nfev": res.nfev, "n_free": res.n_free,
        "elapsed": res.elapsed, "values": res.values, "errors": res.errors,
        "fractions": [{"fraction": f, "error": e} for f, e in res.fractions],
        "table": table, "report": res.report(),
        "frames": [{"nfev": f.nfev, "chi2_red": f.chi2_red, "stage": f.stage, "values": f.values} for f in frames],
        "replay": None if fitter is None or not fitter.steps else {
            "names": fitter.names,
            "steps": [list(fitter.steps[i]) for i in _subsample(len(fitter.steps), MAX_REPLAY_STEPS)],
            "total": len(fitter.steps)},
        "history": [list(evals[i]) for i in _subsample(len(evals), MAX_EVALS_SENT)] if evals else
                   [[f.nfev, f.chi2_red] for f in res.frames],
        "model": m.to_dict(), "curves": _curves(m, res.spectrum, res.values),
        "json": json.dumps(_jsonable(res.to_dict()), indent=2, allow_nan=False),
        "csv": _curves_csv(res),
    }


def _fitter(p, spec, model, on_frame=None, record=False):
    o = p.get("fit", {})
    return (_RecordingFitter if record else Fitter)(spec, model, o.get("method", "trf"), varpro=bool(o.get("varpro", True)),
                  max_evals=int(o["max_evals"]) if o.get("max_evals") else None,
                  restarts=int(o.get("restarts") or 0), seed=int(o.get("seed", 0)), on_frame=on_frame)


def cmd_fit(p):
    spec, md = _spectrum(p["data"]), p["model"]
    model = _model(md)
    last = [0.0]

    def on_frame(fr):          # the best fit so far (kept by the page in case the fit is stopped)
        now = time.perf_counter()
        if POST is None or now - last[0] < 0.07:
            return
        last[0] = now
        POST({"type": "frame", "nfev": fr.nfev, "chi2_red": fr.chi2_red, "stage": fr.stage,
              "values": fr.values, "curves": _curves(model, spec, fr.values)})

    fitter = _fitter(p, spec, model, on_frame, record=True)
    fitter.model_for_curves, fitter.spec_for_curves = model, spec
    res = fitter.run()
    return _result(res, md, fitter.evals, fitter)


def cmd_compare(p):
    spec, md = _spectrum(p["data"]), p["model"]
    methods = p.get("methods") or list(METHODS)
    results = []
    for i, name in enumerate(methods):
        if POST is not None:
            POST({"type": "progress", "text": f"Comparing optimizers: {name} ({i + 1} of {len(methods)})..."})
        q = dict(p)
        q["fit"] = dict(p.get("fit", {}), method=name, restarts=0)
        results.append(_fitter(q, spec, _model(md)).run())
    return {"table": comparison_table(results)}


COMMANDS = {"load": cmd_load, "newmodel": cmd_newmodel, "curves": cmd_curves, "guess": cmd_guess,
            "fit": cmd_fit, "compare": cmd_compare}


def handle(cmd, payload_json):
    """Entry point used by the worker: returns a JSON string, never raises."""
    try:
        return _reply({"ok": True, "result": COMMANDS[cmd](json.loads(payload_json))})
    except Exception as exc:       # reported to the page; keeps the worker alive
        import traceback
        return _reply({"ok": False, "error": str(exc) or exc.__class__.__name__, "trace": traceback.format_exc()[-1500:]})
