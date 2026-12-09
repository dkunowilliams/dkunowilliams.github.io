/*
 * eprfit.js - the CW EPR simulation and fitting tool. The simulations and fits are EasySpyn (easyspyn.pepper and
 * easyspyn.esfit, the Python ports of EasySpin), run through Pyodide in a web worker (eprfit-worker.js, eprweb.py);
 * this file is the page: data and baseline settings, the spin-system editor, the parameter table, the plot and the exports.
 */
(function () {
  "use strict";

  const root = document.getElementById("ep");
  if (!root) return;
  const $ = id => document.getElementById(id);

  const fileInput = $("ep-file"), status = $("ep-status"), dataInfo = $("ep-data-info"), fitStatus = $("ep-fit-status");
  const freqInput = $("ep-freq"), modInput = $("ep-mod"), harmonicSelect = $("ep-harmonic"), tempInput = $("ep-temp");
  const loInput = $("ep-lo"), hiInput = $("ep-hi"), unitSelect = $("ep-unit"), nptsInput = $("ep-npts");
  const blMode = $("ep-bl-mode"), blOrder = $("ep-bl-order"), blSignal = $("ep-bl-signal"), blAuto = $("ep-bl-auto");
  const ncompInput = $("ep-ncomp"), guessButton = $("ep-guess"), compsBox = $("ep-comps"), paramsBox = $("ep-params");
  const algSelect = $("ep-alg"), targetSelect = $("ep-target"), fitBaseSelect = $("ep-fitbase"), excludeInput = $("ep-exclude");
  const maxTimeInput = $("ep-maxtime"), seedInput = $("ep-seed"), gridInput = $("ep-grid");
  const simButton = $("ep-sim"), fitButton = $("ep-fit"), stopButton = $("ep-stop"), revertButton = $("ep-revert");
  const showComps = $("ep-show-comps"), showRes = $("ep-show-res"), xaxisSelect = $("ep-xaxis"), plot = $("ep-plot");
  const torchButton = $("ep-torch");
  const csvButton = $("ep-csv"), reportButton = $("ep-report-save"), matlabButton = $("ep-matlab"), pythonButton = $("ep-python");
  const saveParamsButton = $("ep-save-params"), loadParamsInput = $("ep-load-params"), namesBox = $("ep-names"), reportPre = $("ep-report");

  const G_FACTOR = 71.44773;       // g = G_FACTOR * nu (GHz) / B (mT)
  const COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"];
  const NUCLEI = ["1H", "2H", "13C", "14N", "15N", "17O", "19F", "27Al", "29Si", "31P", "33S", "35Cl", "51V", "53Cr", "55Mn",
                  "57Fe", "59Co", "61Ni", "63Cu", "65Cu", "67Zn", "77Se", "95Mo", "97Mo", "99Ru", "101Ru", "103Rh", "105Pd",
                  "107Ag", "109Ag", "183W", "187Re", "189Os", "193Ir", "195Pt", "197Au", "199Hg"];
  // natural isotope mixtures (no mass number): elements with more than one magnetic isotope, or a large spin-free share
  const NATURAL = ["B", "Cl", "Br", "Ti", "Cr", "Cu", "Zn", "Se", "Mo", "Ru", "Pd", "Ag", "Cd", "Sn", "W", "Os", "Ir", "Pt", "Hg"];
  const NUCLEUS_OPTIONS = NUCLEI.map(n => [n, n]).concat(NATURAL.map(n => [n, n + " (natural)"]));
  const SPINS = [["0.5", "1/2"], ["1", "1"], ["1.5", "3/2"], ["2", "2"], ["2.5", "5/2"], ["3", "3"], ["3.5", "7/2"]];
  const NG = { iso: 1, axial: 2, rhombic: 3, auto: 3 };
  const LWPP_TO_FWHM = { lwG: Math.sqrt(2 * Math.log(2)), lwL: Math.sqrt(3) };

  // ------------------------------------------------------------------ the Python worker
  function WorkerClient() {
    let worker = null, nextId = 1;
    const pending = new Map();
    const self = { onStatus: null, onStart: null };
    function failAll(error) { pending.forEach(p => p.reject(error)); pending.clear(); }
    function start() {
      if (worker) return;
      worker = new Worker(root.dataset.worker);
      worker.onmessage = event => {
        const m = event.data;
        if (m.type === "status") { if (self.onStatus) self.onStatus(m.text); return; }
        if (m.type === "ready") { if (self.onStatus) self.onStatus("Python is ready."); return; }
        if (m.type === "error") { failAll(new Error(m.text)); return; }
        const p = pending.get(m.id);
        if (!p) return;
        if (m.type === "done") { pending.delete(m.id); p.resolve(m.json); } else if (p.onMessage) p.onMessage(m);
      };
      worker.onerror = event => { failAll(new Error(event.message || "The Python worker failed.")); };
      worker.postMessage({ type: "init", pyodideUrl: root.dataset.pyodide, base: root.dataset.py, version: root.dataset.v || "", easyspyn: root.dataset.easyspyn });
      if (self.onStart) self.onStart();
    }
    self.call = (cmd, payload, onMessage, files) => {
      start();
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject, onMessage });
        // the buffers are copied, not transferred: the page keeps the files for a restarted worker
        worker.postMessage({ type: "call", id, cmd, payload: JSON.stringify(payload), files: files || null });
      }).then(json => {
        const reply = JSON.parse(json);
        if (!reply.ok) throw new Error(reply.error);
        return reply.result;
      });
    };
    // stopping a fit ends the worker; the next command starts a fresh one
    self.terminate = () => {
      if (worker) { worker.terminate(); worker = null; }
      if (self.onStart) self.onStart(); // the next worker starts empty
      failAll(new Error("stopped"));
    };
    return self;
  }
  const client = WorkerClient();
  client.onStatus = text => { status.textContent = text; };
  client.onStart = () => { workerHasData = false; };

  // ------------------------------------------------------------------ state
  let files = null;            // [{ name, buffer }] of the spectrum, kept to reload a restarted worker
  let workerHasData = false;   // the worker holds the spectrum (and its baseline correction)
  let fileName = "simulation";
  let raw = null;              // { x (mT), y, info } as read
  let proc = null;             // { x, y (corrected), raw, baseline, region } after cropping and baseline
  let model = defaultModel(1);
  let curves = null;           // last simulation: { x, total, components, residual, rmsd }
  let fitResult = null;        // last finished fit
  let fitted = {};             // id -> { std, ci95, at_bound } of the last fit, while the values are the fitted ones
  let startValues = null;      // the values before the last fit, for "Back to the starting values"
  let lastProgress = null;     // last progress frame of a running fit
  let task = null;             // "fit" | "busy" | null
  let live = false;            // the model is simulated on every change (after the first Simulate or a loaded spectrum)
  let names = [], compColors = [], compWidths = [];

  const num = el => (el.value === "" || !Number.isFinite(Number(el.value)) ? null : Number(el.value));
  const fmt = (x, digits = 4) => (x === null || x === undefined || !Number.isFinite(x) ? "n/a" : String(+x.toPrecision(digits)));
  const compColor = k => compColors[k] || COLORS[k % COLORS.length];
  const compWidth = k => compWidths[k] || 1.5;
  const pickedColor = (id, fallback) => { const el = $(id); return (el && el.value) || fallback; };
  const sizeOf = (id, fallback) => window.FigureExport.sizeOf(id, fallback);

  function texToHtml(input) {
    let t = String(input).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\$/g, "");
    for (let guard = 0; guard < 20; guard++) {
      const before = t;
      t = t.replace(/\\text(?:it|bf)?\{([^{}]*)\}/g, "$1").replace(/\^\{([^{}]*)\}/g, "<sup>$1</sup>").replace(/_\{([^{}]*)\}/g, "<sub>$1</sub>");
      if (t === before) break;
    }
    return t.replace(/\^([A-Za-z0-9+\-])/g, "<sup>$1</sup>").replace(/_([A-Za-z0-9+\-])/g, "<sub>$1</sub>");
  }
  const compName = k => (names[k] && names[k].trim() ? texToHtml(names[k].trim()) : "component " + (k + 1));

  // ------------------------------------------------------------------ the model
  // model = { components: [{ S, gmode, lw, strain, zfs, nuclei: [{ iso, count, amode }] }], params: { id: { value, fit, vary } } }
  // ids (as in eprweb.py): ck.weight (k > 1), ck.g1..g3, ck.lwG, ck.lwL, ck.gs1..gs3, ck.hs1..hs3, ck.as1..as3, ck.D, ck.E, ck.nj.A1..A3
  // A strain (astrain, on nucleus asnuc, its sign against g strain gacorr) is EasySpin's AStrain of that nucleus
  function defaultComponent() { return { S: "0.5", gmode: "auto", lw: "gauss", lwtype: "lwpp", strain: false, hstrain: false, astrain: false, asnuc: 1, gacorr: "1", zfs: false, nuclei: [] }; }
  function astrainNucleus(c) {
    if (!c.astrain) return null;
    const nu = (c.nuclei || [])[(Number(c.asnuc) || 1) - 1];
    return nu && nu.iso ? nu : null;
  }
  function defaultModel(n) {
    const m = { components: [], params: {} };
    for (let k = 0; k < n; k++) m.components.push(defaultComponent());
    ensureParams(m);
    return m;
  }
  function ids(m) {
    const out = [];
    m.components.forEach((c, i) => {
      const k = i + 1, pre = "c" + k + ".";
      if (k > 1) out.push(pre + "weight");
      const n = NG[c.gmode];
      for (let j = 1; j <= n; j++) out.push(pre + "g" + j);
      if (c.lw === "gauss" || c.lw === "voigt") out.push(pre + "lwG");
      if (c.lw === "lorentz" || c.lw === "voigt") out.push(pre + "lwL");
      if (c.strain) for (let j = 1; j <= n; j++) out.push(pre + "gs" + j);
      if (c.hstrain) for (let j = 1; j <= n; j++) out.push(pre + "hs" + j);
      const an = astrainNucleus(c);
      if (an) for (let j = 1; j <= NG[an.amode]; j++) out.push(pre + "as" + j);
      if (c.zfs && Number(c.S) > 0.5) out.push(pre + "D", pre + "E");
      (c.nuclei || []).forEach((nu, jn) => {
        if (!nu.iso) return;
        for (let j = 1; j <= NG[nu.amode]; j++) out.push(pre + "n" + (jn + 1) + ".A" + j);
      });
    });
    return out;
  }
  function defaultParam(id) {
    const k = Number(/^c(\d+)/.exec(id)[1]);
    const tail = id.replace(/^c\d+\./, "");
    if (tail === "weight") return { value: 1, fit: true, vary: 1 };
    if (/^g\d$/.test(tail)) { const g = [2.1, 2.05, 2.0][Number(tail[1]) - 1] - 0.02 * (k - 1); return { value: +g.toFixed(4), fit: true, vary: 0.05 }; }
    if (tail === "lwG") return { value: 2, fit: true, vary: 1.5 };
    if (tail === "lwL") return { value: 1, fit: true, vary: 0.9 };
    if (/^gs\d$/.test(tail)) return { value: 0.01, fit: true, vary: 0.01 };
    if (/^hs\d$/.test(tail)) return { value: 20, fit: true, vary: 20 };
    if (/^as\d$/.test(tail)) return { value: 10, fit: true, vary: 10 };
    if (tail === "D") return { value: 1, fit: false, vary: 0.5 };
    if (tail === "E") return { value: 0.1, fit: false, vary: 0.1 };
    if (/^n\d+\.A\d$/.test(tail)) return { value: 50, fit: true, vary: 50 };
    return { value: 0, fit: false, vary: 0 };
  }
  function ensureParams(m) {
    ids(m).forEach(id => { if (!m.params[id]) m.params[id] = defaultParam(id); });
  }
  function label(id) {
    const k = Number(/^c(\d+)/.exec(id)[1]);
    const c = model.components[k - 1];
    const tail = id.replace(/^c\d+\./, "");
    const gl = { iso: ["g"], axial: ["g⊥", "g∥"], rhombic: ["g₁", "g₂", "g₃"], auto: ["g₁", "g₂", "g₃"] }[c.gmode];
    const lwName = c.lwtype === "fwhm" ? "lw (FWHM)" : "lwpp";
    let m;
    if (tail === "weight") return "weight";
    if ((m = /^g(\d)$/.exec(tail))) return gl[m[1] - 1];
    if (tail === "lwG") return "Gaussian " + lwName + " (mT)";
    if (tail === "lwL") return "Lorentzian " + lwName + " (mT)";
    if ((m = /^gs(\d)$/.exec(tail))) return "g strain " + gl[m[1] - 1].replace("g", "");
    if ((m = /^hs(\d)$/.exec(tail))) return "H strain " + gl[m[1] - 1].replace("g", "") + " (MHz)";
    if ((m = /^as(\d)$/.exec(tail))) {
      const nu = astrainNucleus(c) || { amode: "iso", iso: "?" };
      const al = { iso: ["A"], axial: ["A⊥", "A∥"], rhombic: ["A₁", "A₂", "A₃"] }[nu.amode];
      return "A strain " + al[m[1] - 1] + " " + (/^\d/.test(nu.iso) ? nu.iso : nu.iso + " (nat.)") + (c.nuclei.length > 1 ? ", nucleus " + (Number(c.asnuc) || 1) : "") + " (MHz)";
    }
    if (tail === "D") return "D (cm⁻¹)";
    if (tail === "E") return "E (cm⁻¹)";
    if ((m = /^n(\d+)\.A(\d)$/.exec(tail))) {
      const nu = c.nuclei[m[1] - 1];
      const al = { iso: ["A"], axial: ["A⊥", "A∥"], rhombic: ["A₁", "A₂", "A₃"] }[nu.amode];
      const name = /^\d/.test(nu.iso) ? nu.iso : nu.iso + " (nat.)";
      return al[m[2] - 1] + " " + name + (nu.count > 1 ? " ×" + nu.count : "") + " (MHz)";
    }
    return tail;
  }
  function values() { const v = {}; ids(model).forEach(id => { v[id] = model.params[id].value; }); return v; }

  // ------------------------------------------------------------------ spin-system editor
  function option(value, text, selected) { const o = document.createElement("option"); o.value = value; o.textContent = text; if (selected) o.selected = true; return o; }
  function select(opts, value, onChange, aria) {
    const s = document.createElement("select");
    opts.forEach(([v, t]) => s.append(option(v, t, String(v) === String(value))));
    if (aria) s.setAttribute("aria-label", aria);
    s.addEventListener("change", () => onChange(s.value));
    return s;
  }
  function labelled(text, el) { const l = document.createElement("label"); l.append(text + " ", el); return l; }
  function check(text, value, onChange) {
    const l = document.createElement("label"), b = document.createElement("input");
    b.type = "checkbox"; b.checked = value;
    b.addEventListener("change", () => onChange(b.checked));
    l.append(b, " " + text);
    return l;
  }

  function renderComponents() {
    compsBox.replaceChildren();
    model.components.forEach((c, i) => {
      const box = document.createElement("div");
      box.className = "ep-comp";
      box.style.borderLeft = "4px solid " + compColor(i);
      const head = document.createElement("p");
      const title = document.createElement("strong");
      title.innerHTML = compName(i) + ":";
      const changed = () => { ensureParams(model); renderComponents(); renderParams(); modelChanged(); };
      head.append(title, " ",
        labelled("S", select(SPINS, c.S, v => { c.S = v; changed(); }, "Electron spin")),
        labelled("g", select([["auto", "detect (iso, axial or rhombic)"], ["iso", "isotropic"], ["axial", "axial"], ["rhombic", "rhombic"]], c.gmode, v => { c.gmode = v; changed(); }, "g symmetry")),
        labelled("Lines", select([["gauss", "Gaussian"], ["lorentz", "Lorentzian"], ["voigt", "Voigt (both)"]], c.lw, v => { c.lw = v; changed(); }, "Line shape")),
        labelled("widths as", select([["lwpp", "peak to peak (lwpp)"], ["fwhm", "FWHM (lw)"]], c.lwtype || "lwpp", v => {
          // convert the widths so the spectrum stays the same
          const pre = "c" + (i + 1) + ".", to = v === "fwhm";
          if ((c.lwtype || "lwpp") !== v) ["lwG", "lwL"].forEach(t => {
            const q = model.params[pre + t];
            if (!q) return;
            const f = to ? LWPP_TO_FWHM[t] : 1 / LWPP_TO_FWHM[t];
            q.value = +(q.value * f).toPrecision(6); q.vary = +(q.vary * f).toPrecision(4); delete fitted[pre + t];
          });
          c.lwtype = v; changed();
        }, "Line width convention")),
        check("g strain", c.strain, v => { c.strain = v; changed(); }),
        check("H strain", c.hstrain, v => { c.hstrain = v; changed(); }));
      if (c.nuclei.some(nu => nu.iso)) {
        const aBox = check("A strain", Boolean(c.astrain), v => { c.astrain = v; changed(); });
        aBox.title = "EasySpin's AStrain: a distribution of the hyperfine coupling of one nucleus (FWHM in MHz), so the width of each line depends on its nuclear spin state mI";
        head.append(aBox);
        if (c.astrain) {
          if (c.nuclei.length > 1)
            head.append(labelled("on", select(c.nuclei.map((nu, j) => [String(j + 1), "nucleus " + (j + 1) + " (" + nu.iso + ")"]), String(c.asnuc || 1), v => { c.asnuc = Number(v); changed(); }, "Nucleus with A strain")));
          if (c.strain)
            head.append(labelled("g–A strain", select([["1", "correlated (+)"], ["-1", "anticorrelated (−)"]], String(c.gacorr || "1"), v => { c.gacorr = v; changed(); }, "Sign of the g–A strain correlation (gAStrainCorr)")));
        }
      }
      if (Number(c.S) > 0.5) head.append(check("zero-field splitting D, E", c.zfs, v => { c.zfs = v; changed(); }));
      box.append(head);
      c.nuclei.forEach((nu, j) => {
        const row = document.createElement("p");
        row.className = "ep-nuc";
        const countInput = document.createElement("input");
        countInput.type = "number"; countInput.min = "1"; countInput.max = "24"; countInput.step = "1"; countInput.value = String(nu.count || 1); countInput.style.width = "4rem";
        countInput.addEventListener("change", () => { nu.count = Math.max(1, Math.min(24, Math.round(Number(countInput.value) || 1))); countInput.value = String(nu.count); renderParams(); modelChanged(); });
        const remove = document.createElement("button");
        remove.type = "button"; remove.textContent = "Remove"; remove.className = "ep-small";
        remove.addEventListener("click", () => {
          // later nuclei move up one place: carry their values along
          const pre = "c" + (i + 1) + ".n";
          for (let q = j + 1; q < c.nuclei.length; q++) for (let a = 1; a <= 3; a++) {
            const from = pre + (q + 1) + ".A" + a, to = pre + q + ".A" + a;
            if (model.params[from]) model.params[to] = model.params[from]; else delete model.params[to];
          }
          for (let a = 1; a <= 3; a++) delete model.params[pre + c.nuclei.length + ".A" + a];
          const as = Number(c.asnuc) || 1;
          if (as === j + 1) { c.asnuc = 1; c.astrain = false; } else if (as > j + 1) c.asnuc = as - 1;
          c.nuclei.splice(j, 1); changed();
        });
        row.append("Nucleus " + (j + 1) + ": ",
          select(NUCLEUS_OPTIONS.some(o => o[0] === nu.iso) ? NUCLEUS_OPTIONS : NUCLEUS_OPTIONS.concat([[nu.iso, nu.iso + (/^\d/.test(nu.iso) ? "" : " (natural)")]]),
                 nu.iso, v => { nu.iso = v; changed(); }, "Isotope"),
          labelled(" equivalent", countInput),
          labelled(" A", select([["iso", "isotropic"], ["axial", "axial"], ["rhombic", "rhombic"]], nu.amode, v => { nu.amode = v; changed(); }, "Hyperfine symmetry")),
          " ", remove);
        box.append(row);
      });
      if (c.nuclei.length < 12) {
        const add = document.createElement("button");
        add.type = "button"; add.textContent = "Add a nucleus (hyperfine)"; add.className = "ep-small";
        add.addEventListener("click", () => { c.nuclei.push({ iso: "14N", count: 1, amode: "iso" }); changed(); });
        const p = document.createElement("p"); p.append(add); box.append(p);
      }
      compsBox.append(box);
    });
  }

  function renderParams() {
    const table = document.createElement("table");
    table.className = "ep-table";
    table.innerHTML = "<thead><tr><th>Component</th><th>Parameter</th><th>Value</th><th>fit</th><th>± range</th><th>Fitted ± σ</th><th>95 % interval</th></tr></thead>";
    const body = document.createElement("tbody");
    let lastComp = 0;
    ids(model).forEach(id => {
      const q = model.params[id];
      const k = Number(/^c(\d+)/.exec(id)[1]);
      const tr = document.createElement("tr");
      if (k !== lastComp) tr.className = "ep-first";
      const tdC = document.createElement("td");
      if (k !== lastComp) { tdC.innerHTML = compName(k - 1); tdC.style.color = compColor(k - 1); }
      lastComp = k;
      const tdP = document.createElement("td"); tdP.textContent = label(id);
      const value = document.createElement("input");
      value.type = "number"; value.step = "any"; value.value = String(q.value); value.style.width = "7.5rem";
      value.setAttribute("aria-label", label(id) + " value");
      value.addEventListener("input", () => { const v = Number(value.value); if (value.value !== "" && Number.isFinite(v)) { q.value = v; delete fitted[id]; stale(tr); modelChanged(); } });
      const fit = document.createElement("input");
      fit.type = "checkbox"; fit.checked = Boolean(q.fit); fit.setAttribute("aria-label", "fit " + label(id));
      fit.addEventListener("change", () => { q.fit = fit.checked; paramsBox.firstChild.replaceWith(fitGroups()); });
      const vary = document.createElement("input");
      vary.type = "number"; vary.step = "any"; vary.min = "0"; vary.value = String(q.vary); vary.style.width = "6rem";
      vary.setAttribute("aria-label", label(id) + " range");
      vary.addEventListener("input", () => { const v = Number(vary.value); if (vary.value !== "" && v >= 0) q.vary = v; });
      const tdF = document.createElement("td"), tdCI = document.createElement("td");
      const f = fitted[id];
      if (f) {
        tdF.textContent = fmt(q.value, 6) + " ± " + fmt(f.std, 2);
        tdCI.textContent = "[" + fmt(f.ci95[0], 5) + ", " + fmt(f.ci95[1], 5) + "]";
        if (f.at_bound) { tdF.textContent += " ⚠"; tdF.title = "At the edge of its range: widen the range and fit again."; }
      }
      const cells = [tdC, tdP, value, fit, vary, tdF, tdCI].map(x => {
        if (x.tagName === "TD") return x;
        const td = document.createElement("td"); td.append(x); return td;
      });
      tr.append(...cells);
      body.append(tr);
    });
    table.append(body);
    paramsBox.replaceChildren(fitGroups(), table);
  }

  // switches above the table that tick or untick "fit" for a whole kind of parameter at once
  const FIT_GROUPS = [
    ["g values", /\.g\d$/],
    ["line widths & strains", /\.(lwG|lwL|gs\d|hs\d|as\d)$/],
    ["hyperfine couplings", /\.n\d+\.A\d$/],
    ["weights", /\.weight$/],
    ["D and E", /\.(D|E)$/],
  ];
  function fitGroups() {
    const row = document.createElement("p");
    row.className = "ep-fitgroups";
    row.append("Fit: ");
    const all = ids(model);
    FIT_GROUPS.forEach(([text, re]) => {
      const members = all.filter(id => re.test(id));
      if (!members.length) return;
      const on = members.filter(id => model.params[id].fit).length;
      const l = check(text, on === members.length, v => { members.forEach(id => { model.params[id].fit = v; }); renderParams(); });
      const box = l.querySelector("input");
      box.indeterminate = on > 0 && on < members.length;
      box.setAttribute("aria-label", "fit all " + text);
      l.title = (on === members.length ? "All " : on ? on + " of " + members.length + " " : "None of the ") + text + " fitted; click to " + (on === members.length ? "hold them fixed" : "fit them all");
      row.append(l, " ");
    });
    return row;
  }
  function stale(tr) { const cells = tr.querySelectorAll("td"); if (cells.length > 6) { cells[5].textContent = ""; cells[6].textContent = ""; } }

  function renderNucleusTargets() {
    const sel = $("ep-nuc-comp"), keep = Number(sel.value) || 0;
    sel.replaceChildren(...model.components.map((_, k) => option(String(k), "component " + (k + 1), k === keep)));
    if (keep >= model.components.length) sel.value = "0";
  }

  function renderNames() {
    namesBox.replaceChildren();
    model.components.forEach((c, k) => {
      const p = document.createElement("p");
      const input = document.createElement("input");
      input.type = "text"; input.value = names[k] || ""; input.placeholder = "component " + (k + 1); input.style.width = "14rem";
      input.setAttribute("aria-label", "Name of component " + (k + 1));
      input.addEventListener("input", () => { names[k] = input.value; draw(); renderComponentTitles(); });
      const color = window.FigureExport.colorInput(compColor(k), v => { compColors[k] = v; draw(); renderComponentTitles(); }, "", "Color of component " + (k + 1));
      const width = window.FigureExport.sizeInput(compWidth(k), v => { compWidths[k] = v; draw(); }, "width ", "Line width of component " + (k + 1), { min: 0.25, max: 20, step: 0.25 });
      p.append("Component " + (k + 1) + " ", input, color, width);
      namesBox.append(p);
    });
  }
  function renderComponentTitles() {
    compsBox.querySelectorAll(".ep-comp").forEach((box, k) => {
      box.style.borderLeft = "4px solid " + compColor(k);
      const t = box.querySelector("strong"); if (t) t.innerHTML = compName(k) + ":";
    });
    paramsBox.querySelectorAll("tr.ep-first td:first-child").forEach(td => {
      const k = model.components.findIndex((_, i) => td.innerHTML === compName(i));
      if (k >= 0) td.style.color = compColor(k);
    });
    renderParams();
  }

  ncompInput.addEventListener("change", () => {
    const n = Math.max(1, Math.min(4, Math.round(Number(ncompInput.value) || 1)));
    ncompInput.value = String(n);
    while (model.components.length < n) model.components.push(defaultComponent());
    if (model.components.length > n) {
      model.components.length = n;
      Object.keys(model.params).forEach(id => { if (Number(/^c(\d+)/.exec(id)[1]) > n) delete model.params[id]; });
    }
    ensureParams(model);
    renderComponents(); renderParams(); renderNames(); renderNucleusTargets(); modelChanged();
  });

  // ------------------------------------------------------------------ talking to Python
  function ranges(text) {
    return String(text || "").split(/[,;]+/).map(s => s.trim()).filter(Boolean).map(s => {
      const m = /^(-?\d*\.?\d+(?:e[-+]?\d+)?)\s*(?:-|–|—|to|\.\.)\s*(-?\d*\.?\d+(?:e[-+]?\d+)?)$/i.exec(s);
      return m ? [Number(m[1]), Number(m[2])] : null;
    }).filter(Boolean);
  }
  function processSettings() {
    const lo = num(loInput), hi = num(hiInput);
    return { mode: blMode.value, order: Math.max(0, Math.min(6, Math.round(num(blOrder) ?? 4))), signal: ranges(blSignal.value),
             crop: lo !== null && hi !== null ? [lo, hi] : null };
  }
  function expSettings() {
    const e = { mwFreq: num(freqInput), modAmp: num(modInput), harmonic: Number(harmonicSelect.value), temperature: num(tempInput),
                gridSize: num(gridInput), nPoints: num(nptsInput) || 2048, rangeLo: num(loInput), rangeHi: num(hiInput) };
    if (!(e.mwFreq > 0)) throw new Error("set the microwave frequency");
    if (!proc && (e.rangeLo === null || e.rangeHi === null)) {
      // no spectrum: a field range around the g values of the model
      const gs = [];
      ids(model).forEach(id => { if (/\.g\d$/.test(id)) gs.push(model.params[id].value); });
      const bLo = G_FACTOR * e.mwFreq / Math.max(...gs), bHi = G_FACTOR * e.mwFreq / Math.min(...gs);
      const pad = Math.max(10, 0.15 * (bHi - bLo));
      e.rangeLo = +(bLo - pad).toFixed(1); e.rangeHi = +(bHi + pad).toFixed(1);
      loInput.value = String(e.rangeLo); hiInput.value = String(e.rangeHi);
    }
    return e;
  }
  function fitSettings() {
    return { algorithm: algSelect.value, target: targetSelect.value, baseline: fitBaseSelect.value, exclude: ranges(excludeInput.value),
             maxTime: num(maxTimeInput), seed: num(seedInput), global: $("ep-global").checked, widen: $("ep-widen").checked,
             structure: $("ep-structure").value };
  }
  // the spectrum and its baseline correction are sent again to a worker that was restarted (after Stop)
  async function ensureData() {
    if (!files || workerHasData) return;
    await client.call("load", { files: files.map(f => f.name), unit: unitSelect.value, freq: num(freqInput) }, null, files);
    proc = await client.call("process", processSettings());
    workerHasData = true;
  }

  // ------------------------------------------------------------------ loading a spectrum
  fileInput.addEventListener("change", async () => {
    const list = Array.from(fileInput.files || []);
    if (!list.length) return;
    if (task === "fit") client.terminate();
    try {
      setTask("busy");
      status.textContent = "Reading " + list.map(f => f.name).join(", ") + "…";
      files = await Promise.all(list.map(async f => ({ name: f.name, buffer: await f.arrayBuffer() })));
      workerHasData = false;
      const r = await client.call("load", { files: files.map(f => f.name), unit: unitSelect.value, freq: num(freqInput) }, null, files);
      raw = r;
      const info = r.info;
      fileName = String(info.name || list[0].name).replace(/\.(dta|dsc|spc|par|txt|csv|asc|dat)$/i, "");
      if (info.mwFreq) freqInput.value = String(+info.mwFreq.toFixed(6));
      modInput.value = info.modAmp ? String(+info.modAmp.toFixed(4)) : modInput.value;
      harmonicSelect.value = String(info.harmonic ?? 1);
      if (info.temperature) tempInput.value = String(info.temperature);
      loInput.value = ""; hiInput.value = "";
      loInput.placeholder = fmt(r.x[0], 6); hiInput.placeholder = fmt(r.x[r.x.length - 1], 6);
      fitResult = null; fitted = {}; startValues = null; reportPre.style.display = "none";
      // a first guess of the signal for the baseline
      const auto = await client.call("process", Object.assign(processSettings(), { signal: [], auto: true }));
      if (auto.auto) blSignal.value = auto.auto.map(v => v.toFixed(1)).join("-");
      proc = auto;
      workerHasData = true;
      const bits = [info.format, info.points + " points", fmt(r.x[0], 5) + "–" + fmt(r.x[r.x.length - 1], 5) + " mT"];
      if (info.mwFreq) bits.push(fmt(info.mwFreq, 7) + " GHz"); else bits.push("no microwave frequency in the file: type it above");
      if (info.modAmp) bits.push("modulation " + fmt(info.modAmp, 3) + " mT");
      if (info.power_mW) bits.push(fmt(info.power_mW, 3) + " mW");
      if (info.unit_guessed) bits.push("field unit guessed as " + (info.unit_in_file === "g" ? "G" : info.unit_in_file) + " (set it above if wrong)");
      if (info.resampled) bits.push("put on an evenly spaced field axis");
      dataInfo.textContent = bits.join("; ") + ".";
      setTask(null);
      live = true;
      status.textContent = "Spectrum loaded. Set up the spin system, then Simulate or Fit.";
      draw();
      simulate();
    } catch (error) {
      setTask(null);
      if (String(error.message) !== "stopped") status.textContent = "Could not read the spectrum: " + error.message;
    } finally {
      fileInput.value = "";
    }
  });

  let processTimer = null;
  function reprocess() {
    clearTimeout(processTimer);
    processTimer = setTimeout(async () => {
      if (!files || task === "fit") return;
      try {
        await ensureData();
        proc = await client.call("process", processSettings());
        fitted = {}; renderParams();
        draw();
        simulate();
      } catch (error) { status.textContent = "Baseline: " + error.message; }
    }, 250);
  }
  [blMode, blOrder, blSignal, loInput, hiInput].forEach(el => el.addEventListener("input", reprocess));
  blMode.addEventListener("change", reprocess);
  unitSelect.addEventListener("change", () => {
    if (!files) return;
    // the unit changes how the file is read: read it again
    const transfer = new DataTransfer();
    files.forEach(f => transfer.items.add(new File([f.buffer], f.name)));
    fileInput.files = transfer.files;
    fileInput.dispatchEvent(new Event("change"));
  });
  blAuto.addEventListener("click", async () => {
    if (!files) return;
    try {
      await ensureData();
      const r = await client.call("process", Object.assign(processSettings(), { signal: [], auto: true }));
      if (r.auto) blSignal.value = r.auto.map(v => v.toFixed(1)).join("-");
      proc = r; draw(); simulate();
    } catch (error) { status.textContent = "Could not find the signal: " + error.message; }
  });

  // ------------------------------------------------------------------ simulate, guess, fit
  let simTimer = null, simBusy = false, simAgain = false;
  function modelChanged() { if (live && task !== "fit") { clearTimeout(simTimer); simTimer = setTimeout(simulate, 200); } }
  [freqInput, modInput, harmonicSelect, tempInput, gridInput, nptsInput, fitBaseSelect, excludeInput].forEach(el => el.addEventListener("change", modelChanged));

  async function simulate() {
    if (task === "fit") return;
    if (simBusy) { simAgain = true; return; }
    simBusy = true;
    try {
      const exp = expSettings();
      await ensureData();
      const t0 = performance.now();
      const c = await client.call("simulate", { model, exp, fit: fitSettings() });
      curves = c;
      live = true;
      draw();
      csvButton.disabled = matlabButton.disabled = pythonButton.disabled = false;
      torchButton.disabled = !proc;
      const ms = performance.now() - t0;
      fitStatus.textContent = (proc ? "Simulation: rmsd " + fmt(c.rmsd, 4) + " (scaled to the data). " : "Simulation. ") + "(" + fmt(ms / 1000, 2) + " s)";
      if (/Python is ready|Loading|Installing/.test(status.textContent)) status.textContent = proc ? "Spectrum loaded." : "Simulated.";
    } catch (error) {
      if (String(error.message) !== "stopped") fitStatus.textContent = "Could not simulate: " + error.message;
    } finally {
      simBusy = false;
      if (simAgain) { simAgain = false; simulate(); }
    }
  }
  simButton.addEventListener("click", () => { live = true; simulate(); });

  guessButton.addEventListener("click", async () => {
    try {
      await ensureData();
      const r = await client.call("guess", { mwFreq: num(freqInput), harmonic: Number(harmonicSelect.value) });
      const c = model.components[0];
      c.S = "0.5";
      // the symmetry the user chose is kept; 'detect' keeps three g values for the automatic fit to sort out
      ensureParams(model);
      if (c.gmode === "iso") {
        model.params["c1.g1"].value = +r.g[1].toFixed(4);
      } else if (c.gmode === "axial") {
        // the two closest principal values make g⊥, the third g∥
        const low = Math.abs(r.g[1] - r.g[2]) < Math.abs(r.g[0] - r.g[1]);
        const gpar = low ? r.g[0] : r.g[2];
        const gperp = low ? (r.g[1] + r.g[2]) / 2 : (r.g[0] + r.g[1]) / 2;
        model.params["c1.g1"].value = +gperp.toFixed(4); model.params["c1.g2"].value = +gpar.toFixed(4);
      } else {
        r.g.forEach((g, j) => { model.params["c1.g" + (j + 1)].value = +g.toFixed(4); });
      }
      const symText = { iso: "isotropic", axial: "axial", rhombic: "rhombic" }[r.symmetry] || "";
      const lwId = c.lw === "lorentz" ? "c1.lwL" : "c1.lwG";
      // with resolved hyperfine lines and nuclei in the model, the width of one line, not of the envelope
      const lwpp = r.lw_line && c.nuclei.some(nu => nu.iso) ? r.lw_line : r.lw;
      const lw = lwpp * (c.lwtype === "fwhm" ? LWPP_TO_FWHM[lwId.slice(3)] : 1);   // the estimate is peak to peak
      model.params[lwId].value = +lw.toFixed(2);
      model.params[lwId].vary = +Math.max(0.5, 0.75 * lw).toFixed(2);
      fitted = {};
      renderComponents(); renderParams();
      status.textContent = "Estimated g = " + r.g.map(g => g.toFixed(3)).join(", ") + " (at " + r.fields.map(b => b.toFixed(1)).join(", ") + " mT) and a line width of " + lwpp.toFixed(2) + " mT; the spectrum looks " + symText +
        (c.gmode === "auto" ? " (the automatic fit decides)." : ".") +
        (r.ripples && r.ripples.length ? " Resolved structure: " + r.ripples.map(q => q.period.toFixed(2) + " mT apart near " + q.field.toFixed(0) + " mT (≈ " + q.A.toFixed(0) + " MHz)").join("; ") +
          (c.nuclei.some(nu => nu.iso) ? "; the automatic fit starts couplings there." : "; add the nuclei that split it.") : "");
      live = true;
      simulate();
    } catch (error) { status.textContent = "Could not estimate g: " + error.message; }
  });

  // ------------------------------------------------------------------ which nuclei: from a formula or the structure viewer
  const METALS = new Set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Th U".split(" "));
  function applyNuclei(r, source) {
    const note = $("ep-nuc-note");
    const k = Math.min(Number($("ep-nuc-comp").value) || 0, model.components.length - 1);
    const c = model.components[k], pre = "c" + (k + 1) + ".";
    Object.keys(model.params).forEach(id => { if (id.startsWith(pre + "n")) delete model.params[id]; });
    c.nuclei = r.nuclei.map(n => ({ iso: n.iso, count: n.count, amode: n.amode }));
    r.nuclei.forEach((n, j) => n.A.forEach((a, q) => { model.params[pre + "n" + (j + 1) + ".A" + (q + 1)] = { value: a, fit: true, vary: a }; }));
    ensureParams(model);
    fitted = {};
    renderComponents(); renderParams();
    const lines = [];
    if (r.nuclei.length) lines.push("Put in " + compName(k).replace(/<[^>]+>/g, "") + ": " + r.nuclei.map(n => n.iso + (n.count > 1 ? " ×" + n.count : "") + " (" + n.note + ")").join("; ") + ".");
    else lines.push("No nuclei with a large enough magnetic abundance: the lines are fitted without hyperfine structure.");
    if (r.skipped.length) lines.push("Left out: " + r.skipped.join("; ") + ".");
    lines.push(...r.notes);
    lines.push("The couplings start at typical values with ± 100 % ranges (" + source + ").");
    note.textContent = lines.join(" ");
    modelChanged();
  }
  $("ep-nuc-formula").addEventListener("click", async () => {
    const formula = $("ep-formula").value.trim();
    if (!formula) { $("ep-nuc-note").textContent = "Type a formula first."; return; }
    try { applyNuclei(await client.call("nuclei", { formula }), "from the formula"); }
    catch (error) { $("ep-nuc-note").textContent = "Could not read the formula: " + error.message; }
  });
  $("ep-nuc-structure").addEventListener("click", async () => {
    const mv = window.__molview, s = mv && mv.structure;
    if (!s || !s.atoms || !s.atoms.length) { $("ep-nuc-note").textContent = "Open a structure in the crystal structure viewer first (Tools, Crystal structure viewer)."; return; }
    const metals = s.atoms.map((a, i) => i).filter(i => METALS.has(s.atoms[i].el));
    if (!metals.length) {
      // no metal: an organic radical; use the formula of the largest molecule
      const f = s.frags && s.frags[0] ? s.frags[0].formula : "";
      $("ep-formula").value = f;
      try { applyNuclei(await client.call("nuclei", { formula: f }), "no metal in the structure: from the formula of its largest molecule"); }
      catch (error) { $("ep-nuc-note").textContent = "Could not predict the nuclei: " + error.message; }
      return;
    }
    // the spin center: the first metal of the asymmetric unit; its fragment for the formula and the metal count
    const center = metals.find(i => !s.atoms[i].sym) ?? metals[0];
    const frag = s.frags ? s.frags.find(f => f.atoms.includes(center)) : null;
    const nMetals = frag ? frag.atoms.filter(i => METALS.has(s.atoms[i].el)).length : 1;
    const p = s.atoms[center].pos;
    const neighbours = [];
    s.bonds.forEach(([i, j]) => {
      const o = i === center ? j : j === center ? i : -1;
      if (o < 0) return;
      const q = s.atoms[o].pos;
      neighbours.push({ el: s.atoms[o].el, d: Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) });
    });
    // equivalent sets: the same element with bond lengths within 0.1 Å of each other
    const sites = [];
    [...new Set(neighbours.map(n => n.el))].forEach(el => {
      const ds = neighbours.filter(n => n.el === el).map(n => n.d).sort((a, b) => a - b);
      let group = [ds[0]];
      const flush = () => sites.push({ el, count: group.length, dist: group.reduce((a, b) => a + b, 0) / group.length });
      for (let q = 1; q < ds.length; q++) {
        if (ds[q] - ds[q - 1] > 0.1) { flush(); group = []; }
        group.push(ds[q]);
      }
      flush();
    });
    if (frag && frag.formula) $("ep-formula").value = frag.formula;
    try {
      applyNuclei(await client.call("nuclei", { center: s.atoms[center].el, sites, formula: frag ? frag.formula : "", metals: nMetals }),
                  "from " + (s.title || "the structure") + ", " + s.atoms[center].el + (s.atoms[center].label ? " (" + s.atoms[center].label + ")" : ""));
    } catch (error) { $("ep-nuc-note").textContent = "Could not predict the nuclei: " + error.message; }
  });

  async function runFit() {
    if (!files) { status.textContent = "Open a spectrum to fit."; return; }
    let exp;
    try { exp = expSettings(); } catch (error) { status.textContent = error.message; return; }
    const free = ids(model).filter(id => model.params[id].fit && model.params[id].vary > 0);
    if (!free.length) { status.textContent = "Tick fit (with a range above zero) for at least one parameter."; return; }
    startValues = {};
    ids(model).forEach(id => { startValues[id] = model.params[id].value; });
    lastProgress = null;
    fitted = {};
    setTask("fit");
    fitStatus.textContent = "Fitting " + free.length + " parameters with " + algSelect.options[algSelect.selectedIndex].text.replace(/ \(.*\)$/, "") + "… Press Stop to keep the best values so far.";
    try {
      await ensureData();
      const r = await client.call(isAuto() ? "autofit" : "fit", { model, exp, fit: fitSettings(), baseline: processSettings(), names: model.components.map((_, k) => names[k] || null) }, m => {
        if (m.type !== "progress") return;
        // progress goes on the graph only, so nothing else on the page moves while the fit runs
        lastProgress = m;
        curves = m.curves;
        draw();
      });
      if (r.model) {
        // the automatic fit chose the g symmetry of 'detect' components: take its model (symmetry, parameters, ranges)
        model.components.forEach((c, k) => { c.gmode = r.model.components[k].gmode; });
        Object.keys(model.params).forEach(id => { if (/^c\d+\.(g|gs|hs)\d$/.test(id)) delete model.params[id]; });
        Object.entries(r.model.params).forEach(([id, q]) => { if (/^c\d+\.(g|gs|hs)\d$/.test(id)) model.params[id] = q; });
        ensureParams(model);
        renderComponents();
      }
      Object.entries(r.values).forEach(([id, v]) => { if (model.params[id]) model.params[id].value = +Number(v).toPrecision(8); });
      fitted = r.table;
      fitResult = r;
      curves = r.curves;
      renderParams();
      draw();
      reportPre.textContent = r.report;
      reportPre.style.display = "block";
      reportButton.disabled = false;
      revertButton.disabled = false;
      // widened ranges are kept, so that a second fit starts from them
      if (r.ranges) r.widened.forEach(id => { const [a, b] = r.ranges[id]; const q = model.params[id]; if (q) q.vary = +Math.max(q.value - a, b - q.value).toPrecision(3); });
      renderParams();
      const edge = r.at_bound.length ? " At the edge of its range: " + r.at_bound.map(label).join(", ") + " (widen the range and fit again)." : "";
      const wider = r.widened && r.widened.length ? " Ranges widened: " + r.widened.map(label).join(", ") + "." : "";
      const sym = r.symmetry ? " g symmetry: " + Object.entries(r.symmetry).map(([c, v]) => compName(Number(c.slice(1)) - 1).replace(/<[^>]+>/g, "") + " " + { iso: "isotropic", axial: "axial", rhombic: "rhombic" }[v]).join(", ") + "." : "";
      fitStatus.textContent = "Done: rmsd " + fmt(r.rmsd, 4) + " after " + (r.nSims ?? r.nEvals) + " simulations in " + fmt(r.elapsed, 3) + " s." + sym + wider + edge;
    } catch (error) {
      if (String(error.message) === "stopped") {
        if (lastProgress && lastProgress.values) {
          if (lastProgress.gmodes) {
            // stopped while a symmetry was being tried: take the model the values belong to
            lastProgress.gmodes.forEach((g, k) => { if (model.components[k]) model.components[k].gmode = g; });
            ensureParams(model);
            renderComponents();
          }
          Object.entries(lastProgress.values).forEach(([id, v]) => { if (model.params[id]) model.params[id].value = +Number(v).toPrecision(8); });
          renderParams();
          revertButton.disabled = false;
          fitStatus.textContent = "Stopped after " + (lastProgress.nSims ?? lastProgress.nEvals) + " simulations; the table shows the best values reached (rmsd " + fmt(lastProgress.rmsd, 4) + "), without uncertainties.";
        } else fitStatus.textContent = "Stopped.";
      } else fitStatus.textContent = "The fit failed: " + error.message;
    } finally {
      setTask(null);
      draw();   // without the progress line
    }
  }
  fitButton.addEventListener("click", runFit);
  // esfit's residual targets apply to esfit only; the global search and widening to the automatic method only
  function isAuto() { return algSelect.value === "auto" || algSelect.value === "adam"; }
  function methodChanged() {
    const auto = isAuto();
    targetSelect.disabled = auto;
    $("ep-auto-row").style.display = auto ? "" : "none";
  }
  algSelect.addEventListener("change", methodChanged);
  methodChanged();
  stopButton.addEventListener("click", () => { fitStatus.textContent = "Stopping…"; client.terminate(); });
  revertButton.addEventListener("click", () => {
    if (!startValues) return;
    Object.entries(startValues).forEach(([id, v]) => { if (model.params[id]) model.params[id].value = v; });
    fitted = {}; renderParams();
    fitStatus.textContent = "Back to the values before the fit.";
    simulate();
  });

  function setTask(t) {
    task = t;
    const fitting = t === "fit";
    fitButton.disabled = fitting || !files;
    stopButton.disabled = !fitting;
    simButton.disabled = fitting;
    guessButton.disabled = fitting || !files;
    blAuto.disabled = fitting || !files;
    root.classList.toggle("ep-fitting", fitting);
  }

  // ------------------------------------------------------------------ plot
  const axisStyle = { showline: true, mirror: false, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
  function xOf(xs) {
    const mode = xaxisSelect.value, nu = num(freqInput) || 9.4;
    if (mode === "g") return xs.map(b => b * 10);
    if (mode === "gval") return xs.map(b => G_FACTOR * nu / b);
    return xs;
  }
  function xTitle() { return { mt: "Magnetic field / mT", g: "Magnetic field / G", gval: "g" }[xaxisSelect.value]; }

  function figure() {
    const traces = [];
    const view = (root.querySelector('input[name="ep-view"]:checked') || {}).value || "fit";
    const nu = num(freqInput) || 9.4;
    const gOf = xs => xs.map(b => G_FACTOR * nu / b);
    const hover = "%{customdata[0]:.2f} mT, g = %{customdata[1]:.4f}<extra></extra>";
    const cd = xs => xs.map((b, i) => [b, gOf(xs)[i]]);
    const shapes = [];
    const resShown = view === "fit" && proc && curves && curves.residual && showRes.checked;
    if (view === "raw" && proc) {
      traces.push({ type: "scatter", mode: "lines", x: xOf(proc.x), y: proc.raw, name: "measured", customdata: cd(proc.x), hovertemplate: hover,
                    line: { color: pickedColor("ep-color-data", "#1a1a1a"), width: sizeOf("ep-width-data", 1.5) } });
      traces.push({ type: "scatter", mode: "lines", x: xOf(proc.x), y: proc.baseline, name: "baseline", hoverinfo: "skip",
                    line: { color: "#d62728", width: 1.5, dash: "dash" } });
      processSettings().signal.forEach(([a, b]) => {
        const xa = xOf([a])[0], xb = xOf([b])[0];
        shapes.push({ type: "rect", xref: "x", yref: "paper", x0: Math.min(xa, xb), x1: Math.max(xa, xb), y0: 0, y1: 1, fillcolor: "rgba(31,119,180,0.08)", line: { width: 0 }, layer: "below" });
      });
    } else {
      if (proc) traces.push({ type: "scatter", mode: "lines", x: xOf(proc.x), y: proc.y, name: "data", customdata: cd(proc.x), hovertemplate: hover,
                              line: { color: pickedColor("ep-color-data", "#1a1a1a"), width: sizeOf("ep-width-data", 1.5) } });
      if (curves && curves.total) {
        const cx = xOf(curves.x);
        // "below the spectrum": the simulation (and its components) moved down so that it clears the data
        let shift = 0;
        if (proc && $("ep-layout").value === "stack") {
          const lo = a => a.reduce((m, v) => (v < m ? v : m), Infinity), hi = a => a.reduce((m, v) => (v > m ? v : m), -Infinity);
          const simTop = Math.max(hi(curves.total), ...(showComps.checked && curves.components.length > 1 ? curves.components.map(hi) : [-Infinity]));
          const dataLo = lo(proc.y), span = hi(proc.y) - dataLo;
          shift = dataLo - simTop - 0.08 * span;
        }
        const down = y => (shift ? y.map(v => v + shift) : y);
        if (showComps.checked && curves.components.length > 1) {
          curves.components.forEach((y, k) => traces.push({ type: "scatter", mode: "lines", x: cx, y: down(y), name: compName(k), hoverinfo: "skip",
                                                            line: { color: compColor(k), width: compWidth(k) } }));
        }
        traces.push({ type: "scatter", mode: "lines", x: cx, y: down(curves.total), name: Object.keys(fitted).length ? "fit" : "simulation",
                      customdata: proc ? null : cd(curves.x), hovertemplate: proc ? undefined : hover, hoverinfo: proc ? "skip" : undefined,
                      line: { color: pickedColor("ep-color-sim", "#d62728"), width: sizeOf("ep-width-sim", 2) } });
        if (resShown) traces.push({ type: "scatter", mode: "lines", x: cx, y: curves.residual, xaxis: "x2", yaxis: "y2", showlegend: false, hoverinfo: "skip",
                                    line: { color: pickedColor("ep-color-res", "#7f7f7f"), width: sizeOf("ep-width-res", 1) } });
        if (curves.mask && proc) {
          ranges(excludeInput.value).forEach(([a, b]) => {
            const xa = xOf([a])[0], xb = xOf([b])[0];
            shapes.push({ type: "rect", xref: "x", yref: "paper", x0: Math.min(xa, xb), x1: Math.max(xa, xb), y0: 0, y1: 1, fillcolor: "rgba(127,127,127,0.12)", line: { width: 0 }, layer: "below" });
          });
        }
      }
    }
    const reversed = xaxisSelect.value === "gval";
    const annotations = [];
    if (task === "fit" && lastProgress) {
      const m = lastProgress;
      annotations.push({ xref: "paper", yref: "paper", x: 0, y: 1, xanchor: "left", yanchor: "bottom", showarrow: false, align: "left",
                         font: { size: 12, color: "#555" },
                         text: "Fitting" + (m.stage ? ": " + m.stage : "") + " · " + (m.nSims ?? m.nEvals) + " simulations · rmsd " + fmt(m.rmsd, 4) + " · " + fmt(m.elapsed, 3) + " s" });
    }
    const layout = {
      margin: { l: 40, r: 20, t: 26, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", annotations,
      showlegend: traces.length > 1, legend: { x: 1, xanchor: "right", y: resShown ? 0.74 : 1, yanchor: "top", bgcolor: "rgba(255,255,255,0.6)", font: { size: 13 } },
      xaxis: Object.assign({}, axisStyle, { anchor: "y", domain: [0, 1], autorange: reversed ? "reversed" : true, title: { text: xTitle(), font: { size: 18 } } }),
      yaxis: Object.assign({}, axisStyle, { domain: [0, resShown ? 0.76 : 1], showticklabels: false, ticks: "", title: { text: "", font: { size: 18 } } }),
      shapes
    };
    if (resShown) {
      layout.xaxis2 = Object.assign({}, axisStyle, { anchor: "y2", matches: "x", showticklabels: false, ticks: "" });
      layout.yaxis2 = Object.assign({}, axisStyle, { domain: [0.82, 1], showticklabels: false, ticks: "", title: { text: "residual", font: { size: 14 } } });
      layout.shapes = shapes.concat([{ type: "line", xref: "x2 domain", yref: "y2", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#bbb", width: 1 }, layer: "below" }]);
      // the residual panel uses the same vertical scale as the spectrum, so its size reads directly against the data
      const span = Math.max(...proc.y) - Math.min(...proc.y);
      const r = Math.max(span * 0.12, 1.1 * Math.max(...curves.residual.map(Math.abs)));
      layout.yaxis2.range = [-r, r];
    }
    return { data: traces, layout };
  }
  function draw() {
    if (typeof Plotly === "undefined") { status.textContent = "The Plotly library did not load. Check your internet connection."; return; }
    if (!proc && !(curves && curves.total)) { Plotly.purge(plot); return; }
    const fig = figure();
    window.FigureExport.react(plot, fig.data, fig.layout, { responsive: true, displaylogo: false });
  }
  root.querySelectorAll('input[name="ep-view"]').forEach(r => r.addEventListener("change", draw));
  [showComps, showRes, xaxisSelect, $("ep-layout")].forEach(el => el.addEventListener("change", draw));
  let styleQueued = false;
  ["ep-color-data", "ep-width-data", "ep-color-sim", "ep-width-sim", "ep-color-res", "ep-width-res"].forEach(id => $(id).addEventListener("input", () => {
    if (styleQueued) return;
    styleQueued = true;
    setTimeout(() => { styleQueued = false; draw(); }, 30);
  }));

  // ------------------------------------------------------------------ saving
  function download(blob, name) { window.FigureExport.download(blob, name); }
  async function saveImage(format) {
    if (!plot.data || !plot.data.length) { status.textContent = "Nothing to save yet."; return; }
    try { await window.FigureExport.savePlot(plot, format, fileName + "_epr", 0.7); }
    catch (error) { status.textContent = "Could not save the image: " + error.message; }
  }
  $("ep-png").addEventListener("click", () => saveImage("png"));
  $("ep-svg").addEventListener("click", () => saveImage("svg"));
  csvButton.addEventListener("click", () => {
    const nu = num(freqInput) || 9.4;
    const x = proc ? proc.x : (curves ? curves.x : null);
    if (!x) return;
    const sameAxis = curves && curves.x.length === x.length;
    const head = ["field_mT", "g_value"];
    if (proc) head.push("measured", "baseline", "corrected");
    if (sameAxis) { head.push("simulation"); curves.components.forEach((_, k) => head.push("component_" + (k + 1))); if (curves.residual) head.push("residual"); }
    const rows = [head.join(",")];
    for (let i = 0; i < x.length; i++) {
      const row = [x[i], G_FACTOR * nu / x[i]];
      if (proc) row.push(proc.raw[i], proc.baseline[i], proc.y[i]);
      if (sameAxis) { row.push(curves.total[i]); curves.components.forEach(c => row.push(c[i])); if (curves.residual) row.push(curves.residual[i]); }
      rows.push(row.map(v => (Number.isFinite(v) ? +v.toPrecision(10) : "")).join(","));
    }
    download(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }), fileName + "_epr_curves.csv");
  });
  reportButton.addEventListener("click", () => { if (fitResult) download(new Blob([fitResult.report + "\n"], { type: "text/plain" }), fileName + "_epr_fit_report.txt"); });
  async function saveScript(kind) {
    try {
      const exp = expSettings();
      await ensureData();
      const r = await client.call("simulate", { model, exp, fit: fitSettings(), scripts: true, baseline: processSettings(), names: model.components.map((_, k) => names[k] || null) });
      download(new Blob([r[kind]], { type: "text/plain" }), fileName + { matlab: "_easyspin.m", python: "_easyspyn.py", torchspin: "_torchspin_fit.py" }[kind]);
    } catch (error) { status.textContent = "Could not write the script: " + error.message; }
  }
  matlabButton.addEventListener("click", () => saveScript("matlab"));
  pythonButton.addEventListener("click", () => saveScript("python"));
  torchButton.addEventListener("click", () => saveScript("torchspin"));

  saveParamsButton.addEventListener("click", () => {
    const state = { tool: "cw-epr", version: 1, model, names: model.components.map((_, k) => names[k] || ""),
                    experiment: { mwFreq: num(freqInput), modAmp: num(modInput), harmonic: Number(harmonicSelect.value), temperature: num(tempInput) },
                    baseline: processSettings(), fit: fitSettings() };
    download(new Blob([JSON.stringify(state, null, 2)], { type: "application/json" }), fileName + "_epr_params.json");
  });
  loadParamsInput.addEventListener("change", async () => {
    const file = loadParamsInput.files && loadParamsInput.files[0];
    loadParamsInput.value = "";
    if (!file) return;
    try {
      const s = JSON.parse(await file.text());
      if (s.tool !== "cw-epr" || !s.model || !Array.isArray(s.model.components)) throw new Error("this is not a parameter file of this tool");
      model = s.model;
      model.components.forEach(c => { c.nuclei = c.nuclei || []; c.S = String(c.S); });
      ensureParams(model);
      names = (s.names || []).map(String);
      ncompInput.value = String(model.components.length);
      if (s.baseline) {
        blMode.value = s.baseline.mode || "poly"; blOrder.value = String(s.baseline.order ?? 4);
        blSignal.value = (s.baseline.signal || []).map(r => r.join("-")).join(", ");
      }
      if (s.fit) {
        algSelect.value = s.fit.algorithm || "auto"; methodChanged(); targetSelect.value = s.fit.target || "fcn"; fitBaseSelect.value = s.fit.baseline || "none";
        excludeInput.value = (s.fit.exclude || []).map(r => r.join("-")).join(", ");
        if (s.fit.structure) $("ep-structure").value = s.fit.structure;
      }
      if (s.experiment && !raw) {
        if (s.experiment.mwFreq) freqInput.value = String(s.experiment.mwFreq);
        if (s.experiment.modAmp) modInput.value = String(s.experiment.modAmp);
        harmonicSelect.value = String(s.experiment.harmonic ?? 1);
      }
      fitted = {};
      renderComponents(); renderParams(); renderNames(); renderNucleusTargets();
      status.textContent = "Parameters loaded.";
      if (files) reprocess(); else if (live) simulate();
    } catch (error) { status.textContent = "Could not load the parameters: " + error.message; }
  });

  // ------------------------------------------------------------------ reset (from the Reset tool button, after confirmation)
  root.addEventListener("tool-reset", () => {
    if (task === "fit") client.terminate();
    clearTimeout(simTimer); clearTimeout(processTimer);
    root.querySelectorAll("input, select, textarea").forEach(el => {
      if (el.type === "file") { el.value = ""; return; }
      if (el.type === "checkbox" || el.type === "radio") el.checked = el.defaultChecked;
      else if (el.tagName === "SELECT") { const i = Array.from(el.options).findIndex(o => o.defaultSelected); el.selectedIndex = i >= 0 ? i : 0; }
      else el.value = el.defaultValue;
    });
    loInput.placeholder = "start"; hiInput.placeholder = "end";
    methodChanged();
    files = null; workerHasData = false; raw = null; proc = null; curves = null; fitResult = null; fitted = {}; startValues = null; lastProgress = null;
    live = false; names = []; compColors = []; compWidths = []; fileName = "simulation";
    model = defaultModel(1);
    renderComponents(); renderParams(); renderNames(); renderNucleusTargets();
    reportPre.style.display = "none"; reportPre.textContent = "";
    dataInfo.textContent = ""; fitStatus.textContent = "";
    csvButton.disabled = reportButton.disabled = matlabButton.disabled = pythonButton.disabled = revertButton.disabled = torchButton.disabled = true;
    if (typeof Plotly !== "undefined") Plotly.purge(plot);
    setTask(null);
    status.textContent = "Ready. Choose a spectrum, or set up a model and press Simulate.";
  });

  renderComponents(); renderParams(); renderNames(); renderNucleusTargets();
  setTask(null);
})();
