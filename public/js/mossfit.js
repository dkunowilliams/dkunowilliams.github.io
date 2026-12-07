/*
 * mossfit.js - the Mössbauer fitting tool. The fitting itself is the mossfit Python package (numpy + scipy), run through
 * Pyodide in a web worker (mossfit-worker.js); this file is the page: controls, parameter table, plot, replay and exports.
 */
(function () {
  "use strict";

  const root = document.getElementById("mf");
  if (!root) return;
  const $ = id => document.getElementById(id);

  const fileInput = $("mf-file");
  const isoInput = $("mf-iso"), reverseBox = $("mf-reverse"), dataInfo = $("mf-data-info");
  const shapeSelect = $("mf-shape"), nInput = $("mf-n"), equalBox = $("mf-equal"), symBox = $("mf-sym"), sharedBox = $("mf-shared");
  const fitGlBox = $("mf-fitgl"), fitSlopeBox = $("mf-fitslope"), wmossBox = $("mf-wmoss");
  const methodSelect = $("mf-method"), maxEvalsInput = $("mf-maxevals"), restartsInput = $("mf-restarts"), varproBox = $("mf-varpro");
  const clearButton = $("mf-clear"), sigmaBox = $("mf-sigma");
  const guessButton = $("mf-guess"), fitButton = $("mf-fit"), stopButton = $("mf-stop"), compareButton = $("mf-compare");
  const status = $("mf-status"), plot = $("mf-plot"), chiPlot = $("mf-chi-plot"), namesBox = $("mf-names");
  const gifRow = $("mf-gif-row");
  const replayRow = $("mf-replay-row"), playButton = $("mf-play"), slider = $("mf-slider"), replayInfo = $("mf-replay-info");
  const paramsBox = $("mf-params"), reportPre = $("mf-report"), comparePre = $("mf-compare-out");
  const saveReport = $("mf-save-report"), saveJson = $("mf-save-json"), saveCsv = $("mf-save-csv"), saveParams = $("mf-save-params"), loadParams = $("mf-load-params");

  const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]; // one per doublet, in order
  // colors can be changed with the pickers: data and total fit (in the page), each doublet (next to its name)
  let doubletColors = [], doubletFills = []; // line and shading color of each doublet (the shading follows the line until set)
  const doubletColor = k => doubletColors[k] || COLORS[k % COLORS.length];
  const doubletFill = k => doubletFills[k] || doubletColor(k);
  let doubletWidths = [];
  const doubletWidth = k => doubletWidths[k] || 3;
  const sizeOf = (id, fallback) => window.FigureExport.sizeOf(id, fallback);
  const fillOpacity = () => { const v = parseFloat(($("mf-fill-opacity") || {}).value); return v >= 0 && v <= 100 ? v / 100 : 0.22; };
  const pickedColor = (id, fallback) => { const el = document.getElementById(id); return (el && el.value) || fallback; };
  const LABELS = { delta: "δ (mm/s)", deq: "ΔEQ (mm/s)", wL: "Γ left", wR: "Γ right", ratio: "A_R/A_L", area: "area", base: "baseline", slope: "slope", gammaL: "Γ Lorentz (Voigt)" };
  // [name on the website, name in Python]: Jekyll does not publish files whose names start with "_", so __init__.py is served as init.py
  const PY_FILES = [["mossweb.py", "mossweb.py"], ["mossfit/init.py", "mossfit/__init__.py"], ["mossfit/data.py", "mossfit/data.py"], ["mossfit/model.py", "mossfit/model.py"],
                    ["mossfit/fitter.py", "mossfit/fitter.py"], ["mossfit/guess.py", "mossfit/guess.py"], ["mossfit/lineshapes.py", "mossfit/lineshapes.py"]];

  // ------------------------------------------------------------------ the Python worker
  function WorkerClient() {
    let worker = null, nextId = 1;
    const pending = new Map();
    const self = { onStatus: null };

    function failAll(error) {
      pending.forEach(p => p.reject(error));
      pending.clear();
    }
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
      worker.postMessage({ type: "init", pyodideUrl: root.dataset.pyodide, base: root.dataset.py, version: root.dataset.v || "", files: PY_FILES });
    }
    self.call = (cmd, payload, onMessage) => {
      start();
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject, onMessage });
        worker.postMessage({ type: "call", id, cmd, payload: JSON.stringify(payload) });
      }).then(json => {
        const reply = JSON.parse(json);
        if (!reply.ok) throw new Error(reply.error);
        return reply.result;
      });
    };
    // Stopping a fit ends the worker; the next command starts a fresh one
    self.terminate = () => {
      if (worker) { worker.terminate(); worker = null; }
      failAll(new Error("stopped"));
    };
    return self;
  }
  const client = window.__MF_CLIENT ? window.__MF_CLIENT(root) : WorkerClient();
  client.onStatus = text => { status.textContent = text; };

  // ------------------------------------------------------------------ state
  let rawText = null, fileName = "spectrum";
  let spec = null;              // { v, y, s } of the loaded spectrum
  let model = null;             // the model as a dict (see mossfit.model.DoubletModel.to_dict); edited here, sent to Python for every command
  let result = null;            // the last completed fit
  let errorsValid = false;      // the errors in the table belong to the values shown
  let curves = null;            // curves currently plotted
  let frames = [];              // replay steps of the last fit: every evaluation
  let replayNames = null;       // parameter names for the value lists of the replay steps
  let task = null;              // "fit" | "other" while Python is busy
  let lastFrame = null;
  let playTimer = null, replayBusy = false;

  const num = el => (el.value === "" || !Number.isFinite(Number(el.value)) ? null : Number(el.value));
  const fmt = (x, digits = 4) => (x === null || x === undefined || !Number.isFinite(x) ? "n/a" : String(+x.toPrecision(digits)));
  let names = [];               // legend names of the doublets, typed by the user
  let history = [];             // [evaluation, reduced χ²] of every evaluation in the last fit
  let bestChi = null;           // best reduced χ² so far in the running fit
  let showFit = false;          // false: only the raw data is drawn (a new file, or after Remove fit)
  let replayMark = null;        // step shown by the replay, marked on the χ² graph

  function texToHtml(input) {
    let t = String(input).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\$/g, "");
    t = t.replace(/\\([A-Za-z]+)(?![A-Za-z{])/g, (m, name) => (GREEK[name] !== undefined ? GREEK[name] : m));
    const wrap = { textit: "i", emph: "i", mathit: "i", it: "i", textbf: "b", mathbf: "b", bf: "b", underline: "u", ul: "u", textrm: "", mathrm: "", text: "", textnormal: "" };
    for (let guard = 0; guard < 50; guard++) {
      const before = t;
      t = t.replace(/\\([A-Za-z]+)\{([^{}]*)\}/g, (m, name, body) => (name in wrap ? (wrap[name] ? "<" + wrap[name] + ">" + body + "</" + wrap[name] + ">" : body) : m));
      t = t.replace(/\^\{([^{}]*)\}/g, "<sup>$1</sup>").replace(/_\{([^{}]*)\}/g, "<sub>$1</sub>");
      if (t === before) break;
    }
    t = t.replace(/\^([A-Za-z0-9+\-])/g, "<sup>$1</sup>").replace(/_([A-Za-z0-9+\-])/g, "<sub>$1</sub>");
    return t.replace(/\\[,; ]/g, " ");
  }
  function wrapLegend(html, maxChars) {
    const size = s => s.replace(/&[a-zA-Z#0-9]+;/g, "x").length;
    const parts = String(html).split(/(<[^>]*>)/).filter(s => s !== "");
    const open = [], lines = [];
    let line = "", len = 0;
    const endLine = () => {
      lines.push(line.replace(/ +$/, "") + open.slice().reverse().map(t => "</" + t.name + ">").join(""));
      line = open.map(t => t.tag).join(""); len = 0;
    };
    parts.forEach(p => {
      if (p.charAt(0) === "<") {
        const m = /^<(\/?)([a-zA-Z]+)/.exec(p);
        if (m && m[1]) { for (let i = open.length - 1; i >= 0; i--) if (open[i].name === m[2]) { open.splice(i, 1); break; } }
        else if (m && !/\/>$/.test(p)) open.push({ name: m[2], tag: p });
        line += p;
        return;
      }
      (p.match(/[^ _\-.,\/]+[ _\-.,\/]*|[ _\-.,\/]+/g) || []).forEach(chunk => {
        let word = chunk;
        const width = () => size(word.replace(/ +$/, ""));
        if (len > 0 && len + width() > maxChars) endLine();
        while (width() > maxChars) {
          // hard split of a very long unbroken word (entities are kept whole)
          let cut = 0, n = 0;
          const re = /&[a-zA-Z#0-9]+;|[\s\S]/g; let mm;
          while ((mm = re.exec(word)) !== null && n < maxChars) { cut = re.lastIndex; n++; }
          line += word.slice(0, cut); len += n; endLine();
          word = word.slice(cut);
        }
        line += word; len += size(word);
      });
    });
    if (lines.length === 0) return String(html);
    endLine();
    return lines.length === 1 ? String(html) : lines.join("<br>");
  }
  const doubletName = k => (names[k] && names[k].trim() ? texToHtml(names[k]) : "doublet " + (k + 1));

  const escapeHtml = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  function dataPayload() {
    return { name: fileName, text: rawText, opts: { iso_ref: num(isoInput) || 0, reverse: reverseBox.checked } };
  }
  function config() {
    return { shape: shapeSelect.value, n: Math.max(1, Math.min(8, Math.round(num(nInput) || 1))), equal_widths: equalBox.checked, sym_areas: symBox.checked,
             shared_width: sharedBox.checked, fit_gammaL: fitGlBox.checked, fit_slope: fitSlopeBox.checked, wmoss: wmossBox.checked };
  }
  function fitOptions() {
    return { method: methodSelect.value, max_evals: num(maxEvalsInput), restarts: Math.max(0, Math.round(num(restartsInput) || 0)), varpro: varproBox.checked, seed: 0 };
  }

  function setTask(next) {
    task = next;
    const idle = task === null, ready = idle && spec !== null && model !== null;
    guessButton.disabled = !ready; fitButton.disabled = !ready; compareButton.disabled = !ready;
    clearButton.disabled = !(idle && spec !== null && (showFit || result !== null || history.length > 0));
    stopButton.disabled = task !== "fit";
    saveParams.disabled = model === null;
  }
  setTask(null);

  // ------------------------------------------------------------------ plot
  const axisStyle = { showline: true, mirror: false, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
  const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")"; };

  function figure(c) {
    const traces = [];
    const withErrors = sigmaBox.checked;
    traces.push({ type: "scatter", mode: "markers", x: spec.v, y: spec.y, name: "data", xaxis: "x2", yaxis: "y", legendrank: 1,
                  marker: { size: sizeOf("mf-size-data", 6), color: pickedColor("mf-color-data", "#4d4d4d") },
                  error_y: withErrors ? { type: "data", array: spec.s, visible: true, thickness: 1, width: 0, color: "#b3b3b3" } : { visible: false } });
    let resLim = 1;
    const fitShown = showFit && c;
    if (fitShown) {
      traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.base, xaxis: "x2", yaxis: "y", showlegend: false, hoverinfo: "skip", line: { color: "#9c9c9c", width: 1.5, dash: "dash" } });
      c.doublets.forEach((curve, k) => {
        const color = doubletColor(k);
        // the baseline trace right before each doublet is what the doublet's fill reaches down from
        traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.base, xaxis: "x2", yaxis: "y", showlegend: false, hoverinfo: "skip", line: { width: 0, color } });
        traces.push({ type: "scatter", mode: "lines", x: c.vf, y: curve, xaxis: "x2", yaxis: "y", name: wrapLegend(doubletName(k), 24), legendrank: 3 + k,
                      fill: "tonexty", fillcolor: rgba(doubletFill(k), fillOpacity()), line: { color, width: doubletWidth(k) }, hoverinfo: "skip" });
      });
      traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.total, xaxis: "x2", yaxis: "y", name: "total fit", legendrank: 2, line: { color: pickedColor("mf-color-total", "#191919"), width: sizeOf("mf-width-total", 3) }, hoverinfo: "skip" });
      // residuals in % of the baseline (older cached fitting code sent only (D - T)/sigma: convert those)
      const resPct = c.residual_pct || c.residual.map((r, i) => 100 * r * spec.s[i]);
      traces.push({ type: "scatter", mode: "markers", x: spec.v, y: resPct, xaxis: "x", yaxis: "y2", showlegend: false,
                    hovertemplate: "%{x:.3f} mm/s<br>residual %{y:.3f} %<extra></extra>",
                    marker: { size: sizeOf("mf-size-res", 4), color: pickedColor("mf-color-data", "#4d4d4d") } });
      resLim = 1.15 * Math.max(1e-3, ...resPct.map(Math.abs));
    }
    let ymin = Infinity, ymax = -Infinity;
    spec.y.forEach((y, i) => { ymin = Math.min(ymin, y - spec.s[i]); ymax = Math.max(ymax, y + spec.s[i]); });
    const pad = 0.08 * (ymax - ymin);
    const xr = [Math.min(...spec.v), Math.max(...spec.v)];
    if (!fitShown) {
      // raw data only: one panel, no residuals
      return { data: traces, layout: {
        margin: { l: 90, r: 20, t: 20, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false,
        xaxis2: Object.assign({ anchor: "y", domain: [0, 1], range: xr, title: { text: "Velocity / mm s<sup>−1</sup>", font: { size: 18 } } }, axisStyle),
        yaxis: Object.assign({}, axisStyle, { domain: [0, 1], range: [ymin - pad, ymax + pad], title: { text: "Relative transmission", font: { size: 18 } }, showticklabels: false, ticks: "" })
      } };
    }
    const layout = {
      margin: { l: 90, r: 20, t: 20, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
      // legend outside the plot, beside the top of the spectrum panel, so it covers neither the data nor the residuals
      showlegend: true, legend: { x: 1.02, xanchor: "left", y: 0.72, yanchor: "top", bgcolor: "rgba(255,255,255,0)", font: { size: 13 } },
      // residuals on top, the spectrum below; both share the velocity axis, which is drawn under the spectrum
      xaxis: Object.assign({}, axisStyle, { anchor: "y2", domain: [0, 1], range: xr, matches: "x2", showticklabels: false }),
      xaxis2: Object.assign({ anchor: "y", domain: [0, 1], range: xr, title: { text: "Velocity / mm s<sup>−1</sup>", font: { size: 18 } } }, axisStyle),
      yaxis: Object.assign({}, axisStyle, { domain: [0, 0.72], range: [ymin - pad, ymax + pad], title: { text: "Relative transmission", font: { size: 18 } }, showticklabels: false, ticks: "" }),
      yaxis2: Object.assign({ domain: [0.78, 1], range: [-resLim, resLim], nticks: 5, title: { text: "Residual / %", font: { size: 18 } } }, axisStyle),
      shapes: [
        { type: "line", xref: "x domain", yref: "y2", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#9c9c9c", width: 1 }, layer: "below" }
      ]
    };
    return { data: traces, layout };
  }

  function draw(c) {
    if (!spec) { if (typeof Plotly !== "undefined") Plotly.purge(plot); return; }
    if (c !== undefined) curves = c;
    if (typeof Plotly === "undefined") { status.textContent = "The Plotly library did not load. Check your internet connection and the browser console (F12)."; return; }
    const fig = figure(curves);
    window.FigureExport.react(plot, fig.data, fig.layout, { responsive: true, displaylogo: false });
  }
  function drawChi() {
    if (typeof Plotly === "undefined") return;
    if (!history.length) { chiPlot.style.display = "none"; Plotly.purge(chiPlot); return; }
    chiPlot.style.display = "";
    const traces = [{ type: history.length > 3000 ? "scattergl" : "scatter", mode: "markers", x: history.map(h => h[0]), y: history.map(h => h[1]),
                      marker: { size: 5, color: "#191919" }, name: "reduced χ²", hovertemplate: "evaluation %{x}<br>reduced χ² = %{y:.4g}<extra></extra>" }];
    if (replayMark) traces.push({ type: "scatter", mode: "markers", x: [replayMark[0]], y: [replayMark[1]], marker: { size: 13, color: "#f47230", line: { color: "#fff", width: 2 } },
                                  hoverinfo: "skip", name: "replay" });
    const layout = {
      margin: { l: 90, r: 20, t: 20, b: 60 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false,
      xaxis: Object.assign({ title: { text: "Function evaluations", font: { size: 18 } }, rangemode: "tozero" }, axisStyle),
      yaxis: Object.assign({ title: { text: "Reduced χ²", font: { size: 18 } }, type: "log" }, axisStyle)
    };
    window.FigureExport.react(chiPlot, traces, layout, { responsive: true, displaylogo: false });
  }

  let chiQueued = false;
  function drawChiSoon() {
    if (chiQueued) return;
    chiQueued = true;
    requestAnimationFrame(() => { chiQueued = false; drawChi(); });
  }

  let drawQueued = false, drawNext = null;
  function drawSoon(c) { // at most one redraw per animation frame while fit frames stream in
    drawNext = c;
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => { drawQueued = false; draw(drawNext); });
  }

  // ------------------------------------------------------------------ parameter table
  function tieRoot(name) {
    const params = {};
    model.parameters.forEach(p => { params[p.name] = p; });
    const seen = new Set();
    while (params[name] && params[name].tie && !seen.has(name) && params[params[name].tie]) { seen.add(name); name = params[name].tie; }
    return name;
  }
  function paramByName(name) { return model.parameters.find(p => p.name === name); }
  function resolvedValue(name) {
    const r = tieRoot(name);
    const v = paramByName(r).value;
    return ["deq", "width", "ratio", "gammaL"].includes(paramByName(r).kind) ? Math.abs(v) : v;
  }

  function renderNames() {
    namesBox.replaceChildren();
    if (!model) return;
    for (let k = 0; k < model.n_doublets; k++) {
      const label = document.createElement("label");
      label.style.cssText = "display:inline-block; margin:0 1rem .4rem 0; padding-left:.4rem; border-left:4px solid " + doubletColor(k);
      const input = document.createElement("input");
      input.type = "text"; input.placeholder = "doublet " + (k + 1); input.value = names[k] || ""; input.style.width = "12rem";
      input.setAttribute("aria-label", "Name of doublet " + (k + 1));
      input.addEventListener("input", () => { names[k] = input.value; if (spec) draw(); });
      label.append("D" + (k + 1) + " ", input);
      let fillPick = null;
      const pick = window.FigureExport.colorInput(doubletColor(k), c => {
        doubletColors[k] = c; label.style.borderLeftColor = c; renderParamColors();
        if (!doubletFills[k] && fillPick) fillPick.input.value = c; // the shading follows the line until it is set
        if (spec) draw();
      }, " line ", "Line color of doublet " + (k + 1));
      fillPick = window.FigureExport.colorInput(doubletFill(k), c => { doubletFills[k] = c; if (spec) draw(); }, " shading ", "Shading color of doublet " + (k + 1));
      const widthBox = window.FigureExport.sizeInput(doubletWidth(k), v => { doubletWidths[k] = v; if (spec) draw(); }, " width ", "Line width of doublet " + (k + 1));
      pick.style.marginLeft = fillPick.style.marginLeft = widthBox.style.marginLeft = ".3rem";
      label.append(pick, fillPick, widthBox);
      namesBox.append(label);
    }
  }

  function renderParamColors() {
    paramsBox.querySelectorAll("td[data-doublet]").forEach(td => { td.style.borderLeftColor = doubletColor(Number(td.dataset.doublet)); });
  }

  function renderParams() {
    renderNames();
    paramsBox.replaceChildren();
    if (!model) return;
    const table = document.createElement("table");
    table.style.cssText = "border-collapse:collapse; font-size:.9rem";
    const head = table.createTHead().insertRow();
    ["Parameter", "", "Value", "free", "", "Error"].forEach(t => { const th = document.createElement("th"); th.textContent = t; th.style.cssText = "text-align:left; padding:.15rem .6rem; border-bottom:1px solid #ddd"; head.append(th); });
    const body = table.createTBody();
    const withErrors = result && errorsValid ? result.errors : null;
    model.parameters.forEach(p => {
      if (p.name === "gammaL" && model.shape !== "voigt") return;
      const root_ = tieRoot(p.name), tied = root_ !== p.name;
      const row = body.insertRow();
      const cell = text => { const td = row.insertCell(); td.style.cssText = "padding:.15rem .6rem"; if (text !== undefined) td.textContent = text; return td; };
      const nameCell = cell(p.name);
      const m = /^D(\d+)\./.exec(p.name);
      if (m) { nameCell.style.borderLeft = "4px solid " + doubletColor(Number(m[1]) - 1); nameCell.dataset.doublet = Number(m[1]) - 1; }
      cell(LABELS[p.name.split(".").pop()] || "");

      const valueCell = cell();
      const input = document.createElement("input");
      input.type = "number"; input.step = "any"; input.style.width = "8rem";
      input.value = String(+resolvedValue(p.name).toPrecision(6));
      input.disabled = tied;
      input.addEventListener("input", () => {
        const v = Number(input.value);
        if (input.value === "" || !Number.isFinite(v)) return;
        p.value = v;
        edited();
      });
      valueCell.append(input);

      const freeCell = cell();
      const box = document.createElement("input");
      box.type = "checkbox"; box.checked = tied ? paramByName(root_).free : p.free; box.disabled = tied;
      box.setAttribute("aria-label", p.name + " free");
      box.addEventListener("change", () => { p.free = box.checked; edited(); });
      freeCell.append(box);

      const tieCell = cell();
      if (tied) {
        tieCell.append("= " + root_ + " ");
        const release = document.createElement("button");
        release.type = "button"; release.textContent = "release"; release.style.fontSize = ".75rem";
        release.addEventListener("click", () => { p.value = resolvedValue(p.name); p.free = paramByName(root_).free; p.tie = null; edited(); renderParams(); });
        tieCell.append(release);
      }
      const err = withErrors ? withErrors[p.name] : null;
      const atBound = result && errorsValid ? (result.table.find(t => t.name === p.name) || {}).atBound : false;
      const errCell = cell(atBound ? "at bound" : (err === null || err === undefined || !(err > 0) ? "" : "± " + fmt(err, 3)));
      errCell.className = "mf-err";
    });
    paramsBox.append(table);
  }

  let curveTimer = null;
  function edited() {
    errorsValid = false;
    paramsBox.querySelectorAll(".mf-err").forEach(td => { td.textContent = ""; }); // the errors belonged to the old values
    clearTimeout(curveTimer);
    curveTimer = setTimeout(refreshCurves, 150);
  }

  async function refreshCurves() {
    if (!spec || !model || task !== null) return;
    try {
      const r = await client.call("curves", { data: dataPayload(), model });
      draw(r.curves);
    } catch (error) { status.textContent = "Could not update the plot: " + error.message; }
  }

  // ------------------------------------------------------------------ data
  function describeData(s, meta) {
    const bits = [];
    if (s.name) bits.push(s.name);
    bits.push(s.velocity.length + " points, " + fmt(Math.min(...s.velocity), 4) + " to " + fmt(Math.max(...s.velocity), 4) + " mm/s");
    if (meta.header_lines_skipped) bits.push(meta.header_lines_skipped + " header lines ignored");
    if (meta.sigma) bits.push("σ: " + meta.sigma);
    dataInfo.textContent = bits.join(" · ") + (meta.warning ? "  Warning: " + meta.warning : "");
  }

  async function loadSpectrum(isNewFile) {
    if (rawText === null) return;
    setTask("other");
    status.textContent = "Reading the spectrum...";
    try {
      const s = await client.call("load", { data: dataPayload() });
      spec = { v: s.velocity, y: s.y, s: s.sigma };
      describeData(s, s.meta || {});
      if (!model || isNewFile) {
        const r = await client.call("newmodel", { cfg: config(), data: dataPayload(), model: isNewFile ? null : model });
        model = r.model; curves = r.curves;
        result = null; errorsValid = false; frames = []; history = []; replayMark = null; showFit = false; drawChi(); replayRow.style.display = gifRow.style.display = "none"; reportPre.style.display = "none"; comparePre.style.display = "none";
        saveReport.disabled = saveJson.disabled = saveCsv.disabled = true;
      } else {
        curves = (await client.call("curves", { data: dataPayload(), model })).curves;
      }
      renderParams();
      draw();
      status.textContent = "Loaded. Press Auto guess for starting values, or Fit.";
    } catch (error) {
      status.textContent = "Could not read the spectrum: " + error.message;
      if (isNewFile) { spec = null; draw(); }
    } finally {
      setTask(null);
    }
  }

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    rawText = await file.text();
    fileName = file.name.replace(/\.[^.]*$/, "");
    loadSpectrum(true);
  });
  let dataTimer = null;
  isoInput.addEventListener("input", () => { clearTimeout(dataTimer); dataTimer = setTimeout(() => loadSpectrum(false), 400); });
  reverseBox.addEventListener("change", () => loadSpectrum(false));

  // ------------------------------------------------------------------ model controls
  async function changeModel(only, tries = 0) {
    if (!spec) return;
    if (task !== null) { if (tries < 400) setTimeout(() => changeModel(only, tries + 1), 150); return; } // wait for the running command, then apply
    setTask("other");
    try {
      const r = await client.call("newmodel", { cfg: config(), only, model, data: dataPayload() });
      model = r.model; curves = r.curves; errorsValid = false;
      renderParams(); draw();
    } catch (error) { status.textContent = "Could not change the model: " + error.message; }
    finally { setTask(null); }
  }
  shapeSelect.addEventListener("change", () => changeModel("shape"));
  nInput.addEventListener("change", () => changeModel("n"));
  [[equalBox, "equal_widths"], [symBox, "sym_areas"], [sharedBox, "shared_width"], [fitGlBox, "fit_gammaL"], [fitSlopeBox, "fit_slope"], [wmossBox, "wmoss"]]
    .forEach(([el, name]) => el.addEventListener("change", () => changeModel(name)));

  // ------------------------------------------------------------------ guess, fit, compare
  guessButton.addEventListener("click", async () => {
    setTask("other");
    status.textContent = "Looking for the absorption dips and the best way to pair them into doublets...";
    try {
      const r = await client.call("guess", { data: dataPayload(), model });
      model = r.model; curves = r.curves; errorsValid = false;
      renderParams(); draw();
      showFit = true; draw();
      status.textContent = "Starting values set from the spectrum. Press Fit.";
    } catch (error) { status.textContent = "Auto guess failed: " + error.message; }
    finally { setTask(null); }
  });

  function adoptValues(values) {
    model.parameters.forEach(p => { if (values[p.name] !== undefined && values[p.name] !== null) p.value = values[p.name]; });
  }

  fitButton.addEventListener("click", async () => {
    stopReplay();
    setTask("fit");
    lastFrame = null; comparePre.style.display = "none";
    history = []; replayMark = null; bestChi = null; drawChi();
    showFit = true; draw();
    status.textContent = "Starting the fit...";
    try {
      const r = await client.call("fit", { data: dataPayload(), model, fit: fitOptions() }, m => {
        if (m.type === "frame") {
          lastFrame = m;
          bestChi = m.chi2_red;
        } else if (m.type === "evals") {
          m.points.forEach(pt => history.push(pt)); replayMark = null; drawChiSoon();
          drawSoon(m.curves);
          status.textContent = "Fitting: evaluation " + m.nfev + ", reduced χ² = " + fmt(m.chi2_red) + (bestChi !== null ? " (best so far " + fmt(bestChi) + ")" : "");
        } else if (m.type === "progress") status.textContent = m.text;
      });
      result = r; model = r.model; errorsValid = true;
      frames = r.replay ? r.replay.steps.map(st => ({ nfev: st[0], chi2_red: st[1], stage: st[2], vals: st[3] })) : r.frames;
      replayNames = r.replay ? r.replay.names : null;
      history = r.history || frames.map(f => [f.nfev, f.chi2_red]); replayMark = null; drawChi();
      renderParams();
      draw(r.curves);
      reportPre.textContent = r.report; reportPre.style.display = "block";
      saveReport.disabled = saveJson.disabled = saveCsv.disabled = false;
      slider.max = String(Math.max(0, frames.length - 1)); slider.value = String(frames.length - 1);
      replayRow.style.display = gifRow.style.display = frames.length > 1 ? "" : "none";
      replayInfo.textContent = "";
      status.textContent = "Done: reduced χ² = " + fmt(r.chi2_red) + " (" + r.nfev + " evaluations, " + fmt(r.elapsed, 3) + " s). " + (r.stopped ? "Stopped." : r.message);
    } catch (error) {
      if (error.message === "stopped") {
        if (lastFrame) {
          adoptValues(lastFrame.values); errorsValid = false; draw(lastFrame.curves); renderParams();
          status.textContent = "Stopped. The parameters show the best fit reached (reduced χ² = " + fmt(lastFrame.chi2_red) + "); there is no error estimate or report.";
        } else status.textContent = "Stopped.";
      } else status.textContent = "The fit failed: " + error.message;
    } finally {
      setTask(null);
    }
  });
  sigmaBox.addEventListener("change", () => { if (spec) draw(); });
  clearButton.addEventListener("click", async () => {
    stopReplay();
    setTask("other");
    try {
      // a fresh model from the current model settings: the fit, its errors, report, replay and history are dropped
      const r = await client.call("newmodel", { cfg: config(), data: dataPayload(), model: null });
      model = r.model; curves = r.curves;
      result = null; errorsValid = false; frames = []; history = []; replayMark = null; lastFrame = null; showFit = false;
      reportPre.style.display = "none"; reportPre.textContent = ""; comparePre.style.display = "none";
      replayRow.style.display = gifRow.style.display = "none"; saveReport.disabled = saveJson.disabled = saveCsv.disabled = true;
      renderParams(); draw(); drawChi();
      status.textContent = "Fit removed. The raw data is shown; the parameters are back to their starting values.";
    } catch (error) { status.textContent = "Could not remove the fit: " + error.message; }
    finally { setTask(null); }
  });
  stopButton.addEventListener("click", () => { status.textContent = "Stopping..."; client.terminate(); });

  compareButton.addEventListener("click", async () => {
    setTask("other");
    status.textContent = "Comparing optimizers (the global ones can take a while)...";
    try {
      const r = await client.call("compare", { data: dataPayload(), model, fit: fitOptions() }, m => { if (m.type === "progress") status.textContent = m.text; });
      comparePre.textContent = r.table; comparePre.style.display = "block";
      status.textContent = "Comparison finished. The table is below the parameters.";
    } catch (error) { status.textContent = "The comparison failed: " + error.message; }
    finally { setTask(null); }
  });

  // ------------------------------------------------------------------ replay
  function stopReplay() { clearInterval(playTimer); playTimer = null; playButton.textContent = "▶ Replay the fit"; }
  async function showFrame(i) {
    if (!frames[i] || replayBusy || !spec || task !== null) return;
    replayBusy = true;
    try {
      const f = frames[i];
      let values = f.values;
      if (!values) { values = {}; replayNames.forEach((name, k) => { values[name] = f.vals[k]; }); }
      const r = await client.call("curves", { data: dataPayload(), model, values });
      draw(r.curves);
      replayMark = [f.nfev, f.chi2_red]; drawChi();
      replayInfo.textContent = "step " + (i + 1) + " of " + frames.length + " · evaluation " + f.nfev + " · reduced χ² = " + fmt(f.chi2_red) + (f.stage ? " · " + f.stage : "");
    } catch (error) { stopReplay(); } finally { replayBusy = false; }
  }
  slider.addEventListener("input", () => { stopReplay(); showFrame(Number(slider.value)); });
  // Replay speed: at 1x each step of the fit shows for FRAME_MS. The position follows the clock, so at high speeds
  // steps are skipped when a redraw takes longer than a step, and the replay still takes 1/speed of the 1x time.
  const speedSelect = $("mf-speed");
  const FRAME_MS = 40;
  let playStart = 0, playFrom = 0;
  const speed = () => Number(speedSelect.value) || 1;
  function startReplay() {
    clearInterval(playTimer);
    playStart = performance.now();
    playFrom = Number(slider.value);
    playTimer = setInterval(() => {
      if (replayBusy) return;
      const i = Math.min(frames.length - 1, playFrom + Math.floor((performance.now() - playStart) * speed() / FRAME_MS));
      slider.value = String(i);
      showFrame(i);
      if (i >= frames.length - 1) stopReplay();
    }, 16);
  }
  playButton.addEventListener("click", () => {
    if (playTimer) { stopReplay(); return; }
    if (Number(slider.value) >= frames.length - 1) slider.value = "0";
    playButton.textContent = "■ Stop replay";
    startReplay();
  });
  // changing the speed during a replay carries on from the current step at the new speed
  speedSelect.addEventListener("change", () => { if (playTimer) startReplay(); });

  // ------------------------------------------------------------------ the replay as an animated GIF
  // Each chosen step is drawn off screen (Plotly.toImage, laid out like the saved images), turned into pixels and
  // added to the GIF; one 256-color palette, taken from the first, middle and last frames, is used for all of them.
  const GIF_LIB = "https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js";
  const GIF_WIDTH = 800;
  let gifBusy = false;
  async function pixelsOf(url, w, h) {
    const img = new Image();
    img.src = url;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h).data;
  }
  async function saveGif() {
    if (gifBusy || task !== null || frames.length < 2 || !spec) return;
    stopReplay();
    gifBusy = true; $("mf-gif").disabled = true;
    const shown = curves, mark = replayMark, info = replayInfo.textContent;
    try {
      status.textContent = "Making the GIF: loading the encoder…";
      const { GIFEncoder, quantize, applyPalette } = await import(GIF_LIB);
      const n = Math.min(frames.length, Number($("mf-gif-frames").value) || 60);
      const picks = Array.from({ length: n }, (_, k) => Math.round(k * (frames.length - 1) / Math.max(1, n - 1)));
      const delay = Math.max(20, Math.round((Number($("mf-gif-seconds").value) || 6) * 1000 / n / 10) * 10);
      const images = [];
      for (let k = 0; k < picks.length; k++) {
        status.textContent = "Making the GIF: frame " + (k + 1) + " of " + picks.length + "…";
        const f = frames[picks[k]];
        let values = f.values;
        if (!values) { values = {}; replayNames.forEach((name, j) => { values[name] = f.vals[j]; }); }
        const r = await client.call("curves", { data: dataPayload(), model, values });
        const fig = figure(r.curves);
        fig.layout.margin = Object.assign({}, fig.layout.margin, { t: 50 });
        fig.layout.annotations = (fig.layout.annotations || []).concat([{ xref: "paper", yref: "paper", x: 0, y: 1, xanchor: "left", yanchor: "bottom", yshift: 14, showarrow: false,
          text: "step " + (picks[k] + 1) + " of " + frames.length + " · reduced χ² = " + fmt(f.chi2_red), font: { size: 15, color: "#333" } }]);
        const p = window.FigureExport.prepareFigure(fig, 6 / 7);
        const scale = GIF_WIDTH / p.options.width;
        const w = GIF_WIDTH, h = Math.round(p.options.height * scale);
        const url = await Plotly.toImage(p.fig, { format: "png", width: p.options.width, height: p.options.height, scale });
        images.push({ pixels: await pixelsOf(url, w, h), w, h });
      }
      status.textContent = "Making the GIF: encoding…";
      const { w, h } = images[0];
      const sample = [images[0], images[Math.floor(images.length / 2)], images[images.length - 1]];
      const joined = new Uint8ClampedArray(sample.reduce((a, im) => a + im.pixels.length, 0));
      let at = 0;
      sample.forEach(im => { joined.set(im.pixels, at); at += im.pixels.length; });
      const palette = quantize(joined, 256);
      const gif = GIFEncoder();
      images.forEach((im, k) => {
        gif.writeFrame(applyPalette(im.pixels, palette), w, h, k === 0 ? { palette, delay, repeat: 0 } : { delay: k === images.length - 1 ? 2000 : delay });
      });
      gif.finish();
      download(new Blob([gif.bytes()], { type: "image/gif" }), fileName + "_fit.gif");
      status.textContent = "Saved the fit as a GIF (" + images.length + " frames, " + w + " × " + h + " pixels).";
    } catch (error) {
      status.textContent = "Could not make the GIF: " + error.message;
    } finally {
      gifBusy = false; $("mf-gif").disabled = false;
      // the plot on the page is left as it was
      draw(shown); replayMark = mark; drawChi(); replayInfo.textContent = info;
    }
  }
  $("mf-gif").addEventListener("click", saveGif);

  // ------------------------------------------------------------------ saving
  // images use the shared size, resolution and font settings (figexport.js); the fit plot is 6:7 by default
  function download(blob, name) { window.FigureExport.download(blob, name); }
  async function saveImage(format) {
    if (!plot.data || !plot.data.length) { status.textContent = "Nothing to save yet."; return; }
    try { await window.FigureExport.savePlot(plot, format, fileName + "_fit", 6 / 7); }
    catch (error) { status.textContent = "Could not save the image: " + error.message; }
  }
  $("mf-png").addEventListener("click", () => saveImage("png"));
  $("mf-svg").addEventListener("click", () => saveImage("svg"));
  saveReport.addEventListener("click", () => { if (result) download(new Blob([result.report + "\n"], { type: "text/plain" }), fileName + "_fit_report.txt"); });
  saveJson.addEventListener("click", () => { if (result) download(new Blob([result.json], { type: "application/json" }), fileName + "_fit.json"); });
  saveCsv.addEventListener("click", () => { if (result) download(new Blob([result.csv], { type: "text/csv" }), fileName + "_fit_curves.csv"); });
  saveParams.addEventListener("click", () => { if (model) download(new Blob([JSON.stringify(Object.assign({}, model, { doublet_names: names.slice(0, model.n_doublets) }), null, 2)], { type: "application/json" }), fileName + "_params.json"); });
  loadParams.addEventListener("change", async () => {
    const file = loadParams.files && loadParams.files[0];
    loadParams.value = "";
    if (!file) return;
    try {
      const loaded = JSON.parse(await file.text());
      if (!Array.isArray(loaded.parameters) || !loaded.shape) throw new Error("this is not a parameter file");
      names = Array.isArray(loaded.doublet_names) ? loaded.doublet_names.map(String) : names;
      delete loaded.doublet_names;
      model = loaded;
      shapeSelect.value = model.shape; nInput.value = String(model.n_doublets);
      wmossBox.checked = model.voigt_convention === "wmoss";
      errorsValid = false;
      renderParams();
      status.textContent = "Parameters loaded.";
      refreshCurves();
    } catch (error) { status.textContent = "Could not load the parameters: " + error.message; }
  });

  // ------------------------------------------------------------------ reset (from the Reset tool button, after confirmation)
  function resetControls() {
    root.querySelectorAll("input, select, textarea").forEach(el => {
      if (el.type === "file") { el.value = ""; return; }
      if (el.type === "checkbox" || el.type === "radio") el.checked = el.defaultChecked;
      else if (el.tagName === "SELECT") { const i = Array.from(el.options).findIndex(o => o.defaultSelected); el.selectedIndex = i >= 0 ? i : 0; }
      else el.value = el.defaultValue;
    });
  }
  let colorQueued = false; // redraw at most every 30 ms while a color is picked
  ["mf-color-data", "mf-color-total", "mf-fill-opacity", "mf-size-data", "mf-size-res", "mf-width-total"].forEach(id => document.getElementById(id).addEventListener("input", () => {
    if (colorQueued) return;
    colorQueued = true;
    setTimeout(() => { colorQueued = false; if (spec) draw(); }, 30);
  }));

  root.addEventListener("tool-reset", () => {
    if (task === "fit") client.terminate();
    stopReplay();
    clearTimeout(curveTimer); clearTimeout(dataTimer);
    names = []; doubletColors = []; doubletFills = []; doubletWidths = []; history = []; replayMark = null; showFit = false; drawChi(); namesBox.replaceChildren();
    rawText = null; spec = null; model = null; result = null; errorsValid = false; curves = null; frames = []; lastFrame = null; fileName = "spectrum";
    resetControls();
    paramsBox.replaceChildren();
    reportPre.style.display = "none"; reportPre.textContent = "";
    comparePre.style.display = "none"; comparePre.textContent = "";
    replayRow.style.display = gifRow.style.display = "none"; dataInfo.textContent = "";
    saveReport.disabled = saveJson.disabled = saveCsv.disabled = true;
    if (typeof Plotly !== "undefined") Plotly.purge(plot);
    setTask(null);
    status.textContent = "Ready. Choose a spectrum file.";
  });
})();
