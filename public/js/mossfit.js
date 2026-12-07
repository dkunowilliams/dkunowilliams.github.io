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
  const replayRow = $("mf-replay-row"), playButton = $("mf-play"), slider = $("mf-slider"), replayInfo = $("mf-replay-info");
  const paramsBox = $("mf-params"), reportPre = $("mf-report"), comparePre = $("mf-compare-out");
  const saveReport = $("mf-save-report"), saveJson = $("mf-save-json"), saveCsv = $("mf-save-csv"), saveParams = $("mf-save-params"), loadParams = $("mf-load-params");

  const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]; // one per doublet, in order
  const DATA_COLOR = "#4d4d4d";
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
      worker.postMessage({ type: "init", pyodideUrl: root.dataset.pyodide, base: root.dataset.py, files: PY_FILES });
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
                  marker: { size: 6, color: DATA_COLOR },
                  error_y: withErrors ? { type: "data", array: spec.s, visible: true, thickness: 1, width: 0, color: "#b3b3b3" } : { visible: false } });
    let resLim = 3.5;
    const fitShown = showFit && c;
    if (fitShown) {
      traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.base, xaxis: "x2", yaxis: "y", showlegend: false, hoverinfo: "skip", line: { color: "#9c9c9c", width: 1.5, dash: "dash" } });
      c.doublets.forEach((curve, k) => {
        const color = COLORS[k % COLORS.length];
        // the baseline trace right before each doublet is what the doublet's fill reaches down from
        traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.base, xaxis: "x2", yaxis: "y", showlegend: false, hoverinfo: "skip", line: { width: 0, color } });
        traces.push({ type: "scatter", mode: "lines", x: c.vf, y: curve, xaxis: "x2", yaxis: "y", name: wrapLegend(doubletName(k), 24), legendrank: 3 + k,
                      fill: "tonexty", fillcolor: rgba(color, 0.22), line: { color, width: 3 }, hoverinfo: "skip" });
      });
      traces.push({ type: "scatter", mode: "lines", x: c.vf, y: c.total, xaxis: "x2", yaxis: "y", name: "total fit", legendrank: 2, line: { color: "#191919", width: 3 }, hoverinfo: "skip" });
      traces.push({ type: "scatter", mode: "lines+markers", x: spec.v, y: c.residual, xaxis: "x", yaxis: "y2", showlegend: false, hoverinfo: "skip",
                    marker: { size: 4, color: DATA_COLOR }, line: { color: DATA_COLOR, width: 1 } });
      resLim = Math.max(3.5, 1.15 * Math.max(...c.residual.map(Math.abs)));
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
      yaxis2: Object.assign({ domain: [0.78, 1], range: [-resLim, resLim], title: { text: "(D − T)/σ", font: { size: 18 } } }, axisStyle),
      shapes: [
        { type: "rect", xref: "x domain", yref: "y2", x0: 0, x1: 1, y0: -2, y1: 2, fillcolor: "#ededed", line: { width: 0 }, layer: "below" },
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
    Plotly.react(plot, fig.data, fig.layout, { responsive: true, displaylogo: false });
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
    Plotly.react(chiPlot, traces, layout, { responsive: true, displaylogo: false });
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
      label.style.cssText = "display:inline-block; margin:0 1rem .4rem 0; padding-left:.4rem; border-left:4px solid " + COLORS[k % COLORS.length];
      const input = document.createElement("input");
      input.type = "text"; input.placeholder = "doublet " + (k + 1); input.value = names[k] || ""; input.style.width = "12rem";
      input.setAttribute("aria-label", "Name of doublet " + (k + 1));
      input.addEventListener("input", () => { names[k] = input.value; if (spec) draw(); });
      label.append("D" + (k + 1) + " ", input);
      namesBox.append(label);
    }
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
      if (m) { nameCell.style.borderLeft = "4px solid " + COLORS[(Number(m[1]) - 1) % COLORS.length]; }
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
        result = null; errorsValid = false; frames = []; history = []; replayMark = null; showFit = false; drawChi(); replayRow.style.display = "none"; reportPre.style.display = "none"; comparePre.style.display = "none";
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
      replayRow.style.display = frames.length > 1 ? "" : "none";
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
      replayRow.style.display = "none"; saveReport.disabled = saveJson.disabled = saveCsv.disabled = true;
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

  // ------------------------------------------------------------------ saving
  const DPI = 600, WIDTH_IN = 7, HEIGHT_IN = 6, BASE_PX = 900;
  const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
  function crc32(bytes) { let c = 0xffffffff; for (const b of bytes) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
  function addDpi(png, dpi) {
    const perMetre = Math.round(dpi / 0.0254);
    const chunk = new Uint8Array(21);
    const view = new DataView(chunk.buffer);
    view.setUint32(0, 9);
    chunk.set([0x70, 0x48, 0x59, 0x73], 4);
    view.setUint32(8, perMetre); view.setUint32(12, perMetre); chunk[16] = 1;
    view.setUint32(17, crc32(chunk.subarray(4, 17)));
    const out = new Uint8Array(png.length + chunk.length);
    out.set(png.subarray(0, 33)); out.set(chunk, 33); out.set(png.subarray(33), 33 + chunk.length);
    return out;
  }
  function download(blob, name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }
  async function saveImage(format) {
    if (!plot.data || !plot.data.length) { status.textContent = "Nothing to save yet."; return; }
    const options = { format, width: BASE_PX, height: Math.round(BASE_PX * HEIGHT_IN / WIDTH_IN), scale: DPI * WIDTH_IN / BASE_PX };
    if (format === "svg") { Plotly.downloadImage(plot, Object.assign({ filename: fileName + "_fit" }, options)); return; }
    try {
      const url = await Plotly.toImage(plot, options);
      const bytes = Uint8Array.from(atob(url.split(",")[1]), ch => ch.charCodeAt(0));
      download(new Blob([addDpi(bytes, DPI)], { type: "image/png" }), fileName + "_fit.png");
    } catch (error) { status.textContent = "Could not save the image: " + error.message; }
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
  root.addEventListener("tool-reset", () => {
    if (task === "fit") client.terminate();
    stopReplay();
    clearTimeout(curveTimer); clearTimeout(dataTimer);
    names = []; history = []; replayMark = null; showFit = false; drawChi(); namesBox.replaceChildren();
    rawText = null; spec = null; model = null; result = null; errorsValid = false; curves = null; frames = []; lastFrame = null; fileName = "spectrum";
    resetControls();
    paramsBox.replaceChildren();
    reportPre.style.display = "none"; reportPre.textContent = "";
    comparePre.style.display = "none"; comparePre.textContent = "";
    replayRow.style.display = "none"; dataInfo.textContent = "";
    saveReport.disabled = saveJson.disabled = saveCsv.disabled = true;
    if (typeof Plotly !== "undefined") Plotly.purge(plot);
    setTask(null);
    status.textContent = "Ready. Choose a spectrum file.";
  });
})();
