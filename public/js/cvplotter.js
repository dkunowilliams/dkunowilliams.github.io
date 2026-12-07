(function () {
  const root = document.getElementById("cv");
  const fileInput = document.getElementById("cv-files");
  const list = document.getElementById("cv-list");
  const status = document.getElementById("cv-status");
  const plot = document.getElementById("cv-plot");
  const refInput = document.getElementById("cv-ref");
  const refLabel = document.getElementById("cv-reflabel");
  const unit = document.getElementById("cv-unit");
  const flip = document.getElementById("cv-flip");
  const srToggle = document.getElementById("cv-sr");
  const blToggle = document.getElementById("cv-bl");
  const winPanel = document.getElementById("cv-win");
  const srPanel = document.getElementById("cv-sr-panel");
  const srPlot = document.getElementById("cv-sr-plot");
  const srText = document.getElementById("cv-sr-text");
  const windowInputs = ["cv-cl", "cv-ch", "cv-al", "cv-ah"].map(id => document.getElementById(id));
  const elecToggle = document.getElementById("cv-elec");
  const sdToggle = document.getElementById("cv-sd");
  const sdPanel = document.getElementById("cv-sd-panel");
  const sdPlots = document.getElementById("cv-sd-plots");
  const srOptions = document.getElementById("cv-sr-options");
  const fitWanted = () => srToggle.checked; // the baseline fit runs only when scan rate dependence is checked
  const showBaselines = () => srToggle.checked && blToggle.checked;
  const showSemiderivative = () => srToggle.checked && sdToggle.checked;
  let sdFn;
  let nextId = 0;
  const fits = new Map(); // "file|cycle|rate|electrolysis" -> { state: "pending" | "done", result }
  let fitTimer = null, fitting = false;
  const COLORS = ["#c4520a", "#1f5fa8", "#2a8a4a", "#8a3fa0", "#b08900", "#555555", "#d1336d", "#0c8a8a"];
  const UNIT_NAMES = { "1": "A", "1e3": "mA", "1e6": "µA", "1e9": "nA" };
  if (typeof Plotly === "undefined" || typeof loadPyodide === "undefined") {
    status.textContent = "The Plotly or Python libraries did not load. Check your internet connection and the browser console (F12).";
  } else {
    status.textContent = "Ready. Choose a file.";
  }
  const files = []; // { name, data, label, visible, color, shown: [bool] }
  let nextColor = 0;
  let python;

  async function startPython() {
    const py = await loadPyodide();
    status.textContent = "Loading the Python scientific libraries (numpy, scipy). This is slow the first time only...";
    await py.loadPackage(["numpy", "scipy"]);
    for (const url of [root.dataset.script, root.dataset.sd]) {
      const response = await fetch(url);
      if (!response.ok) throw new Error("Could not load " + url);
      py.runPython(await response.text());
    }
    return py;
  }

  // Converts simple LaTeX (^{}, _{}, \textit, \textbf, \underline, Greek) to the HTML tags Plotly understands
  const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", Delta: "Δ", epsilon: "ε", lambda: "λ", mu: "μ", pi: "π", sigma: "σ", omega: "ω", Omega: "Ω",
                  pm: "±", cdot: "·", times: "×", circ: "°", to: "→", rightarrow: "→", leftarrow: "←", approx: "≈", degree: "°" };

  // ---- Legend names: long names wrap onto further lines so the legend stays narrow and the graph keeps its width.
  // Breaks fall after a space or after _ - . , / ; a word longer than a line is split. Open tags (<i>, <sup>...) are closed and reopened around a break.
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
  const legendChars = () => Math.max(14, Math.min(34, Math.round((plot.clientWidth || 900) * 0.2 / 7)));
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

  function layout() {
    const axis = { showline: true, mirror: true, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
    const ref = refLabel.value.trim();
    return {
      xaxis: Object.assign({ title: { text: "<i>E</i> / V" + (ref ? " vs " + texToHtml(ref) : ""), font: { size: 16 } } }, axis),
      yaxis: Object.assign({ title: { text: "<i>i</i> / " + UNIT_NAMES[unit.value], font: { size: 16 } } }, axis),
      margin: { l: 80, r: 20, t: 30, b: 70 },
      paper_bgcolor: "#fff", plot_bgcolor: "#fff",
      showlegend: true,
      legend: { orientation: "v", x: 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 },
      hovermode: "closest",
    };
  }

  function windowValue(input) {
    const v = parseFloat(input.value);
    return Number.isFinite(v) ? v : null;
  }

  // ---- Baseline fitting: SD-fitter (semiderivative, Pearson IV peaks, piecewise R-CPE capacitive current) in sd.py.
  // Each cycle (segments 2c and 2c+1) is fitted as its own voltammogram; results are cached per file, cycle, scan rate and options.
  function scanRateVs(file) {
    const v = parseFloat(file.rate);
    if (v > 0) return v / 1000;
    const meta = Number(file.data.meta.scan_rate);
    return meta > 0 ? meta : null;
  }

  // Cycles are paired from the end of the file (a forward and a reverse segment), so an odd leading segment, such as a
  // short initial sweep from the starting potential, is fitted alone and does not shift the pairing of the real cycles.
  function cycleGroups(file) {
    const n = file.data.segments.length, groups = [];
    let k = 0;
    if (n % 2 === 1) { groups.push([0, 1]); k = 1; }
    for (; k < n; k += 2) groups.push([k, k + 2]);
    return groups;
  }
  const cycleOf = (file, s) => cycleGroups(file).findIndex(([a, b]) => s >= a && s < b);

  function fitKey(file, cycle) {
    return [file.id, cycle, scanRateVs(file), elecToggle.value].join("|");
  }

  function fitPayload(file, cycle) {
    const [from, to] = cycleGroups(file)[cycle];
    const segs = file.data.segments.slice(from, to);
    const e = [], i = [], switches = [];
    segs.forEach((seg, k) => { if (k > 0) switches.push(e.length); seg.e.forEach(v => e.push(v)); seg.i.forEach(v => i.push(v)); });
    return { e, i, switches, scan_rate: scanRateVs(file), capacitance: true, electrolysis: elecToggle.value === "auto" ? "auto" : elecToggle.value === "on" };
  }

  // Turns a cycle fit into the peaks of one segment, in plotted units (reference subtracted, current scaled)
  function segmentResult(file, s, x, y, reference, scale) {
    const dir = x[x.length - 1] >= x[0] ? 1 : -1;
    const base = { dir, peaks: [] };
    if (scanRateVs(file) === null) return Object.assign(base, { ok: false, reason: "enter a scan rate to fit the baseline" });
    const cycle = cycleOf(file, s);
    const entry = fits.get(fitKey(file, cycle));
    if (!entry || entry.state === "pending") return Object.assign(base, { ok: false, pending: true, reason: "fitting the baseline" });
    const fit = entry.result;
    if (!fit.ok) return Object.assign(base, { ok: false, reason: "baseline fit failed (" + fit.reason + ")" });
    const first = cycleGroups(file)[cycle][0];
    const offset = s === first ? 0 : file.data.segments[first].e.length;
    const length = file.data.segments[s].e.length;
    const [cl, ch, al, ah] = windowInputs.map(windowValue);
    const lo = dir > 0 ? al : cl, hi = dir > 0 ? ah : ch;
    fit.peaks.forEach(p => {
      if (p.index < offset || p.index >= offset + length) return;
      if (p.ip * dir <= 0) return; // a cathodic peak must be on a negative scan, an anodic peak on a positive scan
      const ep = p.ep - reference;
      if ((lo !== null && ep < lo) || (hi !== null && ep > hi)) return;
      const bx = [], by = [];
      for (let k = offset; k <= p.index; k++) { bx.push(x[k - offset]); by.push(p.baseline[k] * scale); }
      base.peaks.push({ ep, ip: p.ip * scale, peak_y: p.peak_y * scale, base_at_peak: p.base_at_peak * scale, baseline: { x: bx, y: by }, kind: "semiderivative fit" });
    });
    if (!base.peaks.length) return Object.assign(base, { ok: false, reason: "no peak found" });
    return Object.assign(base, { ok: true });
  }

  function scheduleFits() {
    clearTimeout(fitTimer);
    fitTimer = setTimeout(runFits, 350);
  }

  async function runFits() {
    if (fitting) { scheduleFits(); return; }
    fitting = true;
    try {
      for (;;) {
        let job = null;
        files.forEach(file => {
          if (job || !file.visible || scanRateVs(file) === null || !fitWanted()) return;
          for (let c = 0; c < cycleGroups(file).length && !job; c++) {
            const needed = file.data.segments.some((_, s) => file.shown[s] && cycleOf(file, s) === c);
            const entry = fits.get(fitKey(file, c));
            if (needed && (!entry || entry.state === "pending")) job = { file, c };
          }
        });
        if (!job) break;
        status.textContent = "Fitting the baseline of " + job.file.name + " (cycle " + (job.c + 1) + ")...";
        await new Promise(resolve => setTimeout(resolve, 30));
        const key = fitKey(job.file, job.c);
        let result;
        try { result = JSON.parse(sdFn(JSON.stringify(fitPayload(job.file, job.c)))); }
        catch (error) { result = { ok: false, reason: String(error.message).trim().split("\n").pop(), peaks: [] }; }
        while (fits.size > 120) fits.delete(fits.keys().next().value); // keep the saved fits; only the oldest are dropped
        fits.set(key, { state: "done", result });
        draw();
      }
    } finally {
      fitting = false;
      status.textContent = "";
    }
  }

  function sqrtRate(file) {
    const v = parseFloat(file.rate);
    return v > 0 ? Math.sqrt(v / 1000) : null;
  }

  function fitLine(xs, ys) {
    const n = xs.length;
    const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
    const sxx = xs.reduce((a, x) => a + (x - mx) * (x - mx), 0);
    if (n < 2 || sxx === 0) return null;
    const slope = xs.reduce((a, x, k) => a + (x - mx) * (ys[k] - my), 0) / sxx;
    const intercept = my - slope * mx;
    const ssTot = ys.reduce((a, y) => a + (y - my) * (y - my), 0);
    const ssRes = ys.reduce((a, y, k) => a + (y - (slope * xs[k] + intercept)) ** 2, 0);
    return { slope, intercept, r2: n > 2 && ssTot > 0 ? 1 - ssRes / ssTot : null };
  }

  const fmt = v => (Math.abs(v) >= 0.01 && Math.abs(v) < 1e4 ? String(Math.round(v * 1000) / 1000) : v.toExponential(2));

  const SUPERSCRIPT = { "+": "⁺", "-": "⁻", "−": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  function referenceText() {
    const html = texToHtml(refLabel.value.trim());
    return html.replace(/<sup>([^<]*)<\/sup>/g, (m, t) => Array.from(t).map(c => SUPERSCRIPT[c] || c).join("")).replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
  }

  // Groups peaks of the same wave (from different segments) by potential
  function cluster(peaks) {
    const sorted = peaks.slice().sort((a, b) => a.ep - b.ep);
    const groups = [];
    sorted.forEach(p => {
      const last = groups[groups.length - 1];
      if (last && p.ep - last.ep / last.items.length < 0.05) { last.ep += p.ep; last.items.push(p); }
      else groups.push({ ep: p.ep, items: [p] });
    });
    return groups.map(g => ({ ep: g.ep / g.items.length, ip: g.items.reduce((a, p) => a + p.ip, 0) / g.items.length, n: g.items.length }));
  }

  // Pairs cathodic and anodic peaks (nearest potentials first, at most 0.5 V apart) into redox couples
  function findCouples(cathodic, anodic) {
    const cs = cluster(cathodic), as = cluster(anodic);
    const pairs = [];
    cs.forEach((c, i) => as.forEach((a, j) => { const d = Math.abs(a.ep - c.ep); if (d <= 0.5) pairs.push({ i, j, d }); }));
    pairs.sort((p, q) => p.d - q.d);
    const usedC = new Set(), usedA = new Set(), couples = [];
    pairs.forEach(({ i, j }) => {
      if (usedC.has(i) || usedA.has(j)) return;
      usedC.add(i); usedA.add(j);
      const c = cs[i], a = as[j];
      couples.push({ e12: (c.ep + a.ep) / 2, epc: c.ep, epa: a.ep, dEp: (a.ep - c.ep) * 1000, ipc: c.ip, ipa: a.ip });
    });
    couples.sort((p, q) => q.e12 - p.e12);
    return { couples, loneC: cs.filter((_, i) => !usedC.has(i)), loneA: as.filter((_, j) => !usedA.has(j)) };
  }

  function describeFile(file, rows) {
    const lines = [], cath = [], anod = [];
    rows.forEach(({ s, r }) => {
      if (!r.ok) { lines.push("Segment " + (s + 1) + ": " + r.reason + (r.pending ? "..." : ".")); return; }
      (r.dir < 0 ? cath : anod).push(...r.peaks);
    });
    const ref = referenceText();
    const { couples } = findCouples(cath, anod);
    couples.forEach((c, k) => lines.push("Couple " + (k + 1) + ": E½ = " + c.e12.toFixed(3) + " V" + (ref ? " vs " + ref : "")));
    if (!couples.length && rows.some(({ r }) => r.ok)) lines.push("No redox couple found (no cathodic and anodic peak pair within 0.5 V).");
    if (!rows.length) lines.push("Select segments to find peaks and E½.");
    return lines.join("\n");
  }

  function drawScanRate(found) {
    // found: [{ f, r }] for every analysed segment
    const series = { cathodic: [], anodic: [] };
    const notes = [];
    files.forEach((file, f) => {
      if (!file.visible) return;
      const root = sqrtRate(file);
      const mine = found.filter(item => item.f === f);
      if (!mine.length) return;
      if (root === null) { notes.push("Enter a scan rate for " + file.name + "."); return; }
      ["cathodic", "anodic"].forEach(kind => {
        const rows = mine.filter(item => (item.r.dir < 0) === (kind === "cathodic"));
        const good = rows.filter(item => item.r.ok);
        rows.filter(item => !item.r.ok).forEach(item => notes.push(file.name + " segment " + (item.s + 1) + ": " + item.r.reason + "."));
        if (!good.length) return;
        // one value per segment: the largest fitted peak of that scan direction
        const values = good.map(item => item.r.peaks.reduce((best, q) => (Math.abs(q.ip) > Math.abs(best.ip) ? q : best)).ip);
        const mean = values.reduce((a, b) => a + b, 0) / values.length;
        const sd = values.length > 1 ? Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / (values.length - 1)) : 0;
        series[kind].push({ x: root, y: mean, sd, n: values.length, color: COLORS[file.color % COLORS.length], name: file.label.trim() ? texToHtml(file.label) : file.name });
      });
    });

    const traces = [], lines = [];
    const styles = { cathodic: { symbol: "circle", title: "Cathodic peaks" }, anodic: { symbol: "square", title: "Anodic peaks" } };
    Object.keys(series).forEach(kind => {
      const pts = series[kind];
      if (!pts.length) return;
      traces.push({
        x: pts.map(p => p.x), y: pts.map(p => p.y), mode: "markers", type: "scatter", name: styles[kind].title,
        text: pts.map(p => p.name + (p.n > 1 ? " (mean of " + p.n + " segments)" : "")), hovertemplate: "%{text}<br>%{x:.4g}, %{y:.4g}<extra></extra>",
        marker: { symbol: styles[kind].symbol, size: 10, color: pts.map(p => p.color), line: { color: "#222", width: 1 } },
        error_y: { type: "data", array: pts.map(p => p.sd), visible: pts.some(p => p.n > 1), color: "#555" },
      });
      const fit = fitLine(pts.map(p => p.x), pts.map(p => p.y));
      if (fit) {
        const lo = Math.min(0, ...pts.map(p => p.x)), hi = Math.max(...pts.map(p => p.x));
        traces.push({ x: [lo, hi], y: [fit.slope * lo + fit.intercept, fit.slope * hi + fit.intercept], mode: "lines", type: "scatter", hoverinfo: "skip",
                      showlegend: false, line: { color: "#555", width: 2, dash: "dot" } });
        lines.push(styles[kind].title + ": slope " + fmt(fit.slope) + " " + UNIT_NAMES[unit.value] + " (V/s)^-1/2, intercept " + fmt(fit.intercept) + " " + UNIT_NAMES[unit.value] +
                   (fit.r2 === null ? "" : ", R² = " + fit.r2.toFixed(4)) + " (" + pts.length + " points)");
      }
    });
    srText.textContent = notes.concat(lines).join("  ");
    if (!traces.length) { Plotly.purge(srPlot); if (!notes.length) srText.textContent = "Select segments and enter scan rates to plot peak current against the square root of the scan rate."; return; }
    const axis = { showline: true, mirror: true, ticks: "outside", zeroline: true, zerolinecolor: "#ccc", showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
    Plotly.react(srPlot, traces, {
      xaxis: Object.assign({ title: { text: "<i>ν</i><sup>1/2</sup> / (V s<sup>−1</sup>)<sup>1/2</sup>", font: { size: 16 } }, rangemode: "tozero" }, axis),
      yaxis: Object.assign({ title: { text: "<i>i</i><sub>p</sub> / " + UNIT_NAMES[unit.value], font: { size: 16 } } }, axis),
      margin: { l: 80, r: 20, t: 30, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
      showlegend: true, legend: { orientation: "v", x: 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 },
    }, { responsive: true, displaylogo: false });
  }

  // Semiderivative of each fitted cycle with the individual fit components (what the SD-fitter model actually fitted)
  function drawSemiderivative() {
    sdPlots.replaceChildren();
    if (!showSemiderivative()) return;
    const scale = Number(unit.value) * (flip.checked ? -1 : 1);
    const axis = { showline: true, mirror: true, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 13 } };
    const notes = [];
    files.forEach((file, f) => {
      if (!file.visible) return;
      cycleGroups(file).forEach((group, c) => {
        if (!file.shown.some((on, s) => on && cycleOf(file, s) === c)) return;
        const entry = fits.get(fitKey(file, c));
        const label = file.name + ", cycle " + (c + 1);
        if (scanRateVs(file) === null) { notes.push("Enter a scan rate for " + file.name + "."); return; }
        if (!entry || entry.state === "pending") { notes.push(label + ": fitting...") ; return; }
        if (!entry.result.ok) { notes.push(label + ": fit failed (" + entry.result.reason + ")."); return; }
        const v = entry.result.sd;
        const div = document.createElement("div");
        div.style.height = "440px";
        sdPlots.append(div);
        const y = a => a.map(x => x * scale);
        const traces = [
          { x: v.t, y: y(v.transform), name: "Semiderivative of data", mode: "lines", line: { color: "#999", width: 3 } },
          { x: v.t, y: y(v.total), name: "Total fit", mode: "lines", line: { color: "#000", width: 3 } },
          { x: v.t, y: y(v.background), name: wrapLegend("Background (capacitive" + (entry.result.electrolysis ? " + electrolysis" : "") + ")", legendChars()), mode: "lines", line: { color: "#777", width: 2.5, dash: "dot" } },
        ];
        v.components.forEach((comp, k) => traces.push({ x: v.t, y: y(comp), name: "Peak " + (k + 1), mode: "lines", line: { color: COLORS[(file.color + k + 1) % COLORS.length], width: 2.5, dash: "dash" } }));
        Plotly.react(div, traces, {
          title: { text: label.replace(/&/g, "&amp;").replace(/</g, "&lt;") + (entry.result.electrolysis ? " (with background electrolysis)" : ""), font: { size: 14 } },
          xaxis: Object.assign({ title: { text: "<i>t</i> / s", font: { size: 15 } } }, axis),
          yaxis: Object.assign({ title: { text: "<i>e</i> / " + UNIT_NAMES[unit.value] + " s<sup>−1/2</sup>", font: { size: 15 } } }, axis),
          margin: { l: 80, r: 20, t: 40, b: 60 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: true,
          legend: { orientation: "v", x: 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 },
        }, { responsive: true, displaylogo: false });
      });
    });
    if (notes.length) {
      const p = document.createElement("p");
      p.className = "note"; p.textContent = notes.join("  ");
      sdPlots.append(p);
    }
  }

  function draw() {
    const traces = [];
    const found = [];
    const analysing = Boolean(sdFn) && fitWanted();
    let needFit = false;
    const reference = Number(refInput.value) || 0;
    const scale = Number(unit.value) * (flip.checked ? -1 : 1);
    files.forEach((file, f) => {
      if (!file.visible) return;
      let first = true;
      file.data.segments.forEach((segment, s) => {
        if (!file.shown[s]) return;
        const x = segment.e.map(v => v - reference), y = segment.i.map(v => v * scale);
        traces.push({
          x, y,
          mode: "lines", type: "scatter",
          name: wrapLegend(file.label.trim() ? texToHtml(file.label) : file.name.replace(/&/g, "&amp;").replace(/</g, "&lt;"), legendChars()),
          legendgroup: "file" + f,
          showlegend: first,
          line: { color: COLORS[file.color % COLORS.length], width: 3 },
        });
        first = false;
        if (analysing) {
          const r = segmentResult(file, s, x, y, reference, scale);
          if (r.pending) needFit = true;
          found.push({ f, s, r });
          if (r.ok && showBaselines()) {
            const color = COLORS[file.color % COLORS.length];
            const common = { mode: "lines", type: "scatter", legendgroup: "file" + f, showlegend: false, hoverinfo: "skip" };
            r.peaks.forEach(q => {
              traces.push(Object.assign({ x: q.baseline.x, y: q.baseline.y, line: { color, width: 2, dash: "dot" } }, common));
              traces.push(Object.assign({ x: [q.ep, q.ep], y: [q.base_at_peak, q.peak_y], line: { color, width: 3 } }, common));
            });
          }
        }
      });
    });
    files.forEach((file, f) => {
      if (!file.infoEl) return;
      file.infoEl.textContent = !file.visible ? "" : analysing ? describeFile(file, found.filter(item => item.f === f))
        : "Turn on scan rate dependence to fit baselines and find E½.";
    });
    if (srToggle.checked) drawScanRate(found);
    drawSemiderivative();
    if (needFit) scheduleFits();
    if (!traces.length) { Plotly.purge(plot); return; }
    Plotly.react(plot, traces, layout(), { responsive: true, displaylogo: false });
  }

  function renderList() {
    list.replaceChildren();
    files.forEach((file, f) => {
      const box = document.createElement("div");
      box.style.cssText = "border:1px solid #ddd; padding:.6rem 1rem; margin-bottom:.75rem";

      const visibleLabel = document.createElement("label");
      const visibleBox = document.createElement("input");
      visibleBox.type = "checkbox"; visibleBox.checked = file.visible;
      visibleBox.addEventListener("change", () => { file.visible = visibleBox.checked; draw(); });
      const title = document.createElement("strong");
      title.textContent = " " + file.name;
      title.style.color = COLORS[file.color % COLORS.length];
      visibleLabel.append(visibleBox, title);
      box.append(visibleLabel);

      const remove = document.createElement("button");
      remove.type = "button"; remove.textContent = "Remove"; remove.style.marginLeft = "1rem";
      remove.addEventListener("click", () => { files.splice(f, 1); renderList(); draw(); });
      box.append(remove);

      const detail = document.createElement("div");
      detail.className = "note";
      const rate = file.data.meta.scan_rate;
      detail.textContent = file.data.meta.instrument + " file. " + (rate ? "Scan rate " + Math.round(Number(rate) * 1e5) / 100 + " mV/s. " : "") + file.data.segments.length + " segments detected.";
      box.append(detail);

      const info = document.createElement("div");
      info.style.cssText = "white-space:pre-line; margin:.4rem 0; padding:.4rem .6rem; background:#fbfbfb; border-left:3px solid " + COLORS[file.color % COLORS.length];
      file.infoEl = info;
      box.append(info);

      const nameLabel = document.createElement("label");
      nameLabel.textContent = "Legend name: ";
      const nameInput = document.createElement("input");
      nameInput.type = "text"; nameInput.value = file.label; nameInput.size = 34; nameInput.placeholder = file.name;
      nameInput.title = "LaTeX: ^{sup}  _{sub}  \\textit{italic}  \\textbf{bold}  \\underline{underline}";
      nameInput.addEventListener("input", () => { file.label = nameInput.value; draw(); });
      nameLabel.append(nameInput);
      box.append(document.createElement("br"), nameLabel, document.createElement("br"));

      if (srToggle.checked) {
        const rateLabel = document.createElement("label");
        rateLabel.textContent = "Scan rate (mV/s): ";
        const rateInput = document.createElement("input");
        rateInput.type = "number"; rateInput.min = "0"; rateInput.step = "any"; rateInput.value = file.rate; rateInput.style.width = "7rem";
        rateInput.addEventListener("input", () => { file.rate = rateInput.value; draw(); });
        rateLabel.append(rateInput);
        box.append(rateLabel, document.createElement("br"));
      }

      const checks = [];
      [["All", true], ["None", false]].forEach(([text, value]) => {
        const button = document.createElement("button");
        button.type = "button"; button.textContent = text; button.style.marginRight = ".5rem";
        button.addEventListener("click", () => { file.shown.fill(value); checks.forEach(c => { c.checked = value; }); draw(); });
        box.append(button);
      });
      box.append(document.createElement("br"));

      file.data.segments.forEach((segment, s) => {
        const label = document.createElement("label");
        label.style.marginRight = "1rem";
        const check = document.createElement("input");
        check.type = "checkbox"; check.checked = file.shown[s]; checks.push(check);
        check.addEventListener("change", () => { file.shown[s] = check.checked; draw(); });
        const direction = segment.e[segment.e.length - 1] < segment.e[0] ? "negative" : "positive";
        label.append(check, " Segment " + (s + 1) + " (" + direction + " scan)");
        box.append(label);
      });
      list.append(box);
    });
  }

  window.addEventListener("error", e => { status.textContent = "Script error: " + e.message; });

  fileInput.addEventListener("change", async () => {
    const chosen = Array.from(fileInput.files);
    if (!chosen.length) return;
    status.textContent = "Loading (the first time can take a while)...";
    const problems = [];
    try {
      python = python || startPython();
      const py = await python;
      const parse = py.globals.get("parse");
      sdFn = sdFn || py.globals.get("sdfit");
      for (const file of chosen) {
        try {
          const data = JSON.parse(parse(await file.text()));
          if (data.meta.expected_segments && data.meta.expected_segments !== data.segments.length) {
            problems.push(file.name + ": header says " + data.meta.expected_segments + " segments, found " + data.segments.length + ".");
          }
          files.push({ name: file.name.replace(/\.[^.]+$/, ""), data, rate: data.meta.scan_rate ? String(Math.round(Number(data.meta.scan_rate) * 1e5) / 100) : "", label: "", visible: true, color: nextColor++, shown: data.segments.map((_, k) => k >= data.segments.length - 2), id: nextId++ });
        } catch (error) {
          problems.push(file.name + ": " + String(error.message).trim().split("\n").pop());
        }
      }
      parse.destroy();
    } catch (error) {
      python = undefined;
      problems.push("Could not start Python: " + error.message);
    }
    fileInput.value = "";
    renderList();
    draw();
    status.textContent = problems.join(" ");
  });

  [refInput, refLabel, unit, flip].concat(windowInputs).forEach(el => el.addEventListener("input", draw));
  elecToggle.addEventListener("change", draw);

  function updatePanels() {
    srPanel.style.display = srToggle.checked ? "block" : "none";
    winPanel.style.display = srToggle.checked ? "block" : "none";
    sdPanel.style.display = showSemiderivative() ? "block" : "none";
    // the baseline options only mean something while scan rate dependence is on
    [blToggle, sdToggle, elecToggle].forEach(el => { el.disabled = !srToggle.checked; });
    srOptions.style.opacity = srToggle.checked ? "" : "0.5";
  }
  srToggle.addEventListener("change", () => { updatePanels(); renderList(); draw(); });

  // ---- Reset: clears the loaded files, every setting and the graphs (asked for by the Reset button, after confirmation)
  function resetControls(root, fileInput) {
    root.querySelectorAll("input, select, textarea").forEach(el => {
      if (el === fileInput) { el.value = ""; return; }
      if (el.type === "checkbox" || el.type === "radio") el.checked = el.defaultChecked;
      else if (el.tagName === "SELECT") { const i = Array.from(el.options).findIndex(o => o.defaultSelected); el.selectedIndex = i >= 0 ? i : 0; }
      else el.value = el.defaultValue;
    });
  }
  const purge = el => { try { if (typeof Plotly !== "undefined") Plotly.purge(el); } catch (e) { /* nothing drawn yet */ } };
  root.addEventListener("tool-reset", () => {
    files.length = 0; nextColor = 0; nextId = 0; fits.clear(); clearTimeout(fitTimer);
    resetControls(root, fileInput);
    sdPlots.replaceChildren();
    srText.textContent = "";
    updatePanels();
    renderList();
    draw();
    purge(plot); purge(srPlot);
    status.textContent = "Ready. Choose a file.";
  });
  blToggle.addEventListener("change", () => { updatePanels(); draw(); });
  sdToggle.addEventListener("change", () => { updatePanels(); draw(); });
  updatePanels();

  // Saved figures are 6 x 4 inches at 600 dpi (3600 x 2400 px). Plotly does not write the dpi into a PNG, so it is added here.
  const DPI = 600, WIDTH_IN = 6, HEIGHT_IN = 4, BASE_PX = 900;
  const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
  function crc32(bytes) { let c = 0xffffffff; for (const b of bytes) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }

  function addDpi(png, dpi) {
    const perMetre = Math.round(dpi / 0.0254);
    const chunk = new Uint8Array(21);
    const view = new DataView(chunk.buffer);
    view.setUint32(0, 9);
    chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
    view.setUint32(8, perMetre); view.setUint32(12, perMetre); chunk[16] = 1; // pixels per metre
    view.setUint32(17, crc32(chunk.subarray(4, 17)));
    const out = new Uint8Array(png.length + chunk.length);
    out.set(png.subarray(0, 33)); // signature + IHDR
    out.set(chunk, 33);
    out.set(png.subarray(33), 33 + chunk.length);
    return out;
  }

  async function saveFigure(target, format, filename) {
    if (!target.data || !target.data.length) { status.textContent = "Nothing to save yet."; return; }
    const options = { format, width: BASE_PX, height: Math.round(BASE_PX * HEIGHT_IN / WIDTH_IN), scale: DPI * WIDTH_IN / BASE_PX };
    if (format === "svg") { Plotly.downloadImage(target, Object.assign({ filename }, options)); return; }
    try {
      const url = await Plotly.toImage(target, options);
      const raw = atob(url.split(",")[1]);
      const bytes = Uint8Array.from(raw, ch => ch.charCodeAt(0));
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([addDpi(bytes, DPI)], { type: "image/png" }));
      link.download = filename + ".png";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    } catch (error) {
      status.textContent = "Could not save the image: " + error.message;
    }
  }
  const save = format => saveFigure(plot, format, "voltammogram");
  const saveRate = format => saveFigure(srPlot, format, "scan-rate-dependence");
  document.getElementById("cv-sr-png").addEventListener("click", () => saveRate("png"));
  document.getElementById("cv-sr-svg").addEventListener("click", () => saveRate("svg"));
  document.getElementById("cv-png").addEventListener("click", () => save("png"));
  document.getElementById("cv-svg").addEventListener("click", () => save("svg"));
})();
