(function () {
  const fileInput = document.getElementById("uv-files");
  const list = document.getElementById("uv-list");
  const status = document.getElementById("uv-status");
  const plot = document.getElementById("uv-plot");
  const minInput = document.getElementById("uv-min");
  const maxInput = document.getElementById("uv-max");
  const kinRadio = document.getElementById("uv-mode-kin");
  const kinPanel = document.getElementById("uv-kin-panel");
  const kinFile = document.getElementById("uv-kin-file");
  const kinFileRow = document.getElementById("uv-kin-file-row");
  const kinTrace = document.getElementById("uv-kin-trace");
  const kinTraceRow = document.getElementById("uv-kin-trace-row");
  const kinSkipStart = document.getElementById("uv-kin-skip-start");
  const kinSkipEnd = document.getElementById("uv-kin-skip-end");
  const kinEvery = document.getElementById("uv-kin-every");
  const kinLegend = document.getElementById("uv-kin-legend");
  const kinYMin = document.getElementById("uv-kin-ymin");
  const kinYMax = document.getElementById("uv-kin-ymax");
  const kinConc = document.getElementById("uv-kin-conc");
  const kinUnit = document.getElementById("uv-kin-unit");
  const kinPath = document.getElementById("uv-kin-path");
  const kinZero = document.getElementById("uv-kin-zero");
  const kinInf = document.getElementById("uv-kin-inf");
  const kinInfo = document.getElementById("uv-kin-info");
  const kinWindow = [0, 1, 2].map(i => ({ from: document.getElementById("uv-kin-w" + i + "-from"), to: document.getElementById("uv-kin-w" + i + "-to") }));
  const fitsBox = document.getElementById("uv-fits");
  const fitsPlot = document.getElementById("uv-kin-plot");
  const kinetic = () => Boolean(kinRadio.checked);
  const COLORS = ["#c4520a", "#1f5fa8", "#2a8a4a", "#8a3fa0", "#b08900", "#555555", "#d1336d", "#0c8a8a"];
  const CONC = { M: 1, mM: 1e-3, "µM": 1e-6 };
  const SATURATED = 9.999; // Cary instruments write 10 when the detector is overranged
  const timeTraces = []; // { file, t, a, unit } from Time/Abs files (kinetics mode)
  const spectra = []; // { file, name, x, y, masked, label, visible, color, conc, concUnit, path }
  let nextColor = 0;

  // ---- LaTeX-style legend names (same rules as the voltammetry plotter)
  const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", Delta: "Δ", epsilon: "ε", lambda: "λ", mu: "μ", pi: "π", sigma: "σ", omega: "ω", Omega: "Ω",
                  pm: "±", cdot: "·", times: "×", circ: "°", to: "→", rightarrow: "→", leftarrow: "←", approx: "≈", degree: "°" };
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

  const escapeHtml = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");

  // ---- Parsing
  function splitRow(line, delimiter) {
    return line.split(delimiter).map(cell => cell.trim().replace(/^"|"$/g, ""));
  }
  const toNumber = cell => (cell !== undefined && cell !== "" && /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(cell) ? Number(cell) : NaN);

  // Returns [{ name, x, y, masked }]. Handles column pairs (Cary: name row, "Wavelength (nm),Abs" row, then data until a blank
  // line), one shared wavelength column with several spectra, and plain two-column files.
  function parseSpectra(text, fileName) {
    const lines = text.replace(/^﻿/, "").split(/\r\n|\r|\n/);
    const sample = lines.slice(0, 40).join("\n");
    const delimiter = [",", "\t", ";"].map(d => [d, sample.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
    const rows = lines.map(line => splitRow(line, delimiter));
    const isBlank = row => row.every(cell => cell === "");

    const isXHead = cell => /wavelength|^\s*nm\s*$|\(nm\)|^time\b/i.test(cell);
    let header = rows.findIndex(row => row.some(isXHead));
    let first;
    if (header >= 0) {
      first = header + 1;
    } else {
      first = rows.findIndex(row => toNumber(row[0]) === toNumber(row[0]) && toNumber(row[1]) === toNumber(row[1]));
      if (first < 0) throw new Error("no wavelength and absorbance columns found");
      header = -1;
    }
    let last = first;
    while (last < rows.length && !isBlank(rows[last])) last++;
    const data = rows.slice(first, last);

    const width = Math.max(...data.map(row => row.length), 0);
    const head = header >= 0 ? rows[header] : [];
    const xCols = [];
    if (header >= 0) head.forEach((cell, j) => { if (isXHead(cell)) xCols.push(j); });
    if (!xCols.length) xCols.push(0);

    const out = [];
    xCols.forEach((xc, k) => {
      const end = k + 1 < xCols.length ? xCols[k + 1] : width;
      for (let yc = xc + 1; yc < end; yc++) {
        const yHead = head[yc] || "";
        if (header >= 0 && yHead === "" && !data.some(row => Number.isFinite(toNumber(row[yc])))) continue;
        const titleRow = header > 0 ? rows[header - 1] : [];
        if (header >= 0 && /^time\b/i.test(head[xc])) { // the Time/Abs column pair: kept apart from the spectra
          const t = [], a = [];
          data.forEach(row => { const x = toNumber(row[xc]), y = toNumber(row[yc]); if (Number.isFinite(x) && Number.isFinite(y)) { t.push(x); a.push(y); } });
          const unit = head[xc].match(/\(([^)]*)\)/);
          if (t.length >= 3) out.push({ trace: true, name: (titleRow[xc] || titleRow[yc] || "").trim(), t, a, unit: normaliseTimeUnit(unit ? unit[1] : "min") });
          continue;
        }
        const name = (titleRow[xc] || titleRow[yc] || "").trim() || (yHead && !/^abs/i.test(yHead) ? yHead : "") || fileName.replace(/\.[^.]*$/, "");
        const percent = /%\s*T/i.test(yHead);
        const points = [];
        let masked = 0;
        data.forEach(row => {
          const x = toNumber(row[xc]);
          let y = toNumber(row[yc]);
          if (!Number.isFinite(x) || !Number.isFinite(y)) return;
          if (percent) y = y > 0 ? -Math.log10(y / 100) : NaN;
          if (y >= SATURATED) { masked++; y = NaN; }
          points.push([x, y]);
        });
        if (points.length < 2) continue;
        points.sort((a, b) => a[0] - b[0]);
        out.push({ name, x: points.map(p => p[0]), y: points.map(p => p[1]), masked, transmittance: percent });
      }
    });
    if (!out.length) throw new Error("no spectra found");
    return out;
  }
  window.__uvParse = parseSpectra;


  // Time / absorbance columns of a Cary kinetics file: a "Time (min)" column followed by "Abs" at the monitored wavelength.
  function normaliseTimeUnit(text) {
    const u = String(text || "").trim().toLowerCase();
    if (/^(s|sec|secs|second|seconds)$/.test(u)) return "s";
    if (/^(m|min|mins|minute|minutes)$/.test(u)) return "min";
    if (/^(h|hr|hrs|hour|hours)$/.test(u)) return "h";
    return u || "min";
  }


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
  // ---- Plot
  const positive = input => { const v = parseFloat(input.value); return Number.isFinite(v) && v > 0 ? v : null; };
  const limit = input => { const v = parseFloat(input.value); return Number.isFinite(v) ? v : null; };

  function scaling(s) {
    const c = positive(s.concInput);
    if (c === null) return null;
    const path = positive(s.pathInput) || 1;
    return 1 / (c * CONC[s.concUnit] * path);
  }

  function drawSingle() {
    const lo = limit(minInput), hi = limit(maxInput);
    const traces = [], range = { y: [Infinity, -Infinity], y2: [Infinity, -Infinity] };
    let anyEps = false, anyAu = false;
    spectra.forEach(s => {
      if (!s.visible) return;
      const factor = scaling(s);
      const axis = factor === null ? "y2" : "y";
      const xs = [], ys = [];
      s.x.forEach((x, i) => {
        if ((lo !== null && x < lo) || (hi !== null && x > hi)) return;
        const v = s.y[i] * (factor === null ? 1 : factor);
        xs.push(x); ys.push(Number.isFinite(v) ? v : null);
        if (Number.isFinite(v)) { range[axis][0] = Math.min(range[axis][0], v); range[axis][1] = Math.max(range[axis][1], v); }
      });
      if (factor === null) anyAu = true; else anyEps = true;
      traces.push({
        x: xs, y: ys, yaxis: axis, mode: "lines", connectgaps: false,
        name: wrapLegend(s.label.trim() ? texToHtml(s.label) : s.name.replace(/&/g, "&amp;").replace(/</g, "&lt;"), legendChars()),
        line: { color: COLORS[s.color % COLORS.length], width: 3 },
        hovertemplate: "%{x:.1f} nm<br>%{y:.4g}<extra></extra>",
      });
      s.noteEl.textContent = (factor === null ? "Plotted in a.u." : "Plotted as ε (path length " + (positive(s.pathInput) || 1) + " cm" + (positive(s.pathInput) ? "" : ", assumed") + ").") +
        (s.masked ? " " + s.masked + " saturated point" + (s.masked > 1 ? "s" : "") + " (absorbance of 10, detector overrange) left out." : "") +
        (s.transmittance ? " Converted from %T to absorbance." : "");
    });
    if (!traces.length) { Plotly.purge(plot); status.textContent = spectra.length ? "Select at least one spectrum to plot." : "Ready. Choose a file."; return; }
    status.textContent = "";

    // same look as the kinetics plot: open axes (no top or right line) and 18 pt titles; spectrum colours are unchanged
    const axisStyle = noTopRight;
    const padded = ([a, b]) => (Number.isFinite(a) ? [a - 0.05 * ((b - a) || 1), b + 0.05 * ((b - a) || 1)] : undefined);
    const layout = {
      xaxis: Object.assign({ title: { text: "Wavelength / nm", font: { size: 18 } }, range: lo !== null || hi !== null ? [lo !== null ? lo : Math.min(...spectra.flatMap(s => s.x)), hi !== null ? hi : Math.max(...spectra.flatMap(s => s.x))] : undefined, autorange: lo === null && hi === null }, axisStyle),
      yaxis: Object.assign({
        title: { text: anyEps ? "<i>ε</i> / M<sup>−1</sup> cm<sup>−1</sup>" : "Absorbance", font: { size: 18 } },
        range: padded(anyEps ? range.y : range.y2), exponentformat: "power",
      }, axisStyle),
      margin: { l: 90, r: anyEps && anyAu ? 80 : 20, t: 20, b: 70 },
      paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: true,
      legend: { orientation: "v", x: anyEps && anyAu ? 1.12 : 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 },
      hovermode: "closest",
    };
    if (anyEps && anyAu) {
      layout.yaxis2 = Object.assign({ title: { text: "Absorbance", font: { size: 18 } }, overlaying: "y", side: "right", range: padded(range.y2) }, axisStyle, { mirror: false });
    } else if (!anyEps) {
      // all a.u.: traces were assigned to y2, so move them to the single left axis
      traces.forEach(t => { t.yaxis = "y"; });
    }
    Plotly.react(plot, traces, layout, { responsive: true, displaylogo: false });
  }


  // ---- Kinetics (follows the usual Cary analysis): spectra from one file, plus a Time/Abs file at the monitored wavelength
  const KIN = { first: "#0000ff", last: "#ff0000", mid: "#c0c0c0", fit: "#0000ff" };
  const SECONDS = { s: 1, min: 60, h: 3600 };
  const noTopRight = { showline: true, mirror: false, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };

  // Ordinary least squares: y = intercept + slope * x
  function linfit(x, y) {
    const pts = x.map((v, i) => [v, y[i]]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
    const n = pts.length;
    if (n < 3) return null;
    const mx = pts.reduce((a, p) => a + p[0], 0) / n, my = pts.reduce((a, p) => a + p[1], 0) / n;
    let sxx = 0, sxy = 0, syy = 0;
    pts.forEach(p => { sxx += (p[0] - mx) ** 2; sxy += (p[0] - mx) * (p[1] - my); syy += (p[1] - my) ** 2; });
    if (sxx === 0) return null;
    const slope = sxy / sxx, intercept = my - slope * mx;
    const r2 = syy === 0 ? 1 : (sxy * sxy) / (sxx * syy);
    return { slope, intercept, r2, n };
  }

  function sci(v) {
    if (!Number.isFinite(v)) return "n/a";
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 0.01 && a < 1000) return v.toPrecision(3);
    const [m, e] = v.toExponential(2).split("e");
    return m + " × 10<sup>" + String(Number(e)).replace("-", "−") + "</sup>";
  }

  function kineticsScale() {
    const c = positive(kinConc);
    if (c === null) return null;
    return 1 / (c * CONC[kinUnit.value || "mM"] * (positive(kinPath) || 1));
  }
  const number = input => { const v = parseFloat(input.value); return Number.isFinite(v) ? v : null; };
  const wholeNumber = input => { const v = Math.floor(parseFloat(input.value)); return Number.isFinite(v) && v > 0 ? v : 0; };

  function chosen(select, names) {
    if (!names.includes(select.value)) select.value = names[0];
    return select.value;
  }

  function drawKinetics() {
    const files = [...new Set(spectra.map(s => s.file).concat(timeTraces.map(t => t.file)))];
    const info = [];
    fitsBox.style.display = "none";
    if (!files.length) { Plotly.purge(plot); status.textContent = "Choose a kinetics file (spectra plus a Time/Abs column)."; return; }
    const fileName = chosen(kinFile, files);
    const all = spectra.filter(s => s.file === fileName);
    const fileTraces = timeTraces.filter(t => t.file === fileName);

    // ---- Spectra: first in blue, last in red, every n-th intermediate spectrum in thin silver
    if (!all.length) {
      Plotly.purge(plot);
      status.textContent = "This file has no spectra (wavelength and absorbance columns).";
    } else {
      const skipStart = wholeNumber(kinSkipStart), skipEnd = wholeNumber(kinSkipEnd);
      const used = all.slice(skipStart, Math.max(skipStart, all.length - skipEnd));
      if (used.length < 2) {
        Plotly.purge(plot);
        status.textContent = "This file has " + all.length + " spectra; skipping " + skipStart + " at the start and " + skipEnd + " at the end leaves " + used.length + ". At least two must remain.";
      } else {
        status.textContent = "";
        const lo = limit(minInput), hi = limit(maxInput), yLo = number(kinYMin), yHi = number(kinYMax);
        const every = Math.max(1, wholeNumber(kinEvery) || 3);
        const factor = kineticsScale();
        const traces = [], yr = [Infinity, -Infinity];
        const lines = used.map((s, i) => {
          const xs = [], ys = [];
          s.x.forEach((x, j) => {
            if ((lo !== null && x < lo) || (hi !== null && x > hi)) return;
            const v = s.y[j] * (factor === null ? 1 : factor);
            xs.push(x); ys.push(Number.isFinite(v) ? v : null);
            if (Number.isFinite(v)) { yr[0] = Math.min(yr[0], v); yr[1] = Math.max(yr[1], v); }
          });
          return { xs, ys, number: skipStart + i + 1, first: i === 0, last: i === used.length - 1 };
        });
        let middleShown = false;
        lines.filter(l => !l.first && !l.last && (l.number - skipStart) % every === 0).forEach(l => {
          traces.push({ x: l.xs, y: l.ys, mode: "lines", connectgaps: false, name: "Intermediate spectra", showlegend: !middleShown, legendgroup: "mid", legendrank: 2,
                        line: { color: KIN.mid, width: 0.8 }, hovertemplate: "%{x:.1f} nm<br>%{y:.4g}<extra>spectrum " + l.number + "</extra>" });
          middleShown = true;
        });
        lines.filter(l => l.first || l.last).forEach(l => {
          traces.push({ x: l.xs, y: l.ys, mode: "lines", connectgaps: false, name: "Spectrum " + l.number, legendrank: l.first ? 1 : 3,
                        line: { color: l.first ? KIN.first : KIN.last, width: 3 }, hovertemplate: "%{x:.1f} nm<br>%{y:.4g}<extra>spectrum " + l.number + "</extra>" });
        });
        const allX = used.flatMap(s => s.x);
        const xLo = lo !== null ? lo : Math.min(...allX), xHi = hi !== null ? hi : Math.max(...allX);
        const pad = (yr[1] - yr[0]) * 0.04 || 0.1;
        Plotly.react(plot, traces, {
          xaxis: Object.assign({ title: { text: "Wavelength / nm", font: { size: 18 } }, range: [xLo, xHi] }, noTopRight),
          yaxis: Object.assign({ title: { text: factor === null ? "Absorbance" : "<i>ε</i> / M<sup>−1</sup> cm<sup>−1</sup>", font: { size: 18 } },
                                 range: [yLo !== null ? yLo : yr[0] - pad, yHi !== null ? yHi : yr[1] + pad], exponentformat: "power" }, noTopRight),
          margin: { l: 90, r: 20, t: 20, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: Boolean(kinLegend.checked),
          legend: { orientation: "v", x: 1, xanchor: "right", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 }, hovermode: "closest",
        }, { responsive: true, displaylogo: false });
        info.push("Spectra: " + all.length + (skipStart || skipEnd ? "; plotting " + (skipStart + 1) + "–" + (skipStart + used.length) : "") + ".");
      }
    }

    // ---- Time/Abs data and fits
    if (!fileTraces.length) {
      info.push("No “Time (min)” / “Abs” column was found in this file, so there are no kinetic fits.");
    } else {
      drawFits(fileTraces[Math.min(Number(kinTrace.value) || 0, fileTraces.length - 1)], info);
    }
    kinInfo.textContent = info.join(" ");
  }

  // ---- Figure for the three fits. The fit details are written inside each graph, in a spot that touches no data:
  // the corners and edges are tried in turn and, if every one is crossed by data or the fit line, the y-axis is extended
  // upwards to leave a clear band for the text. Sizes are in pixels, so the figure is built for a given width.
  const FIT_H = 1300, FIT_MARGIN = { l: 90, r: 20, t: 40, b: 60 }, FIT_GAP_PX = 105;
  let fitState = null;
  const plain = html => html.replace(/<[^>]+>/g, "");

  function buildFitFigure(width) {
    const { models, unit, tMin, tMax } = fitState;
    const plotW = Math.max(300, width - FIT_MARGIN.l - FIT_MARGIN.r), plotH = FIT_H - FIT_MARGIN.t - FIT_MARGIN.b;
    const graphPx = (plotH - 2 * FIT_GAP_PX) / 3, gap = FIT_GAP_PX / plotH, h = graphPx / plotH;
    const tPad = 0.03 * ((tMax - tMin) || 1), xr = [tMin - tPad, tMax + tPad];
    const layout = { width, height: FIT_H, margin: FIT_MARGIN, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false, annotations: [], hovermode: "closest" };
    const data = [];

    models.forEach((m, i) => {
      const sfx = i === 0 ? "" : String(i + 1);
      const top = 1 - i * (h + gap);
      const inside = m.points.filter(p => p.inside && Number.isFinite(p.y));
      const ys = inside.map(p => p.y);
      let yr;
      if (ys.length) {
        const lo = Math.min(...ys), hi = Math.max(...ys), pad = 0.08 * ((hi - lo) || Math.abs(hi) || 1);
        yr = [lo - pad, hi + pad];
      }
      // points outside the fit range are drawn in gray only where they fall inside the visible y range
      const outside = m.points.filter(p => !p.inside && Number.isFinite(p.y) && (!yr || (p.y >= yr[0] && p.y <= yr[1])));
      const segment = m.fit && m.fitRange ? [[m.fitRange[0], m.fit.intercept + m.fit.slope * m.fitRange[0]], [m.fitRange[1], m.fit.intercept + m.fit.slope * m.fitRange[1]]] : null;

      // text box
      let lines = null, place = null;
      if (m.fit && m.fitRange && yr) {
        lines = [m.equation, "<i>k</i> = " + m.k, "<i>R</i><sup>2</sup> = " + m.fit.r2.toFixed(4)];
        const boxW = Math.max(...lines.map(l => plain(l).length)) * 7.4 + 18, boxH = lines.length * 18 + 12;
        const obstacles = inside.concat(outside).map(p => [p.t, p.y]);
        if (segment) for (let k = 0; k <= 80; k++) obstacles.push([segment[0][0] + (segment[1][0] - segment[0][0]) * k / 80, segment[0][1] + (segment[1][1] - segment[0][1]) * k / 80]);
        const toPx = (t, y, range) => [(t - xr[0]) / (xr[1] - xr[0]) * plotW, (range[1] - y) / (range[1] - range[0]) * graphPx];
        const edge = 10, clear = 9;
        const spots = [["right", "top"], ["left", "top"], ["right", "bottom"], ["left", "bottom"], ["center", "top"], ["center", "bottom"], ["left", "middle"], ["right", "middle"]];
        const box = ([hx, vy]) => {
          const x0 = hx === "left" ? edge : (hx === "right" ? plotW - edge - boxW : (plotW - boxW) / 2);
          const y0 = vy === "top" ? edge : (vy === "bottom" ? graphPx - edge - boxH : (graphPx - boxH) / 2);
          return [x0, y0, x0 + boxW, y0 + boxH];
        };
        const free = (b, range) => !obstacles.some(([t, y]) => { const [px, py] = toPx(t, y, range); return px > b[0] - clear && px < b[2] + clear && py > b[1] - clear && py < b[3] + clear; });
        let chosen = spots.find(sp => free(box(sp), yr));
        if (!chosen) { // extend the y-axis upwards so that a clear band exists above all the data
          const lo = Math.min(...obstacles.map(o => o[1]).concat(yr[0] + 0)), hi = Math.max(...obstacles.map(o => o[1]));
          const low = yr[0], span1 = (hi - low) || 1, need = boxH + edge + clear + 8;
          yr = [low, low + span1 * graphPx / (graphPx - need)];
          chosen = ["right", "top"];
        }
        const b = box(chosen);
        place = {
          x: chosen[0] === "left" ? b[0] / plotW : (chosen[0] === "right" ? b[2] / plotW : 0.5), xanchor: chosen[0],
          y: chosen[1] === "top" ? 1 - b[1] / graphPx : (chosen[1] === "bottom" ? 1 - b[3] / graphPx : 0.5), yanchor: chosen[1],
        };
      }

      layout["xaxis" + sfx] = Object.assign({ domain: [0, 1], anchor: "y" + sfx, range: xr, title: { text: "Time / " + unit, font: { size: 18 } } }, noTopRight);
      layout["yaxis" + sfx] = Object.assign({ domain: [top - h, top], anchor: "x" + sfx, title: { text: m.ylabel, font: { size: 18 } }, exponentformat: "power", range: yr }, noTopRight);
      if (outside.length) data.push({ x: outside.map(p => p.t), y: outside.map(p => p.y), xaxis: "x" + sfx, yaxis: "y" + sfx, mode: "markers", marker: { symbol: "x", color: "#bdbdbd", size: 8 },
                                      hovertemplate: "t = %{x:.4g} " + unit + "<br>%{y:.4g}<extra>outside fit range</extra>" });
      data.push({ x: inside.map(p => p.t), y: inside.map(p => p.y), xaxis: "x" + sfx, yaxis: "y" + sfx, mode: "markers", marker: { symbol: "x", color: "#000", size: 8 },
                  hovertemplate: "t = %{x:.4g} " + unit + "<br>%{y:.4g}<extra></extra>" });
      if (segment) data.push({ x: [segment[0][0], segment[1][0]], y: [segment[0][1], segment[1][1]], xaxis: "x" + sfx, yaxis: "y" + sfx, mode: "lines", line: { color: KIN.fit, width: 1.8 }, hoverinfo: "skip" });

      layout.annotations.push({ xref: "paper", yref: "paper", x: 0, y: top + 6 / plotH, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: 16 },
                                text: "<b>" + m.title + "</b>" + (m.fit && m.fitRange ? "   <span style='font-size:13px'>(fit " + +m.fitRange[0].toPrecision(4) + "–" + +m.fitRange[1].toPrecision(4) + " " + unit + ", " + m.fit.n + " points)</span>" : "") });
      if (lines && place) {
        layout.annotations.push({ xref: "x" + sfx + " domain", yref: "y" + sfx + " domain", x: place.x, y: place.y, xanchor: place.xanchor, yanchor: place.yanchor,
                                  showarrow: false, align: "left", font: { size: 13 }, text: lines.join("<br>") });
      } else if (!(m.fit && m.fitRange)) {
        layout.annotations.push({ xref: "x" + sfx + " domain", yref: "y" + sfx + " domain", x: 0.5, y: 0.5, showarrow: false, font: { size: 13 }, text: "fewer than three points in the fit range" });
      }
    });
    return { data, layout };
  }

  function drawFits(trace, info) {
    const unit = trace.unit, zero = number(kinZero) || 0;
    const pts = trace.t.map((t, i) => ({ t: t - zero, a: trace.a[i] })).filter(p => Number.isFinite(p.t) && Number.isFinite(p.a));
    if (pts.length < 3) { info.push("Fewer than three time points."); return; }

    // A∞ : the largest absorbance in the file when the signal rises, the smallest when it falls (or the value you enter)
    const edge = Math.max(2, Math.floor(0.1 * pts.length));
    const mean = list => list.reduce((a, p) => a + p.a, 0) / list.length;
    const rising = mean(pts.slice(-edge)) >= mean(pts.slice(0, edge));
    const aLow = Math.min(...pts.map(p => p.a)), aHigh = Math.max(...pts.map(p => p.a));
    let entered = number(kinInf), rejected = null;
    // A∞ has to lie at or beyond the end of the change (above the data if it rises, below if it falls); inside the data range |A − A∞| is V-shaped and
    // the first and second order fits give a negative k
    if (entered !== null && (rising ? entered < aHigh : entered > aLow)) { rejected = entered; entered = null; }
    const aInf = entered !== null ? entered : (rising ? aHigh : aLow);
    const residual = a => Math.abs(a - aInf);
    const inv = v => (v > 0 ? v : NaN);

    const models = [
      { title: "Zero order", ylabel: "Absorbance", value: p => p.a },
      { title: "First order", ylabel: "ln(|<i>A</i> − <i>A</i><sub>∞</sub>|)", value: p => Math.log(inv(residual(p.a))) },
      { title: "Second order", ylabel: "1 / |<i>A</i> − <i>A</i><sub>∞</sub>|", value: p => 1 / inv(residual(p.a)) },
    ];
    const sec = SECONDS[unit];
    const kText = (k, power) => {
      const au = power === "zero" ? "a.u. " : (power === "second" ? "a.u.<sup>−1</sup> " : "");
      return sci(k) + " " + au + unit + "<sup>−1</sup>" + (sec && unit !== "s" ? " (" + sci(k / sec) + " " + au + "s<sup>−1</sup>)" : "");
    };
    models.forEach((m, i) => {
      const from = number(kinWindow[i].from), to = number(kinWindow[i].to);
      m.points = pts.map(p => ({ t: p.t, a: p.a, y: m.value(p), inside: (from === null || p.t >= from) && (to === null || p.t <= to) }));
      const fitPts = m.points.filter(p => p.inside && Number.isFinite(p.y));
      m.fit = linfit(fitPts.map(p => p.t), fitPts.map(p => p.y));
      m.fitRange = fitPts.length ? [Math.min(...fitPts.map(p => p.t)), Math.max(...fitPts.map(p => p.t))] : null;
      m.excluded = m.points.filter(p => p.inside && !Number.isFinite(p.y)).length;
    });
    // Rate constant of each order.
    const signed = (v, first) => (v < 0 ? "−" : (first ? "" : "+")) + sci(Math.abs(v));
    models.forEach((m, i) => {
      if (!m.fit || !m.fitRange) return;
      const { slope, intercept } = m.fit;
      const k = i === 0 ? Math.abs(slope) : (i === 1 ? -slope : slope);
      m.k = kText(k, ["zero", "first", "second"][i]);
      const lhs = ["<i>A</i>", "ln|<i>A</i> − <i>A</i><sub>∞</sub>|", "1 / |<i>A</i> − <i>A</i><sub>∞</sub>|"][i];
      m.equation = lhs + " = " + signed(slope, true) + " <i>t</i> " + signed(intercept, false).replace(/^([+−])/, "$1 ");
    });

    fitsBox.style.display = "";
    const tAll = pts.map(p => p.t), tMin = Math.min(...tAll), tMax = Math.max(...tAll);
    fitState = { models, unit, tMin, tMax };
    const fig = buildFitFigure(fitsPlot.clientWidth || 900);
    Plotly.react(fitsPlot, fig.data, fig.layout, { responsive: true, displaylogo: false });

    info.push("Time/Abs: " + pts.length + " points, " + +tMin.toPrecision(5) + " to " + +tMax.toPrecision(5) + " " + unit + (zero ? " (after subtracting " + zero + ")" : "") + ".");
    if (rejected !== null) info.push("The A∞ you entered (" + rejected + ") lies inside the measured range (" + +aLow.toPrecision(4) + " to " + +aHigh.toPrecision(4) + "), where the first and second order fits cannot work, so it was ignored.");
    info.push("A∞ = " + +aInf.toPrecision(5) + (entered === null ? (rising ? " (largest absorbance in the file" : " (smallest absorbance in the file") + "; type a value at or beyond it to override)." : "."));
    const dropped = Math.max(models[1].excluded, models[2].excluded);
    if (dropped) info.push(dropped + " point" + (dropped > 1 ? "s" : "") + " with A = A∞ cannot be used in the first and second order fits.");
  }

  function draw() {
    kinPanel.style.display = kinetic() ? "" : "none";
    if (!kinetic()) { fitsBox.style.display = "none"; kinInfo.textContent = ""; drawSingle(); return; }
    drawKinetics();
  }

  // ---- File list
  function renderList() {
    list.replaceChildren();
    const spectraNames = [...new Set(spectra.map(s => s.file))];
    const allNames = [...new Set(spectra.map(s => s.file).concat(timeTraces.map(t => t.file)))];
    const fill = (select, names, row) => {
      const previous = select.value; // rebuilding the options would otherwise reset the choice to the first file
      select.replaceChildren();
      names.forEach(n => { const o = document.createElement("option"); o.value = n; o.textContent = n; select.append(o); });
      select.value = names.includes(previous) ? previous : (names[0] || "");
      row.style.display = names.length > 1 ? "" : "none";
    };
    fill(kinFile, allNames, kinFileRow);
    const mineTraces = timeTraces.filter(t => t.file === kinFile.value);
    kinTrace.replaceChildren();
    mineTraces.forEach((t, i) => { const o = document.createElement("option"); o.value = String(i); o.textContent = t.name || "Time/Abs " + (i + 1); kinTrace.append(o); });
    if (!mineTraces.length || Number(kinTrace.value) >= mineTraces.length || kinTrace.value === "") kinTrace.value = "0";
    kinTraceRow.style.display = mineTraces.length > 1 ? "" : "none";
    if (kinetic()) return; // kinetics mode: no per-spectrum controls
    const names = spectraNames;
    names.forEach(fileName => {
      const box = document.createElement("div");
      box.style.cssText = "border:1px solid #ddd; padding:.6rem 1rem; margin-bottom:.75rem";
      const title = document.createElement("strong");
      title.textContent = fileName;
      box.append(title);
      const remove = document.createElement("button");
      remove.type = "button"; remove.textContent = "Remove file"; remove.style.marginLeft = "1rem";
      remove.addEventListener("click", () => { for (let i = spectra.length - 1; i >= 0; i--) if (spectra[i].file === fileName) spectra.splice(i, 1); renderList(); draw(); });
      box.append(remove);
      const mine = spectra.filter(s => s.file === fileName);
      [["All", true], ["None", false]].forEach(([text, value]) => {
        const button = document.createElement("button");
        button.type = "button"; button.textContent = text; button.style.marginLeft = ".5rem";
        button.addEventListener("click", () => { mine.forEach(s => { s.visible = value; s.showBox.checked = value; }); draw(); });
        box.append(button);
      });

      mine.forEach(s => {
        const row = document.createElement("div");
        row.style.cssText = "margin:.6rem 0; padding:.4rem .6rem; background:#fbfbfb; border-left:3px solid " + COLORS[s.color % COLORS.length];
        const showLabel = document.createElement("label");
        s.showBox = document.createElement("input");
        s.showBox.type = "checkbox"; s.showBox.checked = s.visible;
        s.showBox.addEventListener("change", () => { s.visible = s.showBox.checked; draw(); });
        const nameText = document.createElement("strong");
        nameText.textContent = " " + s.name + " (" + s.x.length + " points, " + Math.min(...s.x).toFixed(0) + "–" + Math.max(...s.x).toFixed(0) + " nm)";
        nameText.style.color = COLORS[s.color % COLORS.length];
        showLabel.append(s.showBox, nameText);
        row.append(showLabel, document.createElement("br"));

        const legend = document.createElement("label");
        legend.textContent = "Legend name: ";
        const legendInput = document.createElement("input");
        legendInput.type = "text"; legendInput.size = 28; legendInput.value = s.label; legendInput.placeholder = s.name;
        legendInput.addEventListener("input", () => { s.label = legendInput.value; draw(); });
        legend.append(legendInput);

        s.noteEl = document.createElement("div");
        s.noteEl.className = "note";
        const conc = document.createElement("label");
        conc.textContent = "  Concentration: ";
        s.concInput = document.createElement("input");
        s.concInput.type = "number"; s.concInput.min = "0"; s.concInput.step = "any"; s.concInput.style.width = "7rem"; s.concInput.value = s.conc;
        s.concInput.addEventListener("input", () => { s.conc = s.concInput.value; draw(); });
        s.unitSelect = document.createElement("select");
        Object.keys(CONC).forEach(u => { const o = document.createElement("option"); o.value = u; o.textContent = u; if (u === s.concUnit) o.selected = true; s.unitSelect.append(o); });
        s.unitSelect.addEventListener("change", () => { s.concUnit = s.unitSelect.value; draw(); });
        conc.append(s.concInput, " ", s.unitSelect);

        const path = document.createElement("label");
        path.textContent = "  Path length (cm): ";
        s.pathInput = document.createElement("input");
        s.pathInput.type = "number"; s.pathInput.min = "0"; s.pathInput.step = "any"; s.pathInput.style.width = "5rem"; s.pathInput.placeholder = "1"; s.pathInput.value = s.path;
        s.pathInput.addEventListener("input", () => { s.path = s.pathInput.value; draw(); });
        path.append(s.pathInput);

        row.append(legend, conc, path, s.noteEl);
        box.append(row);
      });
      list.append(box);
    });
  }

  fileInput.addEventListener("change", async () => {
    const problems = [], notes = [];
    for (const file of Array.from(fileInput.files)) {
      try {
        const found = parseSpectra(await file.text(), file.name);
        found.filter(item => item.trace).forEach(item => { timeTraces.push(Object.assign(item, { file: file.name })); });
        const mine = found.filter(item => !item.trace);
        mine.forEach(item => spectra.push(Object.assign(item, {
          file: file.name, label: "", visible: true, color: nextColor++, conc: "", concUnit: "mM", path: "",
        })));
        if (found.some(item => item.trace)) notes.push(file.name + ": Time/Abs column found (used in Kinetics mode).");
      } catch (error) {
        problems.push(file.name + ": " + error.message + ".");
      }
    }
    fileInput.value = "";
    renderList();
    draw();
    if (problems.length || notes.length) status.textContent = problems.concat(notes).join(" ");
  });
  [minInput, maxInput].forEach(el => el.addEventListener("input", draw));

  // ---- Saving: 600 dpi PNG (6 x 4 in) or SVG
  const DPI = 600, WIDTH_IN = 6, HEIGHT_IN = 4, BASE_PX = 900;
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
  async function save(format, target, filename, heightIn) {
    if (!target.data || !target.data.length) { status.textContent = "Nothing to save yet."; return; }
    const options = { format, width: BASE_PX, height: Math.round(BASE_PX * heightIn / WIDTH_IN), scale: DPI * WIDTH_IN / BASE_PX };
    if (format === "svg") { Plotly.downloadImage(target, Object.assign({ filename }, options)); return; }
    try {
      const url = await Plotly.toImage(target, options);
      const bytes = Uint8Array.from(atob(url.split(",")[1]), ch => ch.charCodeAt(0));
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([addDpi(bytes, DPI)], { type: "image/png" }));
      link.download = filename + ".png";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    } catch (error) {
      status.textContent = "Could not save the image: " + error.message;
    }
  }
  const spectraName = () => (kinetic() ? "uv-vis-kinetics-spectra" : "uv-vis");
  document.getElementById("uv-png").addEventListener("click", () => save("png", plot, spectraName(), HEIGHT_IN));
  document.getElementById("uv-svg").addEventListener("click", () => save("svg", plot, spectraName(), HEIGHT_IN));
  const fitsFigure = () => (fitState ? buildFitFigure(BASE_PX) : fitsPlot);
  document.getElementById("uv-kin-png").addEventListener("click", () => save("png", fitsFigure(), "uv-vis-kinetics-fits", 6 * FIT_H / BASE_PX));
  document.getElementById("uv-kin-svg").addEventListener("click", () => save("svg", fitsFigure(), "uv-vis-kinetics-fits", 6 * FIT_H / BASE_PX));
  let resizeTimer = null;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (kinetic() && fitState) draw(); }, 250); });

  // ---- Mode toggle and kinetics inputs
  [document.getElementById("uv-mode-single"), kinRadio].forEach(r => r.addEventListener("change", () => { renderList(); draw(); }));
  kinFile.addEventListener("change", () => { renderList(); draw(); });
  kinTrace.addEventListener("change", draw);
  [kinConc, kinPath, kinZero, kinInf, kinSkipStart, kinSkipEnd, kinEvery, kinYMin, kinYMax].concat(kinWindow.flatMap(w => [w.from, w.to])).forEach(el => el.addEventListener("input", draw));
  kinUnit.addEventListener("change", draw);
  kinLegend.addEventListener("change", draw);
  window.__uvKinetics = { linfit };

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
  const toolRoot = document.getElementById("uv");
  if (toolRoot) toolRoot.addEventListener("tool-reset", () => {
    spectra.length = 0; timeTraces.length = 0; nextColor = 0; fitState = null;
    resetControls(toolRoot, fileInput);
    kinInfo.textContent = "";
    fitsBox.style.display = "none";
    purge(fitsPlot);
    renderList();
    draw();
    purge(plot);
    status.textContent = "Ready. Choose a file.";
  });

  if (typeof Plotly === "undefined") status.textContent = "The Plotly library did not load. Check your internet connection and the browser console (F12).";
})();
