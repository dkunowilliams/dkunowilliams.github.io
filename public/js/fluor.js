/*
 * fluor.js - fluorescence spectra plotter with Stern–Volmer analysis (Tools page).
 *
 * Reads the fluorimeter's .dat files ("Luminescence Spectra": emission, one wavelength/intensity column pair per
 * spectrometer; "Excitation Spectra": excitation wavelengths, the excitation spectrum at the monitored emission
 * wavelength of each spectrometer, then the full emission x excitation matrix) and text/CSV files (wavelength and
 * intensity columns, Cary column pairs). Every spectrum has a type (emission, excitation, absorption) that decides its
 * y axis. Spectra can be normalized within a wavelength window. Emission spectra are integrated over a window for a
 * Stern–Volmer plot, F0/F against [Q], fitted per series.
 */
(function () {
  const $ = id => document.getElementById(id);
  const fileInput = $("fl-files"), list = $("fl-list"), status = $("fl-status"), plot = $("fl-plot");
  const minInput = $("fl-min"), maxInput = $("fl-max"), normSelect = $("fl-norm"), normAt = $("fl-norm-at"), normAtLabel = $("fl-norm-at-label");
  const normLo = $("fl-norm-lo"), normHi = $("fl-norm-hi"), axesSelect = $("fl-axes"), axisColor = $("fl-axis-color"), leftSelect = $("fl-left");
  const titleLeft = $("fl-ytitle-left"), titleRight = $("fl-ytitle-right"), showWindow = $("fl-show-window");
  const intLo = $("fl-int-lo"), intHi = $("fl-int-hi"), intBase = $("fl-int-base"), qName = $("fl-qname"), qScale = $("fl-qscale"), qUnit = $("fl-qunit");
  const freeInt = $("fl-free-int"), tauInput = $("fl-tau"), svTable = $("fl-sv-table"), svStatus = $("fl-sv-status"), svPlot = $("fl-sv-plot");
  const COLORS = ["#c4520a", "#1f5fa8", "#2a8a4a", "#8a3fa0", "#b08900", "#555555", "#d1336d", "#0c8a8a", "#6b4f2a", "#3f6fd1"];
  const KINDS = { em: "Emission", ex: "Excitation", abs: "Absorption", other: "Other" };
  const spectra = []; // see addSpectrum
  const seriesColor = {}; // Stern–Volmer series -> color
  let nextColor = 0, nextId = 1, lastSV = null;

  // ------------------------------------------------------------------ text helpers (same rules as the other plotters)
  const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", Delta: "Δ", epsilon: "ε", lambda: "λ", mu: "μ", nu: "ν", pi: "π", sigma: "σ", tau: "τ", omega: "ω", Omega: "Ω",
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
  const escapeHtml = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const num = el => { const v = parseFloat(el.value); return Number.isFinite(v) ? v : null; };
  const fmt = (x, d = 4) => (x === null || x === undefined || !Number.isFinite(x) ? "n/a" : String(+x.toPrecision(d)));
  const toNumber = cell => (cell !== undefined && cell !== "" && /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(cell) ? Number(cell) : NaN);
  const numbersOf = line => line.trim().split(/[\s,;]+/).filter(c => c !== "").map(toNumber);
  const sortedPairs = (x, y) => {
    const p = x.map((v, i) => [v, y[i]]).filter(q => Number.isFinite(q[0]) && Number.isFinite(q[1])).sort((a, b) => a[0] - b[0]);
    return { x: p.map(q => q[0]), y: p.map(q => q[1]) };
  };

  // ------------------------------------------------------------------ reading files
  // "Luminescence Spectra": header lines, a row "lambda(1) intensity(1) lambda(2) intensity(2)", then the data
  function parseLuminescence(lines) {
    const head = lines.slice(0, 30).join(" ");
    const exc = /Excitation wavelength\s*=\s*([\d.]+)/i.exec(head);
    const h = lines.findIndex(l => /lambda\s*\(\s*1\s*\)/i.test(l));
    if (h < 0) throw new Error("no lambda/intensity columns found");
    const rows = [];
    for (let i = h + 1; i < lines.length; i++) {
      const v = numbersOf(lines[i]);
      if (v.length >= 2 && v.every(Number.isFinite)) rows.push(v);
      else if (rows.length && lines[i].trim()) break;
    }
    const dets = [];
    const width = Math.max(...rows.map(r => r.length));
    for (let j = 0; j + 1 < width; j += 2) {
      const d = sortedPairs(rows.map(r => r[j]), rows.map(r => r[j + 1]));
      if (d.x.length > 2) dets.push(d);
    }
    if (!dets.length) throw new Error("no emission data found");
    // a spectrometer that recorded nothing (all zero) is left out
    const used = dets.filter(d => d.y.some(v => v !== 0));
    return [{ fmt: "lum", kind: "em", dets: used.length ? used : dets, det: "1", join: null, excitation: exc ? Number(exc[1]) : null }];
  }

  // "Excitation Spectra": excitation wavelengths; "Minimal Excitation Spectra" (per spectrometer: monitored emission
  // wavelength, then one value per excitation wavelength); "Full Excitation Spectra" (rows: for each spectrometer an
  // emission wavelength followed by one value per excitation wavelength)
  function parseExcitation(lines) {
    const iw = lines.findIndex(l => /Excitation Wavelengths/i.test(l));
    if (iw < 0) throw new Error("no excitation wavelengths found");
    let k = iw + 1;
    while (k < lines.length && !lines[k].trim()) k++;
    const exWl = numbersOf(lines[k]).filter(Number.isFinite);
    const n = exWl.length;
    if (n < 2) throw new Error("no excitation wavelengths found");
    const minimal = [];
    const iMin = lines.findIndex(l => /Minimal Excitation Spectra/i.test(l));
    const iFull = lines.findIndex(l => /Full Excitation Spectra/i.test(l));
    if (iMin >= 0) {
      let cur = null;
      for (let i = iMin + 1; i < (iFull >= 0 ? iFull : lines.length); i++) {
        const t = lines[i].trim();
        if (/^Spectrometer/i.test(t)) { cur = { mon: null, y: [] }; minimal.push(cur); continue; }
        if (!t || !cur) continue;
        const v = toNumber(t.split(/\s+/)[0]);
        if (!Number.isFinite(v)) continue;
        if (cur.mon === null) cur.mon = v; else if (cur.y.length < n) cur.y.push(v);
      }
    }
    const full = [];
    if (iFull >= 0) {
      for (let i = iFull + 1; i < lines.length; i++) {
        const v = numbersOf(lines[i]);
        if (v.length < n + 1 || !v.every(Number.isFinite)) { if (full.length && full[0].em.length && lines[i].trim()) break; continue; }
        for (let s = 0; (s + 1) * (n + 1) <= v.length; s++) {
          if (!full[s]) full[s] = { em: [], rows: [] };
          full[s].em.push(v[s * (n + 1)]);
          full[s].rows.push(v.slice(s * (n + 1) + 1, (s + 1) * (n + 1)));
        }
      }
    }
    const goodMin = minimal.filter(m => m.mon > 0 && m.y.length === n && m.y.some(v => v !== 0));
    const goodFull = full.filter(f => f.rows.some(r => r.some(v => v !== 0)));
    if (!goodMin.length && !goodFull.length) throw new Error("no excitation data found");
    const ex = { exWl, minimal: goodMin, full: goodFull, source: goodMin.length ? "min0" : "full0", lo: null, hi: null };
    const mon = goodMin.length ? goodMin[0].mon : null;
    if (mon !== null) { ex.lo = Math.round(mon - 5); ex.hi = Math.round(mon + 5); }
    else if (goodFull.length) {
      // the emission wavelength with the largest signal, ± 5 nm
      const f = goodFull[0];
      let best = 0, at = 0;
      f.rows.forEach((r, i) => { const m = Math.max(...r); if (m > best) { best = m; at = f.em[i]; } });
      ex.lo = Math.round(at - 5); ex.hi = Math.round(at + 5);
    }
    return [{ fmt: "exc", kind: "ex", ex }];
  }

  // text and CSV: Cary column pairs (name row, "Wavelength (nm)" row, data) or a wavelength column and intensity columns
  function parseXY(text, base) {
    const lines = text.replace(/^﻿/, "").split(/\r\n|\r|\n/);
    const sample = lines.slice(0, 40).join("\n");
    const delimiter = [",", "\t", ";"].map(d => [d, sample.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
    const split = l => (delimiter === "\t" || delimiter === "," || delimiter === ";" ? l.split(delimiter) : [l]).map(c => c.trim().replace(/^"|"$/g, ""));
    let rows = lines.map(split);
    // whitespace-separated files
    if (rows.slice(0, 40).every(r => r.length < 2)) rows = lines.map(l => l.trim().split(/\s+/));
    const isX = c => /wavelength|\(nm\)|^\s*nm\s*$/i.test(c);
    let header = rows.findIndex(r => r.some(isX));
    let first = header >= 0 ? header + 1 : rows.findIndex(r => Number.isFinite(toNumber(r[0])) && Number.isFinite(toNumber(r[1])));
    if (first < 0) throw new Error("no wavelength and intensity columns found");
    while (first < rows.length && !rows[first].some(c => Number.isFinite(toNumber(c)))) first++;
    let last = first;
    while (last < rows.length && rows[last].some(c => Number.isFinite(toNumber(c)))) last++;
    const data = rows.slice(first, last);
    const width = Math.max(...data.map(r => r.length));
    const head = header >= 0 ? rows[header] : [];
    const titles = header > 0 ? rows[header - 1] : [];
    const xCols = [];
    head.forEach((c, j) => { if (isX(c)) xCols.push(j); });
    if (!xCols.length) xCols.push(0);
    const out = [];
    xCols.forEach((xc, k) => {
      const end = k + 1 < xCols.length ? xCols[k + 1] : width;
      for (let yc = xc + 1; yc < end; yc++) {
        const d = sortedPairs(data.map(r => toNumber(r[xc])), data.map(r => toNumber(r[yc])));
        if (d.x.length < 3) continue;
        const yHead = head[yc] || "";
        const title = (titles[xc] || titles[yc] || "").trim();
        const many = xCols.length > 1 || end - xc > 2;
        out.push({ fmt: "xy", kind: guessKind(yHead + " " + title + " " + base, d.y), x: d.x, y: d.y,
                   name: title || (many ? base + " (" + (yHead || "column " + yc) + ")" : base) });
      }
    });
    if (!out.length) throw new Error("no spectra found");
    return out;
  }
  function guessKind(text, y) {
    if (/\babs|absorb|uv-?vis|\bOD\b/i.test(text)) return "abs";
    if (/excit|\bexc\b/i.test(text)) return "ex";
    if (/emiss|fluor|lumin|\bem\b|\bPL\b|intensity|counts|cps/i.test(text)) return "em";
    const v = y.filter(Number.isFinite);
    return v.length && Math.max(...v) < 4 && Math.min(...v) > -0.5 ? "abs" : "em";
  }

  async function parseFile(file) {
    const text = await file.text();
    const lines = text.replace(/^﻿/, "").split(/\r\n|\r|\n/);
    const base = file.name.replace(/\.[^.]*$/, "") || file.name;
    const head = lines.slice(0, 3).join(" ");
    let found;
    if (/Luminescence Spectra/i.test(head)) found = parseLuminescence(lines);
    else if (/Excitation Spectra/i.test(head)) found = parseExcitation(lines);
    else found = parseXY(text, base);
    found.forEach(f => { if (!f.name) f.name = base; });
    return found;
  }

  // ------------------------------------------------------------------ the data of a spectrum (as measured), ascending wavelength
  function joined(s) {
    const [a, b] = s.dets;
    const at = s.join !== null && Number.isFinite(s.join) ? s.join : a.x[a.x.length - 1];
    const x = [], y = [];
    a.x.forEach((v, i) => { if (v <= at) { x.push(v); y.push(a.y[i]); } });
    b.x.forEach((v, i) => { if (v > at) { x.push(v); y.push(b.y[i]); } });
    return { x, y };
  }
  function trapz(x, y) {
    let a = 0;
    for (let i = 1; i < x.length; i++) a += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
    return a;
  }
  function excitationData(s) {
    const e = s.ex;
    const m = /^(min|full)(\d+)$/.exec(e.source) || ["", "min", "0"];
    const k = Number(m[2]);
    let y;
    if (m[1] === "min" && e.minimal[k]) y = e.minimal[k].y;
    else {
      const f = e.full[k] || e.full[0];
      const lo = Number.isFinite(e.lo) ? e.lo : -Infinity, hi = Number.isFinite(e.hi) ? e.hi : Infinity;
      const idx = f.em.map((w, i) => i).filter(i => f.em[i] >= lo && f.em[i] <= hi);
      y = e.exWl.map((_, j) => {
        if (idx.length === 1) return f.rows[idx[0]][j];
        return trapz(idx.map(i => f.em[i]), idx.map(i => f.rows[i][j]));
      });
    }
    return sortedPairs(e.exWl, y);
  }
  function dataOf(s) {
    if (s.fmt === "lum") {
      if (s.det === "join" && s.dets.length > 1) return joined(s);
      return s.dets[Math.min(s.dets.length - 1, Number(s.det) - 1)] || s.dets[0];
    }
    if (s.fmt === "exc") return excitationData(s);
    return { x: s.x, y: s.y };
  }
  function interp(x, y, at) {
    if (!x.length || at < x[0] || at > x[x.length - 1]) return NaN;
    let i = 1;
    while (i < x.length && x[i] < at) i++;
    if (i >= x.length) return y[x.length - 1];
    const t = (at - x[i - 1]) / ((x[i] - x[i - 1]) || 1);
    return y[i - 1] + t * (y[i] - y[i - 1]);
  }

  // ------------------------------------------------------------------ normalization and plotting
  function plotRange() { return [num(minInput), num(maxInput)]; }
  function normFactor(d) {
    const mode = normSelect.value;
    if (mode === "none") return { f: 1 };
    const [pLo, pHi] = plotRange();
    const lo = num(normLo) !== null ? num(normLo) : pLo, hi = num(normHi) !== null ? num(normHi) : pHi;
    const inside = d.x.map((v, i) => i).filter(i => (lo === null || d.x[i] >= lo) && (hi === null || d.x[i] <= hi) && Number.isFinite(d.y[i]));
    if (!inside.length) return { f: NaN, why: "no points within the normalization range" };
    let ref;
    if (mode === "max") ref = Math.max(...inside.map(i => d.y[i]));
    else if (mode === "area") ref = trapz(inside.map(i => d.x[i]), inside.map(i => d.y[i]));
    else {
      const at = num(normAt);
      if (at === null) return { f: NaN, why: "enter the wavelength to normalize at" };
      ref = interp(d.x, d.y, at);
      if (!Number.isFinite(ref)) return { f: NaN, why: "the normalization wavelength is outside this spectrum" };
    }
    if (!Number.isFinite(ref) || ref === 0) return { f: NaN, why: "the reference value is zero" };
    return { f: 1 / ref };
  }
  function plotted(s) {
    const d = dataOf(s);
    const [lo, hi] = plotRange();
    const { f, why } = normFactor(d);
    const xs = [], ys = [];
    d.x.forEach((v, i) => {
      if ((lo !== null && v < lo) || (hi !== null && v > hi)) return;
      xs.push(v); ys.push(Number.isFinite(f) ? d.y[i] * f : null);
    });
    return { xs, ys, why: Number.isFinite(f) ? "" : why };
  }

  const legendChars = () => Math.max(14, Math.min(34, Math.round((plot.clientWidth || 900) * 0.2 / 7)));
  function wrapLegend(html, max) {
    // break long legend names after spaces or _ - . (tags are rare in names; kept simple)
    if (html.replace(/<[^>]*>/g, "").length <= max) return html;
    const words = html.split(/(?<=[ _\-.])/);
    const lines = [""];
    words.forEach(w => { if ((lines[lines.length - 1] + w).replace(/<[^>]*>/g, "").length > max && lines[lines.length - 1]) lines.push(""); lines[lines.length - 1] += w; });
    return lines.join("<br>");
  }

  // automatic y-axis title for the kinds of spectra on an axis
  function axisTitle(kinds, normed) {
    const names = [];
    if (kinds.has("abs")) names.push(normed ? "absorbance" : "Absorbance");
    if (kinds.has("ex")) names.push("excitation");
    if (kinds.has("em")) names.push("emission");
    if (kinds.has("other")) names.push("intensity");
    let t = names.join(", ");
    t = t.charAt(0).toUpperCase() + t.slice(1);
    if (normed) return "Normalized " + t.toLowerCase();
    return kinds.size === 1 && kinds.has("abs") ? t : t + " (a.u.)";
  }
  // which spectra go on the left (or upper) axis in a split or stacked plot: the y-axes setting "left" chooses absorption,
  // excitation or both; emission is always on the right (lower), with the kinds the left axis does not take
  function onLeft(s, shown) {
    if (s.kind === "em") return false;
    let left = leftSelect.value;
    if (left === "auto") left = shown.some(q => q.kind === "abs") ? "abs" : "ex";
    if (left === "both") return true;
    if (left === "abs") return s.kind === "abs";
    return s.kind === "ex" || s.kind === "other";
  }

  function draw() {
    const normed = normSelect.value !== "none";
    normAtLabel.style.display = normSelect.value === "at" ? "" : "none";
    const shown = spectra.filter(s => s.visible);
    if (!shown.length) {
      try { Plotly.purge(plot); } catch (e) { /* nothing drawn */ }
      status.textContent = spectra.length ? "Select at least one spectrum to plot." : "Ready. Choose a file.";
      return;
    }
    const others = shown.filter(s => onLeft(s, shown)), emis = shown.filter(s => !onLeft(s, shown));
    const mode = axesSelect.value;
    const split = mode !== "one" && emis.length && others.length;
    const stack = split && mode === "stack";
    const problems = [];
    const traces = shown.map(s => {
      const p = plotted(s);
      if (p.why) problems.push((s.label || s.name) + ": " + p.why);
      const lower = split && !onLeft(s, shown);
      const t = { x: p.xs, y: p.ys, mode: "lines", connectgaps: false,
                  name: wrapLegend(s.label.trim() ? texToHtml(s.label) : escapeHtml(s.name), legendChars()),
                  line: { color: s.color, width: s.width || 2.5, dash: s.dash || "solid" },
                  hovertemplate: "%{x:.1f} nm<br>%{y:.4g}<extra>" + escapeHtml(KINDS[s.kind]) + "</extra>" };
      if (stack) { t.xaxis = lower ? "x" : "x2"; t.yaxis = lower ? "y2" : "y"; }
      else if (split) t.yaxis = lower ? "y2" : "y";
      return t;
    });
    status.textContent = problems.length ? "Not normalized: " + problems.join("; ") + "." : "";

    const autoLeft = axisTitle(new Set((split ? others : shown).map(s => s.kind)), normed);
    const autoRight = axisTitle(new Set(emis.map(s => s.kind)), normed);
    const tl = titleLeft.value.trim() ? texToHtml(titleLeft.value) : autoLeft;
    const tr = titleRight.value.trim() ? texToHtml(titleRight.value) : autoRight;
    const axisStyle = { showline: true, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
    // an axis takes the color of its spectrum when it carries only one
    const colorOf = group => (axisColor.checked && split && group.length === 1 ? group[0].color : "#222");
    const [lo, hi] = plotRange();
    const xRange = lo !== null || hi !== null ? [lo !== null ? lo : Math.min(...shown.flatMap(s => dataOf(s).x)), hi !== null ? hi : Math.max(...shown.flatMap(s => dataOf(s).x))] : undefined;
    const xaxis = Object.assign({ title: { text: "Wavelength / nm", font: { size: 16 } }, range: xRange, autorange: !xRange, mirror: true }, axisStyle);
    const layout = { margin: { l: 80, r: split && !stack ? 80 : 20, t: 30, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: true,
                     legend: { x: split && !stack ? 1.1 : 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)" }, hovermode: "closest" };
    const cl = colorOf(others), cr = colorOf(emis);
    if (stack) {
      layout.xaxis = Object.assign(xaxis, { anchor: "y2" });
      layout.xaxis2 = Object.assign({}, axisStyle, { matches: "x", anchor: "y", showticklabels: false, mirror: true });
      layout.yaxis = Object.assign({ title: { text: tl, font: { size: 15, color: cl } }, domain: [0.54, 1], mirror: true }, axisStyle, { tickfont: { size: 14, color: cl } });
      layout.yaxis2 = Object.assign({ title: { text: tr, font: { size: 15, color: cr } }, domain: [0, 0.46], mirror: true }, axisStyle, { tickfont: { size: 14, color: cr } });
    } else if (split) {
      layout.xaxis = xaxis;
      layout.yaxis = Object.assign({ title: { text: tl, font: { size: 16, color: cl } } }, axisStyle, { tickfont: { size: 14, color: cl } });
      layout.yaxis2 = Object.assign({ title: { text: tr, font: { size: 16, color: cr } }, overlaying: "y", side: "right" }, axisStyle, { tickfont: { size: 14, color: cr } });
    } else {
      layout.xaxis = xaxis;
      layout.yaxis = Object.assign({ title: { text: tl, font: { size: 16 } }, mirror: true }, axisStyle);
    }
    if (normed) [layout.yaxis, layout.yaxis2].forEach(a => { if (a) a.rangemode = "tozero"; });
    // the Stern–Volmer integration window, on the emission axis
    const a = num(intLo), b = num(intHi);
    if (showWindow.checked && emis.length && a !== null && b !== null) {
      layout.shapes = [{ type: "rect", xref: "x", yref: stack ? "y2 domain" : "paper", x0: Math.min(a, b), x1: Math.max(a, b), y0: 0, y1: 1,
                         fillcolor: "rgba(31,95,168,0.08)", line: { width: 0 }, layer: "below" }];
    }
    window.FigureExport.react(plot, traces, layout, { responsive: true, displaylogo: false });
  }

  // ------------------------------------------------------------------ [Q] and series from file names
  const TOKEN = /(\d+(?:\.\d+)?)\s*(equiv|eq|mM|uM|µM|μM|nM|M)(?![a-z])([A-Za-z][A-Za-z0-9]*)?/g;
  function tokens(name) {
    const out = [];
    let m;
    TOKEN.lastIndex = 0;
    while ((m = TOKEN.exec(name)) !== null) out.push({ value: Number(m[1]), unit: m[2], label: m[3] || "", key: m[2] + (m[3] || ""), at: m.index, text: m[0] });
    return out;
  }
  function readNames(force) {
    const ems = spectra.filter(s => s.kind === "em");
    if (!ems.length) return;
    const wanted = qName.value.trim().toLowerCase();
    const values = {};
    ems.forEach(s => tokens(s.name).forEach(t => { (values[t.key] = values[t.key] || new Set()).add(t.value); }));
    let key = null;
    if (wanted) key = Object.keys(values).find(k => k.toLowerCase().endsWith(wanted) || k.toLowerCase() === wanted) || null;
    if (!key) {
      let best = 0;
      Object.entries(values).forEach(([k, v]) => { if (v.size > best) { best = v.size; key = k; } });
    }
    if (!key) return;
    let unit = null;
    ems.forEach(s => {
      if (!force && !s.qAuto) return;
      const t = tokens(s.name).find(q => q.key === key);
      if (!t) return;
      s.conc = String(t.value);
      s.series = (s.name.slice(0, t.at) + "…" + s.name.slice(t.at + t.text.length)).replace(/^[-_\s]+|[-_\s]+$/g, "") || "series 1";
      s.qAuto = true;
      unit = unit || t.unit;
    });
    if (unit && (force || !qUnit.value.trim())) qUnit.placeholder = unit;
    if (!qName.value.trim()) qName.placeholder = (values[key] && key.replace(/^(equiv|eq|mM|uM|µM|μM|nM|M)/, "")) || "automatic";
  }

  // ------------------------------------------------------------------ Stern–Volmer
  function integral(s, lo, hi) {
    const d = dataOf(s);
    const idx = d.x.map((v, i) => i).filter(i => d.x[i] >= lo && d.x[i] <= hi && Number.isFinite(d.y[i]));
    if (idx.length < 2) return NaN;
    const x = idx.map(i => d.x[i]), y = idx.map(i => d.y[i]);
    let area = trapz(x, y);
    if (intBase.checked) {
      const ya = interp(d.x, d.y, lo), yb = interp(d.x, d.y, hi);
      const a = Number.isFinite(ya) ? ya : y[0], b = Number.isFinite(yb) ? yb : y[y.length - 1];
      const line = v => a + (b - a) * (v - lo) / ((hi - lo) || 1);
      area -= trapz(x, x.map(line));
    }
    return area;
  }
  function fitSV(q, r, free) {
    const n = q.length;
    if (free) {
      if (n < 3) return null;
      const mq = q.reduce((a, b) => a + b, 0) / n, mr = r.reduce((a, b) => a + b, 0) / n;
      const sqq = q.reduce((a, v) => a + (v - mq) ** 2, 0), sqr = q.reduce((a, v, i) => a + (v - mq) * (r[i] - mr), 0);
      if (!(sqq > 0)) return null;
      const K = sqr / sqq, a0 = mr - K * mq;
      const res = r.map((v, i) => v - a0 - K * q[i]);
      const ss = res.reduce((a, v) => a + v * v, 0), st = r.reduce((a, v) => a + (v - mr) ** 2, 0);
      const s2 = ss / (n - 2);
      return { K, a: a0, sK: Math.sqrt(s2 / sqq), sa: Math.sqrt(s2 * (1 / n + mq * mq / sqq)), r2: st > 0 ? 1 - ss / st : NaN };
    }
    if (n < 2) return null;
    const sqq = q.reduce((a, v) => a + v * v, 0);
    if (!(sqq > 0)) return null;
    const K = q.reduce((a, v, i) => a + v * (r[i] - 1), 0) / sqq;
    const res = r.map((v, i) => v - 1 - K * q[i]);
    const ss = res.reduce((a, v) => a + v * v, 0);
    const mr = r.reduce((a, b) => a + b, 0) / n, st = r.reduce((a, v) => a + (v - mr) ** 2, 0);
    return { K, a: 1, sK: n > 1 ? Math.sqrt(ss / (n - 1) / sqq) : NaN, sa: 0, r2: st > 0 ? 1 - ss / st : NaN };
  }

  function sternVolmer() {
    const lo0 = num(intLo), hi0 = num(intHi);
    const ems = spectra.filter(s => s.kind === "em" && s.useSV);
    lastSV = null;
    if (!ems.length) { svTable.replaceChildren(); svStatus.textContent = spectra.length ? "No emission spectra to analyze." : ""; try { Plotly.purge(svPlot); } catch (e) { /* none */ } return; }
    if (lo0 === null || hi0 === null) { svStatus.textContent = "Set the integration window (from and to)."; return; }
    const lo = Math.min(lo0, hi0), hi = Math.max(lo0, hi0);
    const scale = num(qScale) !== null ? num(qScale) : 1;
    const unit = qUnit.value.trim() || qUnit.placeholder || "";
    const groups = new Map();
    const skipped = [];
    ems.forEach(s => {
      const q = toNumber(String(s.conc).trim());
      if (!Number.isFinite(q)) { skipped.push(s.label || s.name); return; }
      const key = s.series.trim() || "series 1";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push({ s, q: q * scale, F: integral(s, lo, hi) });
    });
    const results = [], rows = [], notes = [];
    let colorIndex = 0;
    groups.forEach((pts, key) => {
      if (!seriesColor[key]) seriesColor[key] = COLORS[(Object.keys(seriesColor).length) % COLORS.length];
      colorIndex++;
      const zeros = pts.filter(p => p.q === 0 && Number.isFinite(p.F));
      const F0 = zeros.length ? zeros.reduce((a, p) => a + p.F, 0) / zeros.length : NaN;
      if (!zeros.length) notes.push(key + ": no spectrum with [Q] = 0, so F₀ is unknown");
      pts.sort((a, b) => a.q - b.q);
      pts.forEach(p => { p.ratio = F0 / p.F; rows.push({ key, p }); });
      const good = pts.filter(p => Number.isFinite(p.ratio));
      const fit = Number.isFinite(F0) ? fitSV(good.map(p => p.q), good.map(p => p.ratio), freeInt.checked) : null;
      if (Number.isFinite(F0) && !fit) notes.push(key + ": too few concentrations to fit");
      results.push({ key, pts: good, F0, fit });
    });
    if (skipped.length) notes.push("no [Q] for " + skipped.join(", ") + " (left out)");
    lastSV = { results, rows, lo, hi, unit, scale };
    renderSV(lastSV, notes);
  }

  function renderSV(sv, notes) {
    const unit = sv.unit;
    const tau = num(tauInput);
    const KUnit = unit ? (unit === "equiv" || unit === "eq" ? "equiv⁻¹" : unit + "⁻¹") : "";
    const table = document.createElement("table");
    table.className = "ep-table";
    table.innerHTML = "<thead><tr><th>Series</th><th>Color</th><th>Points</th><th>F₀ (integral)</th><th>K<sub>SV</sub>" + (KUnit ? " / " + escapeHtml(KUnit) : "") + "</th><th>Intercept</th><th>R²</th>" + (tau ? "<th>k<sub>q</sub> / " + escapeHtml(unit ? unit + "⁻¹ s⁻¹" : "s⁻¹") + "</th>" : "") + "</tr></thead>";
    const body = document.createElement("tbody");
    sv.results.forEach(r => {
      const tr = document.createElement("tr");
      const f = r.fit;
      const cells = [escapeHtml(r.key), "", String(r.pts.length), fmt(r.F0, 5),
                     f ? fmt(f.K, 4) + " ± " + fmt(f.sK, 2) : "n/a",
                     f ? (freeInt.checked ? fmt(f.a, 4) + " ± " + fmt(f.sa, 2) : "1 (fixed)") : "n/a",
                     f ? fmt(f.r2, 4) : "n/a"];
      if (tau) cells.push(f ? fmt(f.K / (tau * 1e-9), 3) : "n/a");
      cells.forEach((c, i) => {
        const td = document.createElement("td");
        if (i === 1) td.append(window.FigureExport.colorInput(seriesColor[r.key], c2 => { seriesColor[r.key] = c2; drawSV(sv); }, "", "Color of " + r.key));
        else td.innerHTML = c;
        tr.append(td);
      });
      body.append(tr);
    });
    table.append(body);
    const details = document.createElement("details");
    details.innerHTML = "<summary>Integrals of each spectrum (" + fmt(sv.lo, 5) + "–" + fmt(sv.hi, 5) + " nm)</summary>";
    const t2 = document.createElement("table");
    t2.className = "ep-table";
    t2.innerHTML = "<thead><tr><th>Series</th><th>Spectrum</th><th>[Q]" + (unit ? " / " + escapeHtml(unit) : "") + "</th><th>Integral F</th><th>F₀/F</th></tr></thead>";
    const b2 = document.createElement("tbody");
    sv.rows.forEach(({ key, p }) => {
      const tr = document.createElement("tr");
      [key, p.s.label || p.s.name, fmt(p.q, 5), fmt(p.F, 6), fmt(p.ratio, 5)].forEach(c => { const td = document.createElement("td"); td.textContent = c; tr.append(td); });
      b2.append(tr);
    });
    t2.append(b2);
    details.append(t2);
    svTable.replaceChildren(table, details);
    svStatus.textContent = notes.length ? notes.join("; ") + "." : "";
    drawSV(sv);
  }

  function drawSV(sv) {
    const traces = [];
    sv.results.forEach(r => {
      if (!r.pts.length) return;
      const color = seriesColor[r.key];
      traces.push({ x: r.pts.map(p => p.q), y: r.pts.map(p => p.ratio), mode: "markers", name: escapeHtml(r.key),
                    marker: { color, size: 10, line: { color: "#222", width: 0.5 } }, legendgroup: r.key,
                    hovertemplate: "[Q] %{x:.4g}<br>F₀/F %{y:.4g}<extra>" + escapeHtml(r.key) + "</extra>" });
      if (r.fit) {
        const qmax = Math.max(...r.pts.map(p => p.q));
        traces.push({ x: [0, qmax], y: [r.fit.a, r.fit.a + r.fit.K * qmax], mode: "lines", line: { color, width: 2 }, legendgroup: r.key,
                      name: "K<sub>SV</sub> = " + fmt(r.fit.K, 3) + (r.fit.r2 === r.fit.r2 ? ", R² = " + fmt(r.fit.r2, 3) : ""), hoverinfo: "skip" });
      }
    });
    if (!traces.length) { try { Plotly.purge(svPlot); } catch (e) { /* none */ } return; }
    const axisStyle = { showline: true, mirror: true, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
    const layout = {
      xaxis: Object.assign({ title: { text: "[Q]" + (sv.unit ? " / " + escapeHtml(sv.unit) : ""), font: { size: 16 } }, rangemode: "tozero" }, axisStyle),
      yaxis: Object.assign({ title: { text: "F<sub>0</sub>/F", font: { size: 16 } } }, axisStyle),
      margin: { l: 80, r: 20, t: 30, b: 70 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: true,
      legend: { x: 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)" }, hovermode: "closest",
    };
    window.FigureExport.react(svPlot, traces, layout, { responsive: true, displaylogo: false });
  }

  function autoWindow() {
    // the band of the first emission spectrum without quencher (or the first one): where it is above 5 % of its
    // maximum within the plotted range, measured from its minimum
    const ems = spectra.filter(s => s.kind === "em");
    if (!ems.length) return false;
    const s = ems.find(e => toNumber(String(e.conc)) === 0) || ems[0];
    const d = dataOf(s);
    const [lo, hi] = plotRange();
    const idx = d.x.map((v, i) => i).filter(i => (lo === null || d.x[i] >= lo) && (hi === null || d.x[i] <= hi));
    if (idx.length < 3) return false;
    // skip scattered excitation light: start above the excitation wavelength + 10 nm when it is known
    const start = s.excitation ? s.excitation + 10 : -Infinity;
    const use = idx.filter(i => d.x[i] >= start);
    const ys = use.map(i => d.y[i]);
    const top = Math.max(...ys), bottom = Math.min(...ys);
    const peak = use[ys.indexOf(top)];
    const cut = bottom + 0.05 * (top - bottom);
    let a = peak, b = peak;
    while (a > use[0] && d.y[a - 1] > cut) a--;
    while (b < use[use.length - 1] && d.y[b + 1] > cut) b++;
    intLo.value = String(Math.floor(d.x[a])); intHi.value = String(Math.ceil(d.x[b]));
    return true;
  }

  // ------------------------------------------------------------------ the list of spectra
  function rangeText(s) {
    const d = dataOf(s);
    return d.x.length + " points, " + d.x[0].toFixed(0) + "–" + d.x[d.x.length - 1].toFixed(0) + " nm";
  }
  function el(tag, props, ...kids) { const e = document.createElement(tag); Object.assign(e, props || {}); kids.forEach(k => e.append(k)); return e; }
  function labelled(text, input) { const l = el("label"); l.append(text, input); return l; }
  function selectOf(options, value, onChange, aria) {
    const s = el("select");
    options.forEach(([v, t]) => { const o = el("option", { value: v, textContent: t }); if (String(v) === String(value)) o.selected = true; s.append(o); });
    if (aria) s.setAttribute("aria-label", aria);
    s.addEventListener("change", () => onChange(s.value));
    return s;
  }
  function textInput(value, size, onInput, aria, placeholder) {
    const i = el("input", { type: "text", size, value: value || "" });
    if (placeholder) i.placeholder = placeholder;
    if (aria) i.setAttribute("aria-label", aria);
    i.addEventListener("input", () => onInput(i.value));
    return i;
  }

  function renderList() {
    list.replaceChildren();
    if (spectra.length > 1) {
      const bar = el("p");
      [["Show all", true], ["Hide all", false]].forEach(([t, v]) => {
        const b = el("button", { type: "button", textContent: t, className: "ep-small" });
        b.addEventListener("click", () => { spectra.forEach(s => { s.visible = v; }); renderList(); draw(); });
        bar.append(b, " ");
      });
      list.append(bar);
    }
    spectra.forEach(s => {
      const row = el("div");
      row.style.cssText = "margin:.5rem 0; padding:.4rem .6rem; background:#fbfbfb; border-left:3px solid " + s.color;
      const show = el("input", { type: "checkbox", checked: s.visible });
      show.addEventListener("change", () => { s.visible = show.checked; draw(); });
      const title = el("strong", { textContent: " " + s.name });
      title.style.color = s.color;
      const info = el("span", { className: "note", textContent: " (" + rangeText(s) + (s.excitation ? ", excited at " + s.excitation + " nm" : "") + ")" });
      const remove = el("button", { type: "button", textContent: "Remove", className: "ep-small" });
      remove.style.marginLeft = ".6rem";
      remove.addEventListener("click", () => { spectra.splice(spectra.indexOf(s), 1); renderList(); update(); });
      row.append(el("label", {}, show, title), info, remove, el("br"));

      row.append(labelled("Legend ", textInput(s.label, 22, v => { s.label = v; draw(); sternVolmerSoon(); }, "Legend name of " + s.name, s.name)), " ");
      row.append(window.FigureExport.colorInput(s.color, c => { s.color = c; row.style.borderLeftColor = c; title.style.color = c; draw(); }, "Color ", "Color of " + s.name));
      row.append(window.FigureExport.sizeInput(s.width || 2.5, v => { s.width = v; draw(); }, "Width ", "Line width of " + s.name));
      row.append(labelled(" Line ", selectOf([["solid", "solid"], ["dash", "dashed"], ["dot", "dotted"], ["dashdot", "dash-dot"]], s.dash || "solid", v => { s.dash = v; draw(); }, "Line style of " + s.name)));
      row.append(labelled(" Type ", selectOf(Object.entries(KINDS), s.kind, v => { s.kind = v; if (v === "em") readNames(false); renderList(); update(); }, "Type of " + s.name)));

      if (s.fmt === "lum" && s.dets.length > 1) {
        const p = el("div");
        const joinAt = el("input", { type: "number", step: "any", value: s.join !== null ? s.join : "" });
        joinAt.style.width = "5.5rem";
        joinAt.placeholder = String(Math.round(s.dets[0].x[s.dets[0].x.length - 1]));
        joinAt.setAttribute("aria-label", "Join wavelength");
        joinAt.addEventListener("input", () => { const v = parseFloat(joinAt.value); s.join = Number.isFinite(v) ? v : null; update(); });
        const range = d => " (" + d.x[0].toFixed(0) + "–" + d.x[d.x.length - 1].toFixed(0) + " nm)";
        p.append(labelled("Spectrometer ", selectOf([["1", "1" + range(s.dets[0])], ["2", "2" + range(s.dets[1])], ["join", "both, joined"]], s.det, v => { s.det = v; renderList(); update(); }, "Spectrometer of " + s.name)));
        if (s.det === "join") p.append(labelled(" at ", joinAt), " nm (spectrometer 1 below, 2 above)");
        row.append(p);
      }
      if (s.fmt === "exc") {
        const e = s.ex;
        const p = el("div");
        const opts = e.minimal.map((m, k) => ["min" + k, "the instrument's spectrum: spectrometer " + (k + 1) + ", emission at " + m.mon + " nm"])
          .concat(e.full.map((f, k) => ["full" + k, "from the full data, spectrometer " + (k + 1) + ": emission integrated over a window"]));
        p.append(labelled("Excitation spectrum ", selectOf(opts, e.source, v => { e.source = v; renderList(); update(); }, "Excitation spectrum source of " + s.name)));
        if (/^full/.test(e.source)) {
          const lo = el("input", { type: "number", step: "any", value: e.lo !== null ? e.lo : "" }), hi = el("input", { type: "number", step: "any", value: e.hi !== null ? e.hi : "" });
          [lo, hi].forEach(i => { i.style.width = "5.5rem"; i.addEventListener("input", () => { const a = parseFloat(lo.value), b = parseFloat(hi.value); e.lo = Number.isFinite(a) ? a : null; e.hi = Number.isFinite(b) ? b : null; update(); }); });
          lo.setAttribute("aria-label", "Emission window from"); hi.setAttribute("aria-label", "Emission window to");
          p.append(" ", labelled("from ", lo), " ", labelled("to ", hi), " nm");
        }
        row.append(p);
      }
      if (s.kind === "em") {
        const p = el("div");
        const use = el("input", { type: "checkbox", checked: s.useSV });
        use.addEventListener("change", () => { s.useSV = use.checked; sternVolmer(); });
        p.append(labelled("[Q] ", textInput(s.conc, 7, v => { s.conc = v; s.qAuto = false; sternVolmerSoon(); }, "Quencher concentration of " + s.name)), " ",
                 labelled("series ", textInput(s.series, 24, v => { s.series = v; s.qAuto = false; sternVolmerSoon(); }, "Stern–Volmer series of " + s.name)), " ",
                 el("label", {}, use, " use in Stern–Volmer"));
        row.append(p);
      }
      list.append(row);
    });
  }

  let svTimer = null;
  function sternVolmerSoon() { clearTimeout(svTimer); svTimer = setTimeout(sternVolmer, 250); }
  function update() { draw(); sternVolmer(); }

  fileInput.addEventListener("change", async () => {
    const problems = [];
    for (const file of Array.from(fileInput.files)) {
      try {
        const found = await parseFile(file);
        found.forEach(f => spectra.push(Object.assign({ id: nextId++, file: file.name, label: "", visible: true, width: 2.5, dash: "solid",
                                                         color: COLORS[nextColor++ % COLORS.length], conc: "", series: "", qAuto: true, useSV: true }, f)));
      } catch (error) {
        problems.push(file.name + ": " + error.message + ".");
      }
    }
    fileInput.value = "";
    readNames(false);
    if (num(intLo) === null && num(intHi) === null) autoWindow();
    renderList();
    update();
    if (problems.length) status.textContent = problems.join(" ");
  });
  [minInput, maxInput, normAt, normLo, normHi, titleLeft, titleRight].forEach(e => e.addEventListener("input", draw));
  [normSelect, axesSelect, axisColor, showWindow, leftSelect].forEach(e => e.addEventListener("change", draw));
  [intLo, intHi].forEach(e => e.addEventListener("input", () => { draw(); sternVolmerSoon(); }));
  [qScale, qUnit, tauInput].forEach(e => e.addEventListener("input", sternVolmerSoon));
  [intBase, freeInt].forEach(e => e.addEventListener("change", sternVolmer));
  $("fl-int-auto").addEventListener("click", () => { if (autoWindow()) update(); else svStatus.textContent = "Load an emission spectrum first."; });
  $("fl-qread").addEventListener("click", () => { readNames(true); renderList(); sternVolmer(); });

  // ------------------------------------------------------------------ reset
  const root = $("fl");
  root.addEventListener("tool-reset", () => {
    spectra.length = 0; nextColor = 0; lastSV = null;
    Object.keys(seriesColor).forEach(k => delete seriesColor[k]);
    root.querySelectorAll("input, select, textarea").forEach(e => {
      if (e === fileInput) { e.value = ""; return; }
      if (e.type === "checkbox" || e.type === "radio") e.checked = e.defaultChecked;
      else if (e.tagName === "SELECT") { const i = Array.from(e.options).findIndex(o => o.defaultSelected); e.selectedIndex = i >= 0 ? i : 0; }
      else e.value = e.defaultValue;
    });
    qUnit.placeholder = "equiv"; qName.placeholder = "automatic";
    renderList(); svTable.replaceChildren(); svStatus.textContent = "";
    [plot, svPlot].forEach(p => { try { Plotly.purge(p); } catch (e) { /* none */ } });
    status.textContent = "Ready. Choose a file.";
  });

  // ------------------------------------------------------------------ saving
  const quote = t => '"' + String(t).replace(/"/g, '""') + '"';
  async function save(target, format, name) {
    if (!target.data || !target.data.length) { status.textContent = "Nothing to save yet."; return; }
    try { await window.FigureExport.savePlot(target, format, name, 4 / 6); }
    catch (error) { status.textContent = "Could not save the image: " + error.message; }
  }
  $("fl-png").addEventListener("click", () => save(plot, "png", "fluorescence-spectra"));
  $("fl-svg").addEventListener("click", () => save(plot, "svg", "fluorescence-spectra"));
  $("fl-sv-png").addEventListener("click", () => save(svPlot, "png", "stern-volmer"));
  $("fl-sv-svg").addEventListener("click", () => save(svPlot, "svg", "stern-volmer"));
  $("fl-csv").addEventListener("click", () => {
    const shown = spectra.filter(s => s.visible).map(s => ({ s, d: plotted(s) }));
    if (!shown.length) { status.textContent = "Nothing to save yet."; return; }
    const what = normSelect.value === "none" ? "intensity" : "normalized intensity";
    const rows = [shown.map(({ s }) => quote(s.label.trim() || s.name) + "," + quote(KINDS[s.kind])).join(","),
                  shown.map(() => "wavelength (nm)," + what).join(",")];
    const n = Math.max(...shown.map(({ d }) => d.xs.length));
    for (let i = 0; i < n; i++) rows.push(shown.map(({ d }) => (i < d.xs.length ? d.xs[i] + "," + (d.ys[i] === null ? "" : d.ys[i]) : ",")).join(","));
    window.FigureExport.download(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }), "fluorescence-spectra.csv");
  });
  $("fl-sv-csv").addEventListener("click", () => {
    if (!lastSV || !lastSV.rows.length) { svStatus.textContent = "Nothing to save yet."; return; }
    const u = lastSV.unit ? " (" + lastSV.unit + ")" : "";
    const lines = ["# Stern-Volmer: emission integrated from " + lastSV.lo + " to " + lastSV.hi + " nm" + (intBase.checked ? ", straight baseline subtracted" : "") +
                   "; [Q] scaled by " + lastSV.scale + "; fit F0/F = " + (freeInt.checked ? "a" : "1") + " + KSV [Q]",
                   "series,spectrum,[Q]" + u + ",integral F,F0/F"];
    lastSV.rows.forEach(({ key, p }) => lines.push([quote(key), quote(p.s.label || p.s.name), p.q, p.F, p.ratio].join(",")));
    lines.push("", "series,F0,KSV" + (lastSV.unit ? " (1/" + lastSV.unit + ")" : "") + ",KSV std error,intercept,intercept std error,R2");
    lastSV.results.forEach(r => lines.push([quote(r.key), r.F0, r.fit ? r.fit.K : "", r.fit ? r.fit.sK : "", r.fit ? r.fit.a : "", r.fit ? r.fit.sa : "", r.fit ? r.fit.r2 : ""].join(",")));
    window.FigureExport.download(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }), "stern-volmer.csv");
  });

  window.__flParse = { parseLuminescence, parseExcitation, parseXY, tokens, fitSV };
  if (typeof Plotly === "undefined") status.textContent = "The Plotly library did not load. Check your internet connection and the browser console (F12).";
})();
