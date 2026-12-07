(function () {
  const fileInput = document.getElementById("ir-files");
  const list = document.getElementById("ir-list");
  const status = document.getElementById("ir-status");
  const plot = document.getElementById("ir-plot");
  const minInput = document.getElementById("ir-min");
  const maxInput = document.getElementById("ir-max");
  const modeSelect = document.getElementById("ir-mode");
  const COLORS = ["#c4520a", "#1f5fa8", "#2a8a4a", "#8a3fa0", "#b08900", "#555555", "#d1336d", "#0c8a8a"];
  const KINDS = { A: "Absorbance", T: "Transmittance (0–1)", P: "Transmittance (%)", raw: "Other (not converted)" };
  const spectra = []; // { file, name, x, y, kind, kindAuto, label, visible, color }
  let nextColor = 0;
  let modeTouched = false;

  // ---- LaTeX-style legend names (same rules as the other plotters)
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
  const escapeHtml = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");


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
  // ---- Absorbance <-> transmittance
  function toAbsorbance(v, kind) {
    if (kind === "A") return v;
    const t = kind === "P" ? v / 100 : v;
    return t > 0 ? -Math.log10(t) : NaN;
  }
  function convert(v, from, to) {
    if (!Number.isFinite(v)) return NaN;
    if (from === "raw" || from === to) return v;
    if (from === "T" && to === "P") return v * 100;
    if (from === "P" && to === "T") return v / 100;
    const a = toAbsorbance(v, from);
    if (to === "A") return a;
    if (!Number.isFinite(a)) return NaN;
    return to === "T" ? Math.pow(10, -a) : 100 * Math.pow(10, -a);
  }

  // ---- Text files (.txt, .dpt, .csv, .dat): x column followed by one or more y columns
  const toNumber = cell => (/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(cell) ? Number(cell) : NaN);

  function guessKind(y, headerText) {
    if (/%\s*t\b|%\s*transmit|percent/i.test(headerText)) return "P";
    if (/transmi/i.test(headerText)) return "T";
    if (/absorb|\babs\b/i.test(headerText)) return "A";
    const v = y.filter(Number.isFinite).sort((a, b) => a - b);
    if (!v.length) return "A";
    const median = v[Math.floor(v.length / 2)], min = v[0], max = v[v.length - 1];
    if (max > 5 && min >= -1 && median > 20 && max < 200) return "P";
    if (median >= 0.5 && median <= 1.5 && min > -0.2) return "T";
    return "A";
  }

  function parseText(text, fileName) {
    const lines = text.replace(/^﻿/, "").split(/\r\n|\r|\n/);
    const header = [], rows = [];
    let started = false;
    for (const line of lines) {
      const t = line.trim();
      if (!t) { if (started) break; continue; }
      const nums = t.split(/[\s,;]+/).filter(c => c !== "").map(toNumber);
      if (nums.length >= 2 && Number.isFinite(nums[0]) && Number.isFinite(nums[1])) { rows.push(nums); started = true; }
      else if (!started) header.push(t);
      else break; // trailing metadata
    }
    if (rows.length < 2) throw new Error("no wavenumber and intensity columns found");
    const width = Math.max(...rows.map(r => r.length));
    const base = fileName.replace(/\.[^.]*$/, "");
    const out = [];
    for (let j = 1; j < width; j++) {
      const points = rows.filter(r => Number.isFinite(r[0]) && Number.isFinite(r[j])).map(r => [r[0], r[j]]);
      if (points.length < 2) continue;
      points.sort((a, b) => a[0] - b[0]);
      const y = points.map(p => p[1]);
      out.push({
        name: width > 2 ? base + " (column " + j + ")" : base,
        x: points.map(p => p[0]), y, kind: guessKind(y, header.join(" ")), visible: true,
      });
    }
    if (!out.length) throw new Error("no spectra found");
    return out;
  }

  // ---- Bruker OPUS binary files (block layout as documented in the brukeropus package)
  const Y_LABELS = { 1: "Spectrum", 4: "Absorbance", 5: "Transmittance", 6: "Kubelka-Munk", 10: "Raman", 11: "Emission", 12: "Reflectance",
                     14: "Power", 15: "log Reflectance", 16: "ATR", 17: "Photoacoustic", 18: "Transmittance", 19: "Absorbance" };
  const SPECTRAL = new Set([1, 4, 5, 6, 10, 11, 12, 14, 15, 16, 17, 18, 19]);

  function blockType(n) {
    n = n >>> 0;
    return [n & 3, (n >> 2) & 3, (n >> 4) & 63, (n >> 10) & 127, (n >> 17) & 3, (n >> 19) & 7];
  }
  function readString(dv, offset, length) {
    let s = "";
    for (let i = 0; i < length && offset + i < dv.byteLength; i++) {
      const c = dv.getUint8(offset + i);
      if (c === 0) break;
      s += String.fromCharCode(c);
    }
    return s;
  }
  function parseParams(dv, start, size) {
    const params = {};
    let loc = 0;
    while (loc + 8 <= size) {
      const key = readString(dv, start + loc, 3);
      if (key === "END") break;
      const dtype = dv.getInt16(start + loc + 4, true);
      const bytes = dv.getInt16(start + loc + 6, true) * 2;
      if (bytes < 0 || loc + 8 + bytes > size + 8) break;
      let val;
      if (dtype === 0) val = dv.getInt32(start + loc + 8, true);
      else if (dtype === 1) val = dv.getFloat64(start + loc + 8, true);
      else val = readString(dv, start + loc + 8, bytes);
      params[key.toLowerCase()] = val;
      loc += bytes + 8;
    }
    return params;
  }

  function isOpus(buffer) {
    if (buffer.byteLength < 24) return false;
    const b = new Uint8Array(buffer, 0, 4);
    return b[0] === 0x0a && b[1] === 0x0a && b[2] === 0xfe && b[3] === 0xfe;
  }

  function parseOpus(buffer, fileName) {
    const dv = new DataView(buffer);
    const dirStart = dv.getInt32(12, true), maxBlocks = dv.getInt32(16, true);
    const blocks = [];
    for (let i = 0; i < maxBlocks; i++) {
      const at = dirStart + 12 * i;
      if (at + 12 > buffer.byteLength) break;
      const typeInt = dv.getInt32(at, true), words = dv.getInt32(at + 4, true), start = dv.getInt32(at + 8, true);
      if (start <= 0) break;
      const size = Math.max(0, Math.min(words * 4, buffer.byteLength - start));
      blocks.push({ t: blockType(typeInt), size, start });
    }
    const isStatus = b => b.t[2] === 1;
    const isData = b => b.t[2] === 0 && b.t[3] !== 0 && b.t[3] !== 13 && b.t[5] !== 2 && b.t[5] !== 5;
    const statuses = blocks.filter(isStatus).map(b => Object.assign(b, { p: parseParams(dv, b.start, b.size) }));
    const dataBlocks = blocks.filter(isData);

    const values = (d, s) => {
      const compact = d.t[5] === 4;
      const dpf = s.p.dpf === 2 ? 2 : 1;
      const count = Math.floor(d.size / 4);
      const npt = s.p.npt;
      if (!(npt > 1) || count < npt) return null;
      const first = compact ? count - npt : 0;
      const csf = Number.isFinite(s.p.csf) ? s.p.csf : 1;
      const y = new Array(npt);
      for (let i = 0; i < npt; i++) {
        const at = d.start + 4 * (first + i);
        y[i] = csf * (dpf === 2 ? dv.getInt32(at, true) : dv.getFloat32(at, true));
      }
      return y;
    };
    const sameType = (d, s) => d.t[0] === s.t[0] && d.t[1] === s.t[1] && d.t[3] === s.t[3] && d.t[4] === s.t[4] && d.t[5] === s.t[5];
    const close = (a, b) => Math.abs(a - b) <= 1e-5 * Math.max(Math.abs(a), Math.abs(b), 1e-12);
    const valueMatch = (d, s) => {
      const y = values(d, s);
      if (!y) return false;
      let lo = Infinity, hi = -Infinity;
      for (const v of y) { if (v < lo) lo = v; if (v > hi) hi = v; }
      return !(Number.isFinite(s.p.mny) && Number.isFinite(s.p.mxy)) || (close(lo, s.p.mny) && close(hi, s.p.mxy));
    };

    // Pair every data block with its data-status block (same procedure as brukeropus)
    let pairs = [];
    let pending = dataBlocks.map(d => [d, statuses.filter(s => sameType(d, s))]);
    pairs = pending.filter(([, m]) => m.length === 1).map(([d, m]) => [d, m[0]]);
    pending = pending.filter(([, m]) => m.length > 1).map(([d, m]) => [d, m.filter(s => valueMatch(d, s))]);
    pairs = pairs.concat(pending.filter(([, m]) => m.length === 1).map(([d, m]) => [d, m[0]]));
    const used = new Set(pairs.map(([, s]) => s.start));
    pending = pending.filter(([, m]) => m.length > 1).map(([d, m]) => [d, m.filter(s => !used.has(s.start))]);
    pairs = pairs.concat(pending.filter(([, m]) => m.length === 1).map(([d, m]) => [d, m[0]]));
    pairs.sort((a, b) => a[0].start - b[0].start);

    const base = fileName.replace(/\.[^.]*$/, "") || fileName;
    const found = [];
    let skippedSeries = 0;
    blocks.filter(b => b.t[2] === 0 && b.t[5] === 2 && b.t[3] !== 0 && b.t[3] !== 13).forEach(() => { skippedSeries++; });

    pairs.forEach(([d, s]) => {
      const yType = d.t[3] % 32;
      if (!SPECTRAL.has(yType)) return; // interferograms, phase, etc.
      const dxu = String(s.p.dxu || "").toUpperCase();
      if (!["WN", "MI", "LGW"].includes(dxu)) return;
      const y = values(d, s);
      if (!y || !Number.isFinite(s.p.fxv) || !Number.isFinite(s.p.lxv)) return;
      const n = y.length;
      let x = Array.from({ length: n }, (_, i) => s.p.fxv + (s.p.lxv - s.p.fxv) * i / (n - 1));
      if (dxu === "MI") x = x.map(v => 10000 / v);
      else if (dxu === "LGW") x = x.map(v => Math.exp(v));
      const points = x.map((v, i) => [v, y[i]]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
      points.sort((a, b) => a[0] - b[0]);
      const ys = points.map(p => p[1]);

      let kind = "raw", label = Y_LABELS[yType] || "Spectrum";
      if (yType === 4 || yType === 19 || yType === 16) kind = "A";
      else if (yType === 5 || yType === 18) kind = Math.max(...ys.filter(Number.isFinite)) > 5 ? "P" : "T";
      if (yType === 1) label = d.t[1] === 2 ? "Reference single channel" : "Sample single channel";
      found.push({ name: base, label, x: points.map(p => p[0]), y: ys, kind, reference: d.t[1] === 2, raw: kind === "raw" });
    });
    if (!found.length) throw new Error("no spectra found in this OPUS file" + (skippedSeries ? " (series of spectra are not supported)" : ""));
    const anyConvertible = found.some(f => !f.raw);
    found.forEach(f => {
      f.visible = anyConvertible ? !f.raw : !f.reference;
      if (found.length > 1) f.name = f.name + " – " + f.label;
    });
    return found;
  }

  async function parseFile(file) {
    const buffer = await file.arrayBuffer();
    return isOpus(buffer) ? parseOpus(buffer, file.name) : parseText(new TextDecoder("utf-8").decode(buffer), file.name);
  }
  window.__irParse = { parseOpus, parseText, isOpus, convert };

  // ---- Plot
  const limit = input => { const v = parseFloat(input.value); return Number.isFinite(v) ? v : null; };
  const AXIS_TITLE = { A: "Absorbance", T: "Transmittance", P: "Transmittance (%)" };

  function visibleData(s, lo, hi, mode) {
    const xs = [], ys = [];
    let dropped = 0;
    s.x.forEach((x, i) => {
      if ((lo !== null && x < lo) || (hi !== null && x > hi)) return;
      const v = s.kind === "raw" ? s.y[i] : convert(s.y[i], s.kind, mode);
      if (!Number.isFinite(v)) dropped++;
      xs.push(x); ys.push(Number.isFinite(v) ? v : null);
    });
    return { xs, ys, dropped };
  }

  function draw() {
    const lo = limit(minInput), hi = limit(maxInput);
    const mode = modeSelect.value;
    const traces = [], range = { y: [Infinity, -Infinity], y2: [Infinity, -Infinity] };
    let anyConv = false, anyRaw = false;
    spectra.forEach(s => {
      if (!s.visible) return;
      const { xs, ys, dropped } = visibleData(s, lo, hi, mode);
      const raw = s.kind === "raw";
      const axis = raw ? "y2" : "y";
      ys.forEach(v => { if (v !== null) { range[axis][0] = Math.min(range[axis][0], v); range[axis][1] = Math.max(range[axis][1], v); } });
      if (raw) anyRaw = true; else anyConv = true;
      traces.push({
        x: xs, y: ys, yaxis: axis, mode: "lines", connectgaps: false,
        name: wrapLegend(s.label.trim() ? texToHtml(s.label) : escapeHtml(s.name), legendChars()),
        line: { color: COLORS[s.color % COLORS.length], width: 3 },
        hovertemplate: "%{x:.1f} cm⁻¹<br>%{y:.4g}<extra></extra>",
      });
      let note;
      if (raw) note = "Plotted as recorded (not converted).";
      else if (s.kind === mode) note = "Plotted as recorded (" + KINDS[s.kind].toLowerCase() + ").";
      else if (mode === "A") note = "Converted from transmittance to absorbance, A = −log₁₀(T).";
      else note = "Converted from " + (s.kind === "A" ? "absorbance" : "transmittance") + " to " + KINDS[mode].toLowerCase() + (s.kind === "A" ? ", T = 10^(−A)." : ".");
      if (dropped) note += " " + dropped + " point" + (dropped > 1 ? "s" : "") + " with T ≤ 0 left out.";
      s.noteEl.textContent = note;
    });
    if (!traces.length) { Plotly.purge(plot); status.textContent = spectra.length ? "Select at least one spectrum to plot." : "Ready. Choose a file."; return; }
    status.textContent = "";

    const allX = spectra.flatMap(s => s.x);
    const xLo = lo !== null ? lo : Math.min(...allX), xHi = hi !== null ? hi : Math.max(...allX);
    const axisStyle = { showline: true, mirror: true, ticks: "outside", zeroline: false, showgrid: false, linecolor: "#222", tickfont: { size: 14 } };
    const padded = ([a, b]) => (Number.isFinite(a) ? [a - 0.05 * ((b - a) || 1), b + 0.05 * ((b - a) || 1)] : undefined);
    const both = anyConv && anyRaw;
    const layout = {
      // larger wavenumbers on the left
      xaxis: Object.assign({ title: { text: "Wavenumber / cm<sup>−1</sup>", font: { size: 16 } },
                             range: lo !== null || hi !== null ? [xHi, xLo] : undefined, autorange: lo === null && hi === null ? "reversed" : false }, axisStyle),
      yaxis: Object.assign({ title: { text: anyConv ? AXIS_TITLE[mode] : "Intensity / a.u.", font: { size: 16 } }, range: padded(anyConv ? range.y : range.y2) }, axisStyle),
      margin: { l: 90, r: both ? 80 : 20, t: 30, b: 70 },
      paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: true,
      legend: { orientation: "v", x: both ? 1.12 : 1.02, xanchor: "left", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 },
      hovermode: "closest",
    };
    if (both) {
      layout.yaxis2 = Object.assign({ title: { text: "Intensity / a.u.", font: { size: 16 } }, overlaying: "y", side: "right", range: padded(range.y2) }, axisStyle, { mirror: false });
    } else if (!anyConv) {
      traces.forEach(t => { t.yaxis = "y"; });
    }
    Plotly.react(plot, traces, layout, { responsive: true, displaylogo: false });
  }

  // ---- File list
  function renderList() {
    list.replaceChildren();
    const names = [...new Set(spectra.map(s => s.file))];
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
      if (mine.length > 1) {
        [["All", true], ["None", false]].forEach(([text, value]) => {
          const button = document.createElement("button");
          button.type = "button"; button.textContent = text; button.style.marginLeft = ".5rem";
          button.addEventListener("click", () => { mine.forEach(s => { s.visible = value; s.showBox.checked = value; }); draw(); });
          box.append(button);
        });
      }

      mine.forEach(s => {
        const row = document.createElement("div");
        row.style.cssText = "margin:.6rem 0; padding:.4rem .6rem; background:#fbfbfb; border-left:3px solid " + COLORS[s.color % COLORS.length];
        const showLabel = document.createElement("label");
        s.showBox = document.createElement("input");
        s.showBox.type = "checkbox"; s.showBox.checked = s.visible;
        s.showBox.addEventListener("change", () => { s.visible = s.showBox.checked; draw(); });
        const nameText = document.createElement("strong");
        nameText.textContent = " " + s.name + " (" + s.x.length + " points, " + Math.max(...s.x).toFixed(0) + "–" + Math.min(...s.x).toFixed(0) + " cm⁻¹)";
        nameText.style.color = COLORS[s.color % COLORS.length];
        showLabel.append(s.showBox, nameText);
        row.append(showLabel, document.createElement("br"));

        const legend = document.createElement("label");
        legend.textContent = "Legend name: ";
        const legendInput = document.createElement("input");
        legendInput.type = "text"; legendInput.size = 28; legendInput.value = s.label; legendInput.placeholder = s.name;
        legendInput.addEventListener("input", () => { s.label = legendInput.value; draw(); });
        legend.append(legendInput);

        const kindLabel = document.createElement("label");
        kindLabel.textContent = "  Data in file are: ";
        s.kindSelect = document.createElement("select");
        Object.keys(KINDS).forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = KINDS[k]; if (k === s.kind) o.selected = true; s.kindSelect.append(o); });
        s.kindSelect.addEventListener("change", () => { s.kind = s.kindSelect.value; draw(); });
        kindLabel.append(s.kindSelect);

        s.noteEl = document.createElement("div");
        s.noteEl.className = "note";
        row.append(legend, kindLabel, s.noteEl);
        box.append(row);
      });
      list.append(box);
    });
  }

  fileInput.addEventListener("change", async () => {
    const problems = [];
    for (const file of Array.from(fileInput.files)) {
      try {
        const found = await parseFile(file);
        found.forEach(item => spectra.push(Object.assign(item, { file: file.name, label: "", color: nextColor++ })));
        const first = found.find(f => f.kind !== "raw");
        if (!modeTouched && first && spectra.length === found.length) modeSelect.value = first.kind;
      } catch (error) {
        problems.push(file.name + ": " + error.message + ".");
      }
    }
    fileInput.value = "";
    renderList();
    draw();
    if (problems.length) status.textContent = problems.join(" ");
  });
  [minInput, maxInput].forEach(el => el.addEventListener("input", draw));
  modeSelect.addEventListener("change", () => { modeTouched = true; draw(); });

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
  const toolRoot = document.getElementById("ir");
  if (toolRoot) toolRoot.addEventListener("tool-reset", () => {
    spectra.length = 0; nextColor = 0; modeTouched = false;
    resetControls(toolRoot, fileInput);
    renderList();
    draw();
    purge(plot);
    status.textContent = "Ready. Choose a file.";
  });

  // ---- Saving: 600 dpi PNG (6 x 4 in), SVG, or the plotted data as CSV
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
  function download(blob, name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }
  async function save(format) {
    if (!plot.data || !plot.data.length) { status.textContent = "Nothing to save yet."; return; }
    const options = { format, width: BASE_PX, height: Math.round(BASE_PX * HEIGHT_IN / WIDTH_IN), scale: DPI * WIDTH_IN / BASE_PX };
    if (format === "svg") { Plotly.downloadImage(plot, Object.assign({ filename: "ir-spectra" }, options)); return; }
    try {
      const url = await Plotly.toImage(plot, options);
      const bytes = Uint8Array.from(atob(url.split(",")[1]), ch => ch.charCodeAt(0));
      download(new Blob([addDpi(bytes, DPI)], { type: "image/png" }), "ir-spectra.png");
    } catch (error) {
      status.textContent = "Could not save the image: " + error.message;
    }
  }
  function csvText() {
    const lo = limit(minInput), hi = limit(maxInput), mode = modeSelect.value;
    const shown = spectra.filter(s => s.visible).map(s => ({ s, d: visibleData(s, lo, hi, mode) }));
    if (!shown.length) return null;
    const unit = s => (s.kind === "raw" ? "intensity (a.u.)" : AXIS_TITLE[mode].toLowerCase());
    const quote = t => '"' + String(t).replace(/"/g, '""') + '"';
    const rows = [shown.map(({ s }) => quote(s.label.trim() || s.name) + ",").join(","), shown.map(({ s }) => "wavenumber (cm-1)," + quote(unit(s))).join(",")];
    const n = Math.max(...shown.map(({ d }) => d.xs.length));
    for (let i = 0; i < n; i++) rows.push(shown.map(({ d }) => (i < d.xs.length ? d.xs[i] + "," + (d.ys[i] === null ? "" : d.ys[i]) : ",")).join(","));
    return rows.join("\n") + "\n";
  }
  document.getElementById("ir-png").addEventListener("click", () => save("png"));
  document.getElementById("ir-svg").addEventListener("click", () => save("svg"));
  document.getElementById("ir-csv").addEventListener("click", () => {
    const text = csvText();
    if (text === null) { status.textContent = "Nothing to save yet."; return; }
    download(new Blob([text], { type: "text/csv" }), "ir-spectra.csv");
  });

  if (typeof Plotly === "undefined") status.textContent = "The Plotly library did not load. Check your internet connection and the browser console (F12).";
})();
