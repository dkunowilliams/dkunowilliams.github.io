/*
 * figexport.js - one set of figure export settings (size, resolution, font) for every tool on the Tools page,
 * so that figures saved from different tools match in a paper.
 *
 * The settings panel is _includes/figsettings.html; the values are kept in the browser (localStorage).
 * Tools call:
 *   FigureExport.settings()                       -> { widthIn, heightIn (null: the tool's own proportions), dpi, font, fontPt }
 *   FigureExport.savePlot(target, format, name, aspect)
 *       target: a Plotly graph div or a figure { data, layout } laid out for a 900 px wide export;
 *       aspect: the tool's own height / width, used when no height is set.
 *   FigureExport.addDpi(pngBytes, dpi), FigureExport.download(blob, name)
 */
(function () {
  'use strict';

  var KEY = 'figureExport';
  var DEFAULTS = { unit: 'in', width: 6, height: '', dpi: 600, font: 'Arial', fontPt: 7 };
  var BASE_PX = 900;   // the width the tools lay their plots out for
  var BASE_FONT = 14;  // the tools' tick label size (px) at that width: the "base" font size

  function stored() {
    try { return Object.assign({}, DEFAULTS, JSON.parse(localStorage.getItem(KEY) || '{}')); } catch (e) { return Object.assign({}, DEFAULTS); }
  }
  function save(values) { try { localStorage.setItem(KEY, JSON.stringify(values)); } catch (e) { /* private mode */ } }

  function settings() {
    var s = stored();
    var toIn = s.unit === 'cm' ? 1 / 2.54 : 1;
    var w = parseFloat(s.width), h = parseFloat(s.height), dpi = parseFloat(s.dpi), pt = parseFloat(s.fontPt);
    return {
      widthIn: w > 0 ? w * toIn : 6,
      heightIn: h > 0 ? h * toIn : null,
      dpi: dpi >= 50 && dpi <= 2400 ? dpi : 600,
      font: s.font || 'Arial',
      fontPt: pt > 0 ? pt : 7,
    };
  }

  // ---- PNG resolution (pHYs chunk) and downloads
  var crcTable = [];
  for (var n = 0; n < 256; n++) { var c = n; for (var k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcTable[n] = c >>> 0; }
  function crc32(bytes) { var c = 0xffffffff; for (var i = 0; i < bytes.length; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
  function addDpi(png, dpi) {
    var perMetre = Math.round(dpi / 0.0254);
    var chunk = new Uint8Array(21);
    var view = new DataView(chunk.buffer);
    view.setUint32(0, 9);
    chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
    view.setUint32(8, perMetre); view.setUint32(12, perMetre); chunk[16] = 1;
    view.setUint32(17, crc32(chunk.subarray(4, 17)));
    var out = new Uint8Array(png.length + chunk.length);
    out.set(png.subarray(0, 33)); out.set(chunk, 33); out.set(png.subarray(33), 33 + chunk.length);
    return out;
  }
  function download(blob, name) {
    var link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = name;
    document.body.appendChild(link);
    link.click();
    setTimeout(function () { URL.revokeObjectURL(link.href); link.remove(); }, 5000);
  }

  // ---- Plotly figures
  function copyFigure(target) {
    var fig = { data: target.data || [], layout: target.layout || {} };
    try { return structuredClone(fig); } catch (e) { return JSON.parse(JSON.stringify(fig)); }
  }
  /** Scale every font in the layout by k and use one font family; inline "font-size:13px" in text too. */
  // (the tools share one style object between axes, and the copy keeps that sharing: scale each object once)
  function restyle(node, k, family, seen) {
    if (!node || typeof node !== 'object' || seen.has(node)) return;
    seen.add(node);
    if (Array.isArray(node)) { node.forEach(function (v) { restyle(v, k, family, seen); }); return; }
    Object.keys(node).forEach(function (name) {
      var v = node[name];
      if ((name === 'font' || name === 'tickfont' || name === 'titlefont') && v && typeof v === 'object') {
        if (seen.has(v)) return;
        seen.add(v);
        if (typeof v.size === 'number') v.size *= k;
        v.family = family;
      } else if (typeof v === 'string' && /font-size:\s*\d/.test(v)) {
        node[name] = v.replace(/font-size:\s*([\d.]+)px/g, function (m, px) { return 'font-size:' + (+px * k).toFixed(1) + 'px'; });
      } else if (v && typeof v === 'object') {
        restyle(v, k, family, seen);
      }
    });
  }
  function prepare(target, aspect) {
    var s = settings();
    var heightIn = s.heightIn || s.widthIn * (aspect || 2 / 3);
    var fig = copyFigure(target);
    var layout = fig.layout;
    var pxPerPt = BASE_PX / (s.widthIn * 72);
    var k = s.fontPt * pxPerPt / BASE_FONT;
    layout.font = Object.assign({ size: 12 }, layout.font || {});
    restyle(layout, k, s.font, new Set());
    layout.font.family = s.font;
    // margins shrink with smaller text; for larger text automargin (below) widens them as needed
    if (layout.margin) ['l', 'r', 't', 'b'].forEach(function (side) { if (typeof layout.margin[side] === 'number') layout.margin[side] = Math.round(layout.margin[side] * Math.min(1, Math.max(k, 0.6))); });
    Object.keys(layout).forEach(function (name) { if (/^[xy]axis\d*$/.test(name)) layout[name].automargin = true; });
    var height = Math.round(BASE_PX * heightIn / s.widthIn);
    layout.width = BASE_PX; layout.height = height;
    return { fig: fig, s: s, options: { width: BASE_PX, height: height, scale: s.dpi * s.widthIn / BASE_PX } };
  }
  /** Save a Plotly plot as PNG (with its resolution recorded) or SVG, using the shared settings. */
  async function savePlot(target, format, name, aspect) {
    var p = prepare(target, aspect);
    var options = Object.assign({ format: format }, p.options, format === 'svg' ? { scale: 1 } : {});
    var url = await window.Plotly.toImage(p.fig, options);
    if (format === 'svg') {
      var svg = decodeURIComponent(url.replace(/^data:image\/svg\+xml,/, ''));
      // print size in inches; the drawing keeps its own coordinates through the viewBox
      var hIn = p.options.height / p.options.width * p.s.widthIn;
      svg = svg.replace(/<svg\b[^>]*>/, function (tag) {
        tag = tag.replace(/\swidth="[^"]*"/, ' width="' + p.s.widthIn.toFixed(3) + 'in"').replace(/\sheight="[^"]*"/, ' height="' + hIn.toFixed(3) + 'in"');
        if (!/\sviewBox=/.test(tag)) tag = tag.replace(/^<svg/, '<svg viewBox="0 0 ' + p.options.width + ' ' + p.options.height + '"');
        return tag;
      });
      download(new Blob([svg], { type: 'image/svg+xml' }), name + '.svg');
      return;
    }
    var bytes = Uint8Array.from(atob(url.split(',')[1]), function (ch) { return ch.charCodeAt(0); });
    download(new Blob([addDpi(bytes, p.s.dpi)], { type: 'image/png' }), name + '.png');
  }

  // ---- the settings panel
  function bindPanel() {
    var box = document.getElementById('fig-settings');
    if (!box) return;
    var s = stored();
    var fields = { unit: 'fig-unit', width: 'fig-width', height: 'fig-height', dpi: 'fig-dpi', font: 'fig-font', fontPt: 'fig-font-size' };
    var summary = document.getElementById('fig-summary');
    function describe() {
      var v = settings();
      var w = v.widthIn, h = v.heightIn;
      if (summary) summary.textContent = 'Saved figures: ' + (s.unit === 'cm' ? (w * 2.54).toFixed(1) + ' cm' : w.toFixed(2).replace(/\.?0+$/, '') + ' in') + ' wide, ' +
        (h ? (s.unit === 'cm' ? (h * 2.54).toFixed(1) + ' cm' : h.toFixed(2).replace(/\.?0+$/, '') + ' in') + ' high' : 'height in each tool\'s own proportions') +
        ', ' + v.dpi + ' dpi (' + Math.round(w * v.dpi) + ' pixels wide), ' + v.fontPt + ' pt ' + v.font + '.';
    }
    Object.keys(fields).forEach(function (key) {
      var el = document.getElementById(fields[key]);
      if (!el) return;
      el.value = s[key];
      el.addEventListener('change', function () {
        if (key === 'unit' && el.value !== s.unit) { // convert the numbers to the new unit
          var f = el.value === 'cm' ? 2.54 : 1 / 2.54;
          ['width', 'height'].forEach(function (d) {
            var x = parseFloat(s[d]);
            if (x > 0) { s[d] = +(x * f).toFixed(2); document.getElementById(fields[d]).value = s[d]; }
          });
        }
        s[key] = el.value;
        save(s);
        describe();
      });
    });
    var reset = document.getElementById('fig-reset');
    if (reset) reset.addEventListener('click', function () {
      s = Object.assign({}, DEFAULTS);
      save(s);
      Object.keys(fields).forEach(function (key) { var el = document.getElementById(fields[key]); if (el) el.value = s[key]; });
      describe();
    });
    describe();
  }

  // A small color picker for a trace: <label class="trace-color">Color <input type="color"></label>.
  // onChange(color) runs while the color is being picked.
  function colorInput(value, onChange, text, title) {
    var label = document.createElement('label');
    label.className = 'trace-color';
    var input = document.createElement('input');
    input.type = 'color';
    input.value = value;
    if (title) input.setAttribute('aria-label', title);
    var queued = false; // redraw at most every 30 ms while the picker is dragged
    input.addEventListener('input', function () {
      if (queued) return;
      queued = true;
      setTimeout(function () { queued = false; onChange(input.value); }, 30);
    });
    label.append(text === undefined ? 'Color ' : text, input);
    label.input = input;
    return label;
  }

  window.FigureExport = { settings: settings, savePlot: savePlot, addDpi: addDpi, download: download, colorInput: colorInput };
  bindPanel();
})();
