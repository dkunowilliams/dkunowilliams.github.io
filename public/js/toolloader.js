/*
 * toolloader.js - load each tool's libraries and scripts only when its section is opened.
 *
 * Inside a tool's <details class="tool"> section, scripts are written as
 *   <script type="text/x-lazy" data-proofer-ignore data-src="URL"></script>            (classic script)
 *   <script type="text/x-lazy" data-proofer-ignore data-src="URL" data-module></script> (ES module)
 *   (data-proofer-ignore: the link check would otherwise flag the empty script tags.)
 * The browser ignores them until the section is opened; they are then loaded one after another, in order,
 * and each URL only once for the whole page (Plotly, shared by several tools, is fetched once).
 *
 * window.ToolLoader.ready(element) returns a promise that resolves when the scripts of the section that
 * contains element have run, loading them first if needed. samples.js and dropfiles.js wait on it so that
 * example data or a dropped file reaches a tool that was still closed.
 */
(function () {
  'use strict';

  var scripts = new Map(); // URL -> promise
  var sections = new WeakMap(); // details -> promise

  function loadScript(src, module) {
    if (!scripts.has(src)) {
      scripts.set(src, new Promise(function (resolve, reject) {
        var el = document.createElement('script');
        if (module) el.type = 'module';
        el.src = src;
        el.onload = function () { resolve(); };
        el.onerror = function () { scripts.delete(src); reject(new Error('could not load ' + src.split('?')[0])); };
        document.body.appendChild(el);
      }));
    }
    return scripts.get(src);
  }

  function statusOf(section) { return section.querySelector('[id$="-status"][role="status"]') || section.querySelector('[role="status"]'); }

  function loadSection(section) {
    if (sections.has(section)) return sections.get(section);
    var lazy = Array.prototype.slice.call(section.querySelectorAll('script[type="text/x-lazy"][data-src]'));
    var status = statusOf(section);
    var before = status ? status.textContent : '';
    if (status && lazy.length) status.textContent = 'Loading the tool…';
    var promise = lazy.reduce(function (chain, el) {
      return chain.then(function () { return loadScript(el.dataset.src, el.hasAttribute('data-module')); });
    }, Promise.resolve()).then(function () {
      if (status && status.textContent === 'Loading the tool…') status.textContent = before;
    }, function (error) {
      sections.delete(section); // try again when the section is next opened
      if (status) status.textContent = 'The tool could not be loaded (' + error.message + '). Check your internet connection and reload the page.';
      throw error;
    });
    sections.set(section, promise);
    return promise;
  }

  function sectionOf(el) { return el && (el.closest('details.tool') || el.closest('details')); }

  window.ToolLoader = {
    ready: function (el) {
      var section = sectionOf(el);
      return section ? loadSection(section) : Promise.resolve();
    }
  };

  document.querySelectorAll('details.tool').forEach(function (section) {
    section.addEventListener('toggle', function () { if (section.open) loadSection(section).catch(function () {}); });
    if (section.open) loadSection(section).catch(function () {});
  });
})();
