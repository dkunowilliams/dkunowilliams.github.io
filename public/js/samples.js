/*
 * samples.js - the "Try example data" buttons on the Tools page.
 *
 * A button carries:
 *   data-sample-input  id of the tool's file input
 *   data-sample-files  comma-separated URLs of the sample files
 *   data-sample-names  (optional) comma-separated names the tool shows for those files
 *                      (legend, file list), instead of the files' own names
 *   data-sample-mode   (optional) id of a radio button to select first, e.g. Kinetics mode
 *   data-sample-select (optional) id of a <select> in which to pick the loaded file afterwards
 *
 * The files are fetched, put into the tool's file input and a "change" event is sent,
 * so the tool loads them exactly as if they had been chosen by hand. Each button then stays
 * disabled (a second click would load a duplicate copy) until the tool's "Reset tool" is used.
 */
(function () {
  'use strict';

  // Select `value` in the <select> with this id once the tool has added it (tools read files asynchronously).
  async function choose(id, value) {
    var select = document.getElementById(id);
    for (var tries = 0; select && tries < 50; tries++) {
      if (Array.prototype.some.call(select.options, function (o) { return o.value === value; })) {
        select.value = value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        return;
      }
      await new Promise(function (resolve) { setTimeout(resolve, 100); });
    }
  }

  async function loadSample(button) {
    var input = document.getElementById(button.dataset.sampleInput);
    if (!input) return;
    var label = button.textContent;
    button.disabled = true;
    button.textContent = 'Loading…';
    try {
      if (button.dataset.sampleMode) {
        var mode = document.getElementById(button.dataset.sampleMode);
        if (mode && !mode.checked) {
          mode.checked = true;
          mode.dispatchEvent(new Event('change', { bubbles: true }));
        }
      }
      var urls = button.dataset.sampleFiles.split(',').map(function (u) { return u.trim(); });
      var names = (button.dataset.sampleNames || '').split(',').map(function (n) { return n.trim(); });
      var transfer = new DataTransfer();
      for (var i = 0; i < urls.length; i++) {
        var response = await fetch(urls[i]);
        if (!response.ok) throw new Error(urls[i] + ' (' + response.status + ')');
        var name = names[i] || decodeURIComponent(urls[i].split('/').pop());
        transfer.items.add(new File([await response.blob()], name, { type: 'text/plain' }));
      }
      if (window.ToolLoader) await window.ToolLoader.ready(input); // the tool's scripts load when its section opens
      input.files = transfer.files;
      input.dataset.loadingSample = 'true'; // lets usage.js tell examples from the visitor's own files
      try { input.dispatchEvent(new Event('change', { bubbles: true })); }
      finally { delete input.dataset.loadingSample; }
      if (button.dataset.sampleSelect) await choose(button.dataset.sampleSelect, transfer.files[0].name);
      button.dataset.loaded = 'true'; // loading it again would add a duplicate copy
    } catch (error) {
      window.alert('The example data could not be loaded: ' + error.message);
    } finally {
      button.textContent = label;
      button.disabled = button.dataset.loaded === 'true';
      if (button.disabled) button.title = 'Already loaded. Press "Reset tool" to start over.';
    }
  }

  // The tool's root element: the one its "Reset tool" button points at (toolreset.js).
  function toolRoot(button) {
    for (var el = button.parentElement; el; el = el.parentElement) {
      if (el.id && document.querySelector('[data-reset-tool="' + el.id + '"]')) return el;
    }
    return null;
  }

  document.querySelectorAll('button[data-sample-input]').forEach(function (button) {
    button.addEventListener('click', function () { loadSample(button); });
    // after "Reset tool" the example can be loaded again
    var root = toolRoot(button);
    if (root) root.addEventListener('tool-reset', function () {
      delete button.dataset.loaded;
      button.disabled = false;
      button.removeAttribute('title');
    });
  });
})();
