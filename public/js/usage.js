/*
 * usage.js - anonymous usage counts for the Tools page, sent to GoatCounter as events.
 *
 * For each tool it counts: the section being opened, the example data being loaded,
 * and the visitor loading their own data. Only the event name is sent (e.g.
 * "tool-uvvis: own data"); never file names or file contents.
 * Does nothing unless GoatCounter is set up (goatcounter in _config.yml, live site only).
 */
(function () {
  'use strict';

  var sent = {}; // count each event once per page visit

  function count(tool, what) {
    var name = tool + ': ' + what;
    if (sent[name] || !window.goatcounter || !window.goatcounter.count) return;
    sent[name] = true;
    window.goatcounter.count({ path: name, title: name, event: true });
  }

  document.querySelectorAll('details.tool[id]').forEach(function (section) {
    var tool = section.id;
    section.addEventListener('toggle', function () { if (section.open) count(tool, 'opened'); });
    section.querySelectorAll('.sample-btn').forEach(function (button) {
      button.addEventListener('click', function () { count(tool, 'example data'); });
    });
    section.querySelectorAll('input[type="file"][data-drop]').forEach(function (input) {
      input.addEventListener('change', function () {
        // samples.js marks the input while it loads an example
        if (!input.dataset.loadingSample && input.files && input.files.length) count(tool, 'own data');
      });
    });
  });
})();
