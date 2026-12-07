/*
 * dropfiles.js - drag and drop data files onto a tool on the Tools page.
 *
 * Each tool's main file input carries data-drop. Files dropped anywhere on that tool's
 * section (its title bar included; a closed section opens while files are dragged over it)
 * are put into the input and a
 * "change" event is sent, so the tool loads them exactly as if they had been chosen by hand.
 */
(function () {
  'use strict';

  // The tool's root element: the one its "Reset tool" button points at (toolreset.js).
  function toolRoot(input) {
    for (var el = input.parentElement; el; el = el.parentElement) {
      if (el.id && document.querySelector('[data-reset-tool="' + el.id + '"]')) return el;
    }
    return null;
  }

  function hasFiles(event) {
    return event.dataTransfer && Array.prototype.indexOf.call(event.dataTransfer.types, 'Files') >= 0;
  }

  document.querySelectorAll('input[type="file"][data-drop]').forEach(function (input) {
    var tool = toolRoot(input);
    if (!tool) return;
    var root = tool.closest('details') || tool; // the whole collapsible section
    root.classList.add('drop-zone');
    var depth = 0; // dragenter/dragleave also fire for every child element

    root.addEventListener('dragenter', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (depth++ === 0) root.classList.add('drop-active');
      if (root.tagName === 'DETAILS' && !root.open) root.open = true;
    });
    root.addEventListener('dragover', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = 'copy';
    });
    root.addEventListener('dragleave', function (event) {
      if (!hasFiles(event)) return;
      if (--depth <= 0) { depth = 0; root.classList.remove('drop-active'); }
    });
    root.addEventListener('drop', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth = 0;
      root.classList.remove('drop-active');
      var dropped = event.dataTransfer.files;
      if (!dropped.length) return;
      var transfer = new DataTransfer();
      var count = input.multiple ? dropped.length : 1; // single-file tools take the first file
      for (var i = 0; i < count; i++) transfer.items.add(dropped[i]);
      // the tool's scripts may still be loading (toolloader.js) if the section was closed until now
      (window.ToolLoader ? window.ToolLoader.ready(input) : Promise.resolve()).then(function () {
        input.files = transfer.files;
        input.dispatchEvent(new Event('change', { bubbles: true }));
      }, function () {});
    });
  });

  // A file dropped beside a tool would otherwise make the browser open it and leave the page.
  ['dragover', 'drop'].forEach(function (type) {
    window.addEventListener(type, function (event) { if (hasFiles(event)) event.preventDefault(); });
  });
})();
