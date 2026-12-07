/*
 * toolreset.js - the "Reset tool" buttons. A button carries data-reset-tool="<id of the tool's root element>".
 * Clicking it opens an "Are you sure?" popup; only "Yes, reset" sends a tool-reset event to the tool, which then clears its own data.
 */
(function () {
  'use strict';

  var dialog = null, pending = null;

  function build() {
    dialog = document.createElement('dialog');
    dialog.className = 'confirm-dialog';
    dialog.setAttribute('aria-labelledby', 'confirm-title');
    dialog.innerHTML =
      '<form method="dialog">' +
      '<h3 id="confirm-title">Are you sure?</h3>' +
      '<p class="confirm-text"></p>' +
      '<div class="confirm-actions">' +
      '<button type="submit" value="cancel" class="confirm-cancel" autofocus>Cancel</button>' +
      '<button type="submit" value="reset" class="confirm-yes">Yes, reset</button>' +
      '</div></form>';
    document.body.appendChild(dialog);

    dialog.addEventListener('close', function () {
      if (dialog.returnValue === 'reset' && pending) { run(pending); }
      pending = null;
      dialog.returnValue = '';
    });
    // a click on the dark backdrop (outside the box) cancels
    dialog.addEventListener('click', function (event) {
      if (event.target === dialog) { dialog.close('cancel'); }
    });
  }

  function run(button) {
    var root = document.getElementById(button.getAttribute('data-reset-tool'));
    if (root) { root.dispatchEvent(new CustomEvent('tool-reset')); }
  }

  function ask(button) {
    var name = button.getAttribute('data-tool-name') || 'this tool';
    var message = 'This clears every file, setting and graph in the ' + name + ' tool. It cannot be undone.';

    if (typeof HTMLDialogElement === 'undefined') {
      if (window.confirm('Are you sure?\n\n' + message)) { run(button); }
      return;
    }
    if (!dialog) { build(); }
    pending = button;
    dialog.querySelector('.confirm-text').textContent = message;
    dialog.showModal();
  }

  document.addEventListener('click', function (event) {
    var button = event.target.closest ? event.target.closest('[data-reset-tool]') : null;
    if (button) { event.preventDefault(); ask(button); }
  });
})();
