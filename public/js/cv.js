/*
 * cv.js — small progressive enhancements for the interactive CV.
 * Everything degrades gracefully: with JS off, the page is still complete.
 */
(function () {
  'use strict';

  /* ---- Publication filter ---------------------------------------- */

  var input = document.getElementById('pub-filter');
  var list = document.getElementById('pub-list');

  if (input && list) {
    var items = Array.prototype.slice.call(list.querySelectorAll('.pub'));
    var count = document.getElementById('pub-count');

    var haystacks = items.map(function (li) {
      return (li.textContent || '').toLowerCase();
    });

    var update = function () {
      var q = input.value.trim().toLowerCase();
      var shown = 0;

      items.forEach(function (li, i) {
        var match = !q || haystacks[i].indexOf(q) !== -1;
        li.hidden = !match;
        if (match) { shown++; }
      });

      if (count) {
        count.textContent = q
          ? shown + ' of ' + items.length
          : items.length + ' publications';
      }
    };

    input.addEventListener('input', update);
    input.addEventListener('search', update);
    update();
  }

  /* ---- Sortable tables -------------------------------------------- */

  var tables = document.querySelectorAll('.page table, .content table');

  Array.prototype.forEach.call(tables, function (table) {
    var head = table.tHead;
    var body = table.tBodies[0];
    if (!head || !body || body.rows.length < 2) { return; }

    var headers = Array.prototype.slice.call(head.rows[0].cells);

    headers.forEach(function (th, index) {
      th.setAttribute('data-sortable', '');
      th.setAttribute('tabindex', '0');
      th.setAttribute('role', 'button');

      var sort = function () {
        var ascending = th.getAttribute('aria-sort') !== 'ascending';

        headers.forEach(function (other) { other.removeAttribute('aria-sort'); });
        th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');

        var rows = Array.prototype.slice.call(body.rows);

        rows.sort(function (a, b) {
          var x = (a.cells[index] ? a.cells[index].textContent : '').trim();
          var y = (b.cells[index] ? b.cells[index].textContent : '').trim();

          var nx = parseFloat(x.replace(/[^0-9.\-]/g, ''));
          var ny = parseFloat(y.replace(/[^0-9.\-]/g, ''));
          var numeric = !isNaN(nx) && !isNaN(ny) && /[0-9]/.test(x) && /[0-9]/.test(y);

          var result = numeric
            ? nx - ny
            : x.localeCompare(y, undefined, { sensitivity: 'base' });

          return ascending ? result : -result;
        });

        rows.forEach(function (row) { body.appendChild(row); });
      };

      th.addEventListener('click', sort);
      th.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          sort();
        }
      });
    });
  });

  /* ---- Open the matching section when linked to by hash ----------- */

  var openFromHash = function () {
    if (!window.location.hash) { return; }
    var target;
    try {
      target = document.querySelector(window.location.hash);
    } catch (e) {
      return;
    }
    while (target) {
      if (target.tagName === 'DETAILS') { target.open = true; }
      target = target.parentElement;
    }
  };

  window.addEventListener('hashchange', openFromHash);
  openFromHash();
}());
