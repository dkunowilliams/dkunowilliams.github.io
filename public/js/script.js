(function(document) {
  var toggle = document.querySelector('.sidebar-toggle');
  var sidebar = document.querySelector('#sidebar');
  var checkbox = document.querySelector('#sidebar-checkbox');

  document.addEventListener('click', function(e) {
    var target = e.target;

    if(!checkbox.checked ||
       sidebar.contains(target) ||
       (target === checkbox || target === toggle)) return;

    checkbox.checked = false;
  }, false);
})(document);

// Open every link in a new tab, except in-page jumps (#...), email/phone
// links (they would leave a blank tab behind) and file downloads.
(function(document) {
  var links = document.querySelectorAll('a[href]');
  for (var i = 0; i < links.length; i++) {
    var a = links[i];
    var href = a.getAttribute('href');
    if (href.charAt(0) === '#' || /^(mailto|tel|javascript):/i.test(href) ||
        a.hasAttribute('download') || a.hasAttribute('target')) continue;
    a.target = '_blank';
    a.rel = 'noopener';
  }
})(document);
