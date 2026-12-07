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

// Open links to other sites and PDF files (the resume) in a new tab; pages of this
// site open in the same tab. In-page jumps (#...), email/phone links and file
// downloads are left alone.
(function(document) {
  var links = document.querySelectorAll('a[href]');
  for (var i = 0; i < links.length; i++) {
    var a = links[i];
    var href = a.getAttribute('href');
    if (href.charAt(0) === '#' || /^(mailto|tel|javascript):/i.test(href) ||
        a.hasAttribute('download') || a.hasAttribute('target')) continue;
    var otherSite = a.hostname && a.hostname !== window.location.hostname;
    var pdf = /\.pdf$/i.test(a.pathname);
    if (!otherSite && !pdf) continue;
    a.target = '_blank';
    a.rel = 'noopener';
  }
})(document);
