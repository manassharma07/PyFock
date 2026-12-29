/* PyFock documentation: search, filters, copy buttons and the theme switch. No libraries. */
(function () {
  'use strict';
  var root = document.body.dataset.root || '';
  var version = document.currentScript.src.split('?')[1] || '';      // the same for all files of one build
  var all = function (selector, parent) { return Array.prototype.slice.call((parent || document).querySelectorAll(selector)); };
  var one = function (selector, parent) { return (parent || document).querySelector(selector); };

  /* theme */
  one('.switch-theme').addEventListener('click', function () {
    var html = document.documentElement;
    var dark = html.dataset.theme ? html.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    html.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('pyfock-theme', html.dataset.theme); } catch (e) { /* private window */ }
  });

  /* contents on small screens */
  var menu = one('.menu'), contents = one('.contents');
  menu.addEventListener('click', function () {
    menu.setAttribute('aria-expanded', String(contents.classList.toggle('shown')));
  });
  var current = one('[aria-current]', contents);
  if (current && current.offsetTop > contents.clientHeight - 80) contents.scrollTop = current.offsetTop - contents.clientHeight / 2;

  /* copy buttons */
  document.addEventListener('click', function (event) {
    var button = event.target.closest && event.target.closest('.copy');
    if (!button) return;
    var code = one('code', button.parentNode).cloneNode(true);
    all('.p', code).forEach(function (prompt) { prompt.remove(); });
    var text = code.textContent, done = function () {
      button.textContent = 'Copied';
      setTimeout(function () { button.textContent = 'Copy'; }, 1500);
    };
    if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(text).then(done); return; }
    var area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    document.execCommand('copy');
    area.remove();
    done();
  });

  /* filters of long lists */
  function words(text) {
    return text.toLowerCase().replace(/isation/g, 'ization').replace(/ise\b/g, 'ize').split(/[\s,()]+/).filter(Boolean);
  }
  all('[data-filter]').forEach(function (input) {
    var id = input.dataset.filter, list = document.getElementById(id);
    if (!list) return;
    var items = all('tbody tr, li, .attribute', list), only = one('[data-only="' + id + '"]'), count = one('[data-count="' + id + '"]');
    var label = count ? count.textContent.replace(/^\d+\s*/, '') : '';
    var texts = items.map(function (item) { return (item.textContent + ' ' + (item.dataset.text || '')).toLowerCase(); });
    function apply() {
      var query = words(input.value), shown = 0;
      items.forEach(function (item, k) {
        var elements = item.dataset.elements;
        var fits = query.every(function (word) {
          if (elements !== undefined && (' ' + elements.toLowerCase() + ' ').indexOf(' ' + word + ' ') >= 0) return true;
          return (elements !== undefined ? item.cells[0].textContent.toLowerCase() + ' ' + item.dataset.kind : texts[k]).indexOf(word) >= 0;
        });
        if (only && only.checked) fits = fits && (item.dataset.flags || '').indexOf(only.value) >= 0;
        item.hidden = !fits;
        shown += fits;
      });
      all('.filter-group', list).forEach(function (group) {
        group.hidden = !one('li:not([hidden]), .attribute:not([hidden])', group);
      });
      if (count) count.textContent = shown + ' ' + label;
    }
    input.addEventListener('input', apply);
    if (only) only.addEventListener('change', apply);
  });

  /* the section being read, in "On this page" */
  var links = all('.toc a');
  if (links.length) {
    var targets = links.map(function (link) { return document.getElementById(decodeURIComponent(link.hash.slice(1))); });
    var mark = function () {
      var here = 0;
      targets.forEach(function (target, k) { if (target && target.getBoundingClientRect().top < 120) here = k; });
      links.forEach(function (link, k) { link.classList.toggle('here', k === here); });
    };
    addEventListener('scroll', mark, { passive: true });
    mark();
  }

  /* search */
  var dialog = one('dialog.search'), field = one('input', dialog), results = one('.results', dialog), chosen = -1;
  var AREAS = { guide: ['Guide', 1.5], examples: ['Example', 1.05], api: ['API', 1], developers: ['Developer notes', 0.6], source: ['Source', 0.35] };

  function open() {
    if (!dialog.open) dialog.showModal();
    field.focus();
    field.select();
    if (!window.PYFOCK_SEARCH && !one('script[data-index]')) {
      var script = document.createElement('script');
      script.src = root + 'assets/search-index.js?' + version;
      script.dataset.index = '';
      script.onload = search;
      script.onerror = function () { results.innerHTML = '<p class="empty">The search index could not be loaded.</p>'; };
      document.head.appendChild(script);
    }
  }

  function escape(text) {
    return text.replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; });
  }
  function marked(text, query) {
    var pattern = query.map(function (w) { return w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }).join('|');
    return pattern ? escape(text).replace(new RegExp('(' + pattern + ')(?![^&]{0,5};)', 'gi'), '<mark>$1</mark>') : escape(text);
  }
  function extract(text, query) {
    var lower = text.toLowerCase(), at = -1;
    query.some(function (word) { at = lower.indexOf(word); return at >= 0; });
    var start = Math.max(0, at - 60);
    if (start) start = lower.indexOf(' ', start) + 1;
    return (start ? '… ' : '') + text.slice(start, start + 170) + (text.length > start + 170 ? ' …' : '');
  }
  function bare(text) { return text.toLowerCase().replace(/[^a-z0-9]/g, ''); }

  function score(entry, query, whole) {
    var title = entry[1].toLowerCase(), page = entry[2].toLowerCase(), text = entry[4].toLowerCase();
    var keywords = (entry[5] || '').toLowerCase(), points = 0, found = 0;
    query.forEach(function (word) {
      var p = 0;
      if (title.split(/[^\w]+/).indexOf(word) >= 0) p = 30;
      else if (title.indexOf(word) >= 0) p = 18;
      if (keywords.indexOf(word) >= 0) p += 14;
      if (page.indexOf(word) >= 0) p += 5;
      var at = text.indexOf(word);
      if (at >= 0) p += at < 200 ? 4 : 2;
      if (p) found += 1;
      points += p;
    });
    if (bare(title) === whole) points += 60;
    else if (bare(title).indexOf(whole) === 0) points += 20;
    if (keywords && bare(keywords).indexOf(whole) >= 0) points += 25;
    if (entry[0].indexOf('#') < 0) points *= 1.25;
    return [found, points * AREAS[entry[3]][1]];
  }

  function search() {
    var query = words(field.value), whole = bare(field.value), index = window.PYFOCK_SEARCH;
    chosen = -1;
    if (!query.length || !index) { results.innerHTML = query.length ? '<p class="empty">Loading…</p>' : ''; return; }
    var best = 0, hits = [];
    index.forEach(function (entry) {
      var s = score(entry, query, whole);
      if (s[0]) { hits.push([s[0], s[1], entry]); best = Math.max(best, s[0]); }
    });
    hits = hits.filter(function (hit) { return hit[0] === best; }).sort(function (a, b) { return b[1] - a[1]; });
    var part = function (heading, areas, limit) {
      var perPage = {}, list = hits.filter(function (hit) {
        if (areas.indexOf(hit[2][3]) < 0) return false;
        var page = hit[2][0].split('#')[0];
        perPage[page] = (perPage[page] || 0) + 1;
        return perPage[page] <= 3;
      }).slice(0, limit);
      if (!list.length) return '';
      return '<h2>' + heading + '</h2>' + list.map(function (hit) {
        var entry = hit[2], where = AREAS[entry[3]][0] + (entry[2] !== entry[1] ? ' · ' + entry[2] : '');
        return '<a class="' + entry[3] + '" role="option" href="' + root + entry[0] + '"><b>' + marked(entry[1], query) + '</b><span class="where">'
          + escape(where) + '</span><span class="extract">' + marked(extract(entry[4], query), query) + '</span></a>';
      }).join('');
    };
    results.innerHTML = part('Using PyFock', ['guide', 'examples', 'api'], 14) + part('Developer documentation', ['developers', 'source'], 8)
      || '<p class="empty">Nothing found for “' + escape(field.value) + '”. Try a single word, or the name of a setting.</p>';
    results.scrollTop = 0;
    choose(0);
  }
  function choose(k) {
    var found = all('a', results);
    if (!found.length) return;
    chosen = (k + found.length) % found.length;
    found.forEach(function (link, i) { link.classList.toggle('chosen', i === chosen); });
    found[chosen].scrollIntoView({ block: 'nearest' });
  }

  one('.open-search').addEventListener('click', open);
  field.addEventListener('input', search);
  field.addEventListener('keydown', function (event) {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { choose(chosen + (event.key === 'ArrowDown' ? 1 : -1)); event.preventDefault(); }
    if (event.key === 'Enter') { var link = all('a', results)[chosen]; if (link) { dialog.close(); location.href = link.href; } event.preventDefault(); }
  });
  results.addEventListener('click', function (event) { if (event.target.closest('a')) dialog.close(); });
  dialog.addEventListener('click', function (event) { if (event.target === dialog) dialog.close(); });
  addEventListener('keydown', function (event) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) || event.target.isContentEditable;
    if ((event.key === '/' && !typing) || (event.key === 'k' && (event.metaKey || event.ctrlKey))) { open(); event.preventDefault(); }
  });
})();
