/* common.js — classic script shared by all 9 static pages of "Pakistan's Best".
 *
 * Exposes window.App:
 *   - boot(options): data guard + registers <site-nav>/<site-footer> + mounts Vue
 *   - fmt: number/rating/date/label formatting helpers
 *   - chart(id, factory) / rebuildCharts(): Chart.js lifecycle bound to theme
 *   - paginate / debounce / esc / highlight / polarity helpers
 *   - colors(): theme-aware palette read live from the active daisyUI tokens
 *                (set by theme.js) for charts and inline styles
 *
 * No fetch, no XHR, no modules. Data lives in window.SITE_DATA (data.js).
 * Everything visual is daisyUI components + Tailwind utilities; charts read
 * the CSS custom properties so they re-theme when the visitor toggles.
 */
(function () {
  'use strict';

  var App = {};
  window.App = App;

  App.PAGES = [
    { key: 'index', href: 'index.html', label: 'Atlas' },
    { key: 'aspects', href: 'aspects.html', label: 'Aspects' },
    { key: 'opinions', href: 'opinions.html', label: 'Opinions' },
    { key: 'segments', href: 'segments.html', label: 'Segments' },
    { key: 'similarity', href: 'similarity.html', label: 'Similarity' },
    { key: 'themes', href: 'themes.html', label: 'Themes' },
    { key: 'reviews', href: 'reviews.html', label: 'Reviews' },
    { key: 'method', href: 'method.html', label: 'Method' }
  ];

  /* ------------------------------------------------------------------ */
  /* Formatting helpers                                                 */
  /* ------------------------------------------------------------------ */

  function isNum(v) {
    return v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v));
  }

  var fmt = {
    num: function (v) {
      return isNum(v) ? Number(v).toLocaleString('en-US') : '—';
    },
    int: function (v) {
      return isNum(v) ? String(Math.round(Number(v))) : '—';
    },
    rating: function (v) {
      return isNum(v) ? Number(v).toFixed(1) : '—';
    },
    rating2: function (v) {
      return isNum(v) ? Number(v).toFixed(2) : '—';
    },
    score: function (v) {
      return isNum(v) ? Number(v).toFixed(2) : '—';
    },
    signed: function (v) {
      if (!isNum(v)) return '—';
      var n = Number(v);
      return (n > 0 ? '+' : '') + n.toFixed(2);
    },
    pct: function (part, whole) {
      if (!isNum(part) || !isNum(whole) || Number(whole) === 0) return '0%';
      return Math.round((Number(part) / Number(whole)) * 100) + '%';
    },
    pct1: function (v) {
      return isNum(v) ? (Number(v) * 100).toFixed(1) + '%' : '—';
    },
    date: function (iso) {
      if (!iso) return '—';
      var s = String(iso);
      var d = new Date(s.length <= 10 ? s + 'T00:00:00' : s);
      if (isNaN(d.getTime())) return s;
      return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
    },
    datetime: function (iso) {
      if (!iso) return '—';
      var d = new Date(iso);
      if (isNaN(d.getTime())) return String(iso);
      return d.toLocaleString('en-GB', {
        day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit'
      });
    },
    source: function (s) {
      if (s === 'imdb') return 'IMDb';
      if (s === 'letterboxd') return 'Letterboxd';
      return s ? String(s) : '—';
    },
    lang: function (l) {
      var map = {
        'en': 'English',
        'ur-roman': 'Roman Urdu',
        'mixed': 'Mixed',
        'ur-arabic': 'Urdu (Arabic)'
      };
      return map[l] || (l ? String(l) : '—');
    },
    type: function (t) {
      if (t === 'movie') return 'Film';
      if (t === 'show') return 'TV drama';
      return t ? String(t) : '—';
    },
    kind: function (t) {
      return t && t.type === 'show' ? 'TV drama' : 'Film';
    },
    aspect: function (a) {
      if (!a) return '—';
      var s = String(a);
      return s.charAt(0).toUpperCase() + s.slice(1);
    }
  };
  App.fmt = fmt;
  window.fmt = fmt;

  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  App.esc = esc;

  function escapeRegExp(s) {
    return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function highlight(text, term) {
    var safe = esc(text);
    var t = String(term === null || term === undefined ? '' : term).trim();
    if (!t) return safe;
    var pattern;
    try {
      pattern = new RegExp(escapeRegExp(esc(t)), 'gi');
    } catch (e) {
      return safe;
    }
    return safe.replace(pattern, function (m) {
      return '<mark class="rounded-sm bg-warning/40 px-0.5 text-base-content">' + m + '</mark>';
    });
  }
  App.highlight = highlight;

  function pretty(s) {
    return String(s === null || s === undefined ? '' : s)
      .replace(/[-_]/g, ' ')
      .replace(/\b\w/g, function (c) { return c.toUpperCase(); });
  }
  App.pretty = pretty;

  function truncate(text, n) {
    var s = String(text === null || text === undefined ? '' : text);
    var max = n || 180;
    return s.length > max ? s.slice(0, max - 1).trimEnd() + '…' : s;
  }
  App.truncate = truncate;

  function polarityLabel(p) {
    var v = Number(p);
    if (!Number.isFinite(v)) return 'Neutral';
    if (v > 0.15) return 'Positive';
    if (v < -0.15) return 'Negative';
    return 'Neutral';
  }

  function polarityKey(p) {
    var v = Number(p);
    if (!Number.isFinite(v)) return 'neu';
    if (v > 0.15) return 'pos';
    if (v < -0.15) return 'neg';
    return 'neu';
  }

  function polarityClass(p) {
    var k = polarityKey(p);
    if (k === 'pos') return 'badge-success';
    if (k === 'neg') return 'badge-error';
    return 'badge-ghost';
  }

  App.polarityLabel = polarityLabel;
  App.polarityKey = polarityKey;
  App.polarityClass = polarityClass;

  /* ------------------------------------------------------------------ */
  /* Pagination / debounce                                              */
  /* ------------------------------------------------------------------ */

  function paginate(list, page, pageSize) {
    var arr = Array.isArray(list) ? list : [];
    var size = Math.max(1, Number(pageSize) || 10);
    var pages = Math.max(1, Math.ceil(arr.length / size));
    var p = Math.min(Math.max(1, Number(page) || 1), pages);
    var start = (p - 1) * size;
    return arr.slice(start, start + size);
  }

  function debounce(fn, ms) {
    var timer = null;
    return function () {
      var ctx = this;
      var args = arguments;
      if (timer) clearTimeout(timer);
      timer = setTimeout(function () {
        timer = null;
        fn.apply(ctx, args);
      }, ms === undefined ? 250 : ms);
    };
  }
  App.paginate = paginate;
  App.debounce = debounce;

  /* ------------------------------------------------------------------ */
  /* Theme tokens + chart palette (read live from the active theme)     */
  /* ------------------------------------------------------------------ */

  function cssVar(name, fallback) {
    var v = '';
    try { v = getComputedStyle(document.documentElement).getPropertyValue(name); } catch (e) { v = ''; }
    v = (v || '').trim();
    return v || fallback || '';
  }
  App.cssVar = cssVar;

  function hexA(hex, alpha) {
    var h = String(hex || '').trim().replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    if (!/^[0-9a-fA-F]{6}$/.test(h)) return 'rgba(128,128,128,' + alpha + ')';
    var r = parseInt(h.slice(0, 2), 16);
    var g = parseInt(h.slice(2, 4), 16);
    var b = parseInt(h.slice(4, 6), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
  }
  App.hexA = hexA;

  function currentTheme() {
    if (window.PRTheme) return window.PRTheme.current();
    return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  }

  function colors() {
    var dark = currentTheme() === 'dark';
    var text = cssVar('--ink', dark ? '#f1eef7' : '#17141d');
    var muted = cssVar('--mute', dark ? '#a39cb3' : '#645e70');
    var line = cssVar('--line', dark ? '#2c2540' : '#dcd7e3');
    var pos = cssVar('--pos', dark ? '#2dd4bf' : '#0d8a7e');
    var neg = cssVar('--neg', dark ? '#ff5c9d' : '#d6246e');
    var panel = cssVar('--panel', dark ? '#171322' : '#ffffff');
    var bg = cssVar('--bg', dark ? '#0d0b14' : '#f5f3f7');
    var clusters = [];
    for (var i = 0; i < 6; i++) clusters.push(cssVar('--c' + i, '#888888'));
    return {
      dark: dark,
      text: text,
      muted: muted,
      grid: hexA(line, 0.95),
      border: line,
      line: line,
      panel: panel,
      bg: bg,
      pos: pos,
      neg: neg,
      neu: muted,
      accent: pos,
      accentSoft: hexA(pos, 0.3),
      info: cssVar('--chart-info', dark ? '#60a5fa' : '#2563eb'),
      palette: clusters.concat([pos, neg]),
      clusters: clusters,
      tooltipBg: text,
      tooltipText: bg
    };
  }
  App.colors = colors;

  function setTheme(theme) {
    var t = theme === 'light' ? 'light' : 'dark';
    if (window.PRTheme) return window.PRTheme.set(t);
    // Fallback if theme.js was skipped for any reason.
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem('pr-theme', t); } catch (e) { /* ignore */ }
    rebuildCharts();
    return t;
  }
  App.setTheme = setTheme;

  /* ------------------------------------------------------------------ */
  /* Chart.js lifecycle                                                 */
  /* ------------------------------------------------------------------ */

  var chartRegistry = new Map();
  var themeHooked = false;

  function prefersReducedMotion() {
    try {
      return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    } catch (e) {
      return false;
    }
  }

  function setupChartDefaults() {
    if (typeof Chart === 'undefined') return;
    var c = colors();
    Chart.defaults.font.family = '"Bricolage Grotesque", system-ui, sans-serif';
    Chart.defaults.font.size = 11;
    Chart.defaults.color = c.muted;
    Chart.defaults.borderColor = c.grid;
    if (!Chart.defaults.plugins) Chart.defaults.plugins = {};
    if (!Chart.defaults.plugins.legend) Chart.defaults.plugins.legend = {};
    if (!Chart.defaults.plugins.legend.labels) Chart.defaults.plugins.legend.labels = {};
    Chart.defaults.plugins.legend.labels.color = c.text;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
    Chart.defaults.plugins.legend.labels.boxHeight = 8;
    if (prefersReducedMotion()) Chart.defaults.animation = false;
  }

  function hookTheme() {
    if (themeHooked) return;
    themeHooked = true;
    window.addEventListener('pr-theme', function () {
      setupChartDefaults();
      rebuildCharts();
    });
  }

  function chart(id, factory) {
    if (typeof Chart === 'undefined') return null;
    setupChartDefaults();
    var canvas = document.getElementById(id);
    var prev = chartRegistry.get(id);
    if (prev && prev.chart) {
      try { prev.chart.destroy(); } catch (e) { /* ignore */ }
    }
    if (!canvas) {
      chartRegistry.delete(id);
      return null;
    }
    var config = typeof factory === 'function' ? factory() : factory;
    if (!config) {
      chartRegistry.delete(id);
      return null;
    }
    config.options = Object.assign({ responsive: true, maintainAspectRatio: false }, config.options || {});
    var instance = new Chart(canvas.getContext('2d'), config);
    chartRegistry.set(id, { factory: factory, chart: instance });
    return instance;
  }
  App.chart = chart;

  function destroyChart(id) {
    var prev = chartRegistry.get(id);
    if (prev && prev.chart) {
      try { prev.chart.destroy(); } catch (e) { /* ignore */ }
    }
    chartRegistry.delete(id);
  }
  App.destroyChart = destroyChart;

  function rebuildCharts() {
    if (typeof Chart === 'undefined') return;
    chartRegistry.forEach(function (entry, id) {
      if (typeof entry.factory !== 'function') return;
      var canvas = document.getElementById(id);
      if (!canvas) return;
      if (entry.chart) {
        try { entry.chart.destroy(); } catch (e) { /* ignore */ }
      }
      try {
        var config = entry.factory();
        if (!config) return;
        config.options = Object.assign({ responsive: true, maintainAspectRatio: false }, config.options || {});
        entry.chart = new Chart(canvas.getContext('2d'), config);
      } catch (e) {
        if (window.console && console.warn) console.warn('Chart rebuild failed for ' + id, e);
      }
    });
  }
  App.rebuildCharts = rebuildCharts;

  /* Common tooltip styling consumed by page configs */
  App.tooltipStyle = function () {
    var c = colors();
    return {
      backgroundColor: c.tooltipBg,
      titleColor: c.tooltipText,
      bodyColor: c.tooltipText,
      borderColor: c.border,
      borderWidth: 0,
      padding: 9,
      cornerRadius: 8,
      displayColors: true,
      boxWidth: 8,
      boxHeight: 8
    };
  };

  /* Common legend styling */
  App.legendStyle = function () {
    var c = colors();
    return {
      labels: {
        color: c.text,
        usePointStyle: true,
        pointStyle: 'circle',
        boxWidth: 8,
        boxHeight: 8,
        padding: 12,
        font: { size: 11 }
      }
    };
  };

  /* ------------------------------------------------------------------ */
  /* Style helpers used inside templates                                */
  /* ------------------------------------------------------------------ */

  App.cloudStyle = function (value, max, min) {
    var v = Number(value) || 0;
    var hi = Number(max) || v;
    var lo = Number(min) || 0;
    var t = hi > lo ? (v - lo) / (hi - lo) : 0.5;
    t = Math.max(0, Math.min(1, t));
    return {
      fontSize: (0.86 + t * 0.95).toFixed(2) + 'rem',
      opacity: (0.62 + t * 0.38).toFixed(2)
    };
  };

  App.heatStyle = function (score, varName) {
    var v = Math.max(0, Math.min(1, Number(score) || 0));
    var hex = cssVar(varName || '--pos', '#0d8a7e');
    var alpha = 0.08 + v * 0.62;
    return {
      backgroundColor: hexA(hex, alpha.toFixed(3)),
      color: v > 0.58 ? '#ffffff' : ''
    };
  };

  /* ------------------------------------------------------------------ */
  /* Missing-data guard                                                 */
  /* ------------------------------------------------------------------ */

  function showBanner(title, messageHtml) {
    var root = document.getElementById('app');
    if (!root) return;
    root.removeAttribute('v-cloak');
    root.innerHTML =
      '<header class="border-b border-base-300 bg-base-100">' +
        '<div class="navbar mx-auto min-h-14 max-w-7xl px-4 sm:px-6">' +
          '<a href="index.html" class="text-xl font-extrabold tracking-tight">Pakistan\'s Best</a>' +
        '</div>' +
      '</header>' +
      '<main class="mx-auto flex min-h-[70vh] max-w-7xl items-center justify-center p-5 sm:p-8">' +
        '<div role="alert" class="alert max-w-xl border border-warning/50 bg-base-100">' +
          '<svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6 shrink-0 text-warning" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/></svg>' +
          '<div>' +
            '<h1 class="text-lg font-bold">' + esc(title) + '</h1>' +
            '<div class="mt-1 text-sm leading-relaxed opacity-85">' + messageHtml + '</div>' +
          '</div>' +
        '</div>' +
      '</main>';
  }

  function hasPayload() {
    var d = window.SITE_DATA;
    return !!(d && typeof d === 'object' && d.meta && Array.isArray(d.titles));
  }

  /* ------------------------------------------------------------------ */
  /* Global Vue mixin + components                                      */
  /* ------------------------------------------------------------------ */

  var mixin = {
    computed: {
      DATA: function () { return window.SITE_DATA || {}; },
      hasData: function () { return hasPayload(); },
      isMock: function () { return !!(this.DATA.meta && this.DATA.meta.mock); },
      corpus: function () { return this.DATA.corpus_stats || {}; },
      sim: function () { return this.DATA.similarity || {}; },
      clusters: function () {
        var list = (this.DATA.similarity && this.DATA.similarity.clusters) || [];
        return list.slice().sort(function (a, b) { return Number(a.id) - Number(b.id); });
      },
      clusterIndex: function () {
        var map = {};
        var list = this.clusters;
        for (var i = 0; i < list.length; i++) map[Number(list[i].id)] = list[i];
        return map;
      },
      titleIndex: function () {
        var map = {};
        var list = this.DATA.titles || [];
        for (var i = 0; i < list.length; i++) map[list[i].id] = list[i];
        return map;
      },
      segmentIndex: function () {
        var map = {};
        var list = this.DATA.segments || [];
        for (var i = 0; i < list.length; i++) map[list[i].id] = list[i];
        return map;
      },
      themeIndex: function () {
        var map = {};
        var list = this.DATA.themes || [];
        for (var i = 0; i < list.length; i++) map[list[i].label] = list[i];
        return map;
      }
    },
    methods: {
      titleName: function (id) {
        var t = this.titleIndex[id];
        return t ? t.title : id;
      },
      clusterLabel: function (id) {
        var c = this.clusterIndex[Number(id)];
        return c ? c.label : 'Unclustered';
      },
      clusterColor: function (id) {
        var c = this.clusterIndex[Number(id)];
        var v = c && c.color_var ? c.color_var : ('--c' + (Number(id) || 0));
        return cssVar(v, '#888888');
      },
      clusterVar: function (id) {
        var c = this.clusterIndex[Number(id)];
        return c && c.color_var ? c.color_var : ('--c' + (Number(id) || 0));
      },
      gradientStyle: function (id) {
        var v = this.clusterVar(id);
        return {
          '--c': 'var(' + v + ')',
          background: 'linear-gradient(160deg, var(' + v + '), color-mix(in srgb, var(' + v + ') 40%, black))',
          color: '#ffffff',
          textShadow: '0 1px 6px rgba(0,0,0,.45)'
        };
      },
      paletteColor: function (index) {
        var pal = colors().clusters;
        return pal[Math.abs(Number(index) || 0) % pal.length];
      },
      segmentColor: function (segmentId) {
        var ids = (this.DATA.segments || []).map(function (s) { return s.id; });
        var idx = ids.indexOf(segmentId);
        return colors().clusters[(idx < 0 ? 0 : idx) % 5];
      },
      segmentLabel: function (segmentId) {
        var s = this.segmentIndex[segmentId];
        return s ? s.label : 'Segment ' + segmentId;
      },
      titleLink: function (id) { return 'title.html?id=' + encodeURIComponent(id); },
      pageList: function (total, current) {
        var pages = [];
        var i, p;
        if (total <= 7) {
          for (i = 1; i <= total; i++) pages.push(i);
          return pages;
        }
        pages.push(1);
        var start = Math.max(2, current - 1);
        var end = Math.min(total - 1, current + 1);
        if (start > 2) pages.push('…');
        for (p = start; p <= end; p++) pages.push(p);
        if (end < total - 1) pages.push('…');
        pages.push(total);
        return pages;
      },
      esc: esc,
      highlight: highlight,
      pretty: pretty,
      truncate: truncate,
      polarityLabel: polarityLabel,
      polarityKey: polarityKey,
      polarityClass: polarityClass,
      polarityColor: function (p) {
        var c = colors();
        var k = polarityKey(p);
        return k === 'pos' ? c.pos : k === 'neg' ? c.neg : c.muted;
      },
      cloudStyle: App.cloudStyle,
      heatStyle: App.heatStyle
    }
  };
  App.mixin = mixin;

  var themeToggle = {
    name: 'ThemeToggle',
    data: function () {
      return { currentTheme: currentTheme() };
    },
    computed: {
      label: function () {
        return this.currentTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      }
    },
    mounted: function () {
      var self = this;
      this._onTheme = function (ev) {
        self.currentTheme = (ev && ev.detail) || currentTheme();
      };
      window.addEventListener('pr-theme', this._onTheme);
    },
    beforeUnmount: function () {
      if (this._onTheme) window.removeEventListener('pr-theme', this._onTheme);
    },
    methods: {
      toggle: function () {
        this.currentTheme = App.setTheme(this.currentTheme === 'dark' ? 'light' : 'dark');
      }
    },
    template: [
      '<button type="button" class="btn btn-ghost btn-sm btn-circle" @click="toggle" :aria-label="label" :title="label">',
        '<svg v-if="currentTheme === \'dark\'" xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path stroke-linecap="round" d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.33-11.32l1.41-1.41"/></svg>',
        '<svg v-else xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
      '</button>'
    ].join('')
  };
  App.ThemeToggle = themeToggle;

  var siteNav = {
    name: 'SiteNav',
    data: function () {
      return { currentTheme: currentTheme(), menuOpen: false };
    },
    computed: {
      pages: function () { return App.PAGES; },
      activePage: function () { return document.body ? (document.body.dataset.page || '') : ''; },
      isMock: function () {
        return !!(window.SITE_DATA && window.SITE_DATA.meta && window.SITE_DATA.meta.mock);
      }
    },
    mounted: function () {
      var self = this;
      this._onTheme = function (ev) {
        self.currentTheme = (ev && ev.detail) || currentTheme();
      };
      window.addEventListener('pr-theme', this._onTheme);
    },
    beforeUnmount: function () {
      if (this._onTheme) window.removeEventListener('pr-theme', this._onTheme);
    },
    methods: {
      isActive: function (p) {
        var a = this.activePage;
        if (p.key === 'index') return a === 'index' || a === 'title';
        return p.key === a;
      },
      linkClass: function (p) {
        return this.isActive(p)
          ? 'btn btn-sm rounded-full btn-primary'
          : 'btn btn-sm rounded-full btn-ghost';
      },
      toggleTheme: function () {
        this.currentTheme = App.setTheme(this.currentTheme === 'dark' ? 'light' : 'dark');
      },
      themeActionLabel: function () {
        return this.currentTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      }
    },
    template: [
      '<header class="sticky top-0 z-40 border-b border-base-300 bg-base-100">',
        '<nav class="navbar mx-auto min-h-14 max-w-[1400px] gap-2 px-3 sm:px-6" aria-label="Primary">',
          '<div class="navbar-start w-auto flex-1 lg:flex-none">',
            '<a href="index.html" class="btn btn-ghost h-auto min-h-0 px-1 py-1 text-lg font-extrabold tracking-tight sm:text-xl">',
              'Pakistan\'s Best',
            '</a>',
          '</div>',
          '<div class="navbar-center hidden flex-1 justify-center lg:flex">',
            '<div class="flex flex-wrap items-center justify-center gap-1">',
              '<a v-for="p in pages" :key="p.key" :href="p.href" :class="linkClass(p)" :aria-current="isActive(p) ? \'page\' : null">{{ p.label }}</a>',
            '</div>',
          '</div>',
          '<div class="navbar-end w-auto gap-1.5">',
            '<span v-if="isMock" class="badge badge-warning badge-sm font-semibold" title="Design fixture — mock data, not real reviews">MOCK</span>',
            '<theme-toggle></theme-toggle>',
            '<div class="dropdown dropdown-end lg:hidden">',
              '<button type="button" tabindex="0" class="btn btn-outline btn-sm rounded-full" @click="menuOpen = !menuOpen" :aria-expanded="menuOpen ? \'true\' : \'false\'" aria-label="Open analysis menu">',
                'Explore',
                '<svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7"/></svg>',
              '</button>',
              '<ul v-show="menuOpen" tabindex="0" class="menu dropdown-content z-50 mt-2 w-56 rounded-box border border-base-300 bg-base-100 p-2 shadow-lg">',
                '<li v-for="p in pages" :key="p.key">',
                  '<a :href="p.href" @click="menuOpen = false" :class="isActive(p) ? \'active font-semibold\' : \'\'" :aria-current="isActive(p) ? \'page\' : null">{{ p.label }}</a>',
                '</li>',
              '</ul>',
            '</div>',
          '</div>',
        '</nav>',
      '</header>'
    ].join('')
  };
  App.SiteNav = siteNav;

  var siteFooter = {
    name: 'SiteFooter',
    computed: {
      meta: function () { return (window.SITE_DATA && window.SITE_DATA.meta) || {}; },
      pages: function () { return App.PAGES; }
    },
    template: [
      '<footer class="mt-16 border-t border-base-300 bg-base-100">',
        '<div class="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-8 text-sm text-base-content/70 sm:px-6 md:flex-row md:items-center md:justify-between">',
          '<div>',
            '<p class="text-base font-extrabold tracking-tight text-base-content">Pakistan\'s Best</p>',
            '<p class="mt-1 font-serif italic">Pakistani screens, mapped — what viewers say about films and TV dramas.</p>',
            '<p class="mt-2 text-xs">Static site, no backend · every number is computed from <code class="font-mono">web/data.js</code>.</p>',
          '</div>',
          '<div class="text-xs md:text-right">',
            '<div class="flex flex-wrap gap-x-3 gap-y-1 md:justify-end">',
              '<a v-for="p in pages" :key="p.key" :href="p.href" class="link link-hover">{{ p.label }}</a>',
            '</div>',
            '<p class="mt-2">',
              '<span v-if="meta.mock" class="badge badge-warning badge-sm mr-1 font-semibold">MOCK</span>',
              '<span v-else class="badge badge-ghost badge-sm mr-1">CORPUS</span>',
              'generated {{ fmt.datetime(meta.generated_at) }} · schema {{ meta.schema_version || "—" }}',
            '</p>',
          '</div>',
        '</div>',
      '</footer>'
    ].join('')
  };
  App.SiteFooter = siteFooter;

  /* ------------------------------------------------------------------ */
  /* Boot                                                               */
  /* ------------------------------------------------------------------ */

  App.boot = function (options) {
    App.DATA = window.SITE_DATA || null;
    if (!hasPayload()) {
      showBanner(
        'No analysis yet',
        'The file <code class="font-mono font-semibold">web/data.js</code> did not load <code>window.SITE_DATA</code>. ' +
        'Run <code class="font-mono font-semibold">python build_site.py</code> (or <code class="font-mono font-semibold">python build_site.py --mock</code> ' +
        'for the design fixture) and reload this page.'
      );
      return null;
    }
    if (typeof Vue === 'undefined') {
      showBanner(
        'Vue failed to load',
        'The Vue 3 CDN script could not be loaded. Check the internet connection (CDNs are the only external requests) and reload.'
      );
      return null;
    }
    setupChartDefaults();
    hookTheme();
    var app = Vue.createApp(options);
    app.component('site-nav', siteNav);
    app.component('site-footer', siteFooter);
    app.component('theme-toggle', themeToggle);
    app.mixin(mixin);
    app.config.globalProperties.App = App;
    app.config.globalProperties.fmt = fmt;
    try {
      return app.mount('#app');
    } catch (err) {
      showBanner('Page failed to render', esc(err && err.message ? err.message : String(err)));
      if (window.console && console.error) console.error(err);
      return null;
    }
  };
})();
