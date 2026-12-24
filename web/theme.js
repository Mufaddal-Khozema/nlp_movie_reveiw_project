/* theme.js — classic head script loaded right after the Tailwind Play CDN.
 *
 * Runs before paint and:
 *   1. configures Tailwind's font families (Bricolage Grotesque + Newsreader);
 *   2. resolves the active theme (saved `pr-theme` choice, else the OS
 *      `prefers-color-scheme`) and writes the custom daisyUI tokens as inline
 *      CSS variables on <html> (inline variables override daisyUI's built-in
 *      [data-theme] rules, so there is no stylesheet and no flash);
 *   3. exposes window.PRTheme for the toggle in common.js.
 *
 * daisyUI 4 colour tokens are OKLCH triplets ("L% C H"), so the brand
 * palette is converted once, here, and never hard-coded again in pages.
 */
(function () {
  'use strict';

  var root = document.documentElement;
  var STORAGE_KEY = 'pr-theme';
  var THEMES = {
    light: {
      oklch: {
        '--p': '19.91% 0.0183 300.00',
        '--pc': '96.68% 0.0057 308.40',
        '--b1': '100.00% 0.0000 89.88',
        '--b2': '96.68% 0.0057 308.40',
        '--b3': '88.66% 0.0171 304.78',
        '--bc': '19.91% 0.0183 300.00',
        '--n': '49.40% 0.0292 300.54',
        '--nc': '96.68% 0.0057 308.40',
        '--a': '60.02% 0.1038 184.70',
        '--ac': '100.00% 0.0000 89.88',
        '--s': '57.03% 0.0987 184.04',
        '--sc': '100.00% 0.0000 89.88',
        '--w': '70.74% 0.1564 66.97',
        '--wc': '19.91% 0.0183 300.00',
        '--er': '57.85% 0.2138 2.83',
        '--erc': '100.00% 0.0000 89.88',
        '--in': '54.61% 0.2152 262.88',
        '--inc': '100.00% 0.0000 89.88'
      },
      hex: {
        '--bg': '#f5f3f7',
        '--panel': '#ffffff',
        '--ink': '#17141d',
        '--mute': '#645e70',
        '--line': '#dcd7e3',
        '--pos': '#0d8a7e',
        '--neg': '#d6246e',
        '--c0': '#e11d74',
        '--c1': '#e08a00',
        '--c2': '#0d9488',
        '--c3': '#7c3aed',
        '--c4': '#2563eb',
        '--c5': '#ea580c'
      },
      info: '#2563eb'
    },
    dark: {
      oklch: {
        '--p': '95.40% 0.0124 301.28',
        '--pc': '15.69% 0.0191 294.28',
        '--b1': '19.94% 0.0300 295.81',
        '--b2': '15.69% 0.0191 294.28',
        '--b3': '28.55% 0.0492 295.02',
        '--bc': '95.40% 0.0124 301.28',
        '--n': '70.62% 0.0340 299.42',
        '--nc': '15.69% 0.0191 294.28',
        '--a': '70.90% 0.1592 293.54',
        '--ac': '15.69% 0.0191 294.28',
        '--s': '78.45% 0.1325 181.91',
        '--sc': '15.69% 0.0191 294.28',
        '--w': '83.69% 0.1644 84.43',
        '--wc': '15.69% 0.0191 294.28',
        '--er': '70.61% 0.2050 359.17',
        '--erc': '15.69% 0.0191 294.28',
        '--in': '71.37% 0.1434 254.62',
        '--inc': '15.69% 0.0191 294.28'
      },
      hex: {
        '--bg': '#0d0b14',
        '--panel': '#171322',
        '--ink': '#f1eef7',
        '--mute': '#a39cb3',
        '--line': '#2c2540',
        '--pos': '#2dd4bf',
        '--neg': '#ff5c9d',
        '--c0': '#ff4d9d',
        '--c1': '#fbbf24',
        '--c2': '#2dd4bf',
        '--c3': '#a78bfa',
        '--c4': '#60a5fa',
        '--c5': '#fb923c'
      },
      info: '#60a5fa'
    }
  };

  var SHAPE = {
    '--rounded-box': '1rem',
    '--rounded-btn': '9999px',
    '--rounded-badge': '9999px',
    '--animation-btn': '0',
    '--animation-input': '0',
    '--btn-focus-scale': '1',
    '--border-btn': '1px',
    '--tab-border': '1px',
    '--tab-radius': '0.5rem'
  };

  /* ---- Tailwind Play CDN config (fonts) -------------------------------- */
  if (window.tailwind) {
    try {
      window.tailwind.config = {
        theme: {
          extend: {
            fontFamily: {
              sans: ['"Bricolage Grotesque"', 'system-ui', 'sans-serif'],
              serif: ['Newsreader', 'Georgia', 'serif']
            }
          }
        }
      };
    } catch (e) { /* Play CDN absent (offline) — tokens still apply */ }
  }

  /* ---- theme resolution ------------------------------------------------- */
  function readSaved() {
    try {
      var v = window.localStorage.getItem(STORAGE_KEY);
      return v === 'light' || v === 'dark' ? v : null;
    } catch (e) {
      return null;
    }
  }

  function systemTheme() {
    try {
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    } catch (e) {
      return 'light';
    }
  }

  function normalize(theme) {
    return theme === 'dark' ? 'dark' : 'light';
  }

  function apply(theme) {
    var t = normalize(theme);
    var set = THEMES[t];
    var style = root.style;
    // data-theme stays the single switch; inline variables carry the brand.
    root.setAttribute('data-theme', t);
    style.colorScheme = t;
    Object.keys(SHAPE).forEach(function (k) { style.setProperty(k, SHAPE[k]); });
    Object.keys(set.oklch).forEach(function (k) { style.setProperty(k, set.oklch[k]); });
    Object.keys(set.hex).forEach(function (k) { style.setProperty(k, set.hex[k]); });
    style.setProperty('--chart-info', set.info);
    return t;
  }

  var current = apply(readSaved() || systemTheme());

  function set(theme, options) {
    var opts = options || {};
    var t = apply(theme);
    current = t;
    if (opts.persist !== false) {
      try { window.localStorage.setItem(STORAGE_KEY, t); } catch (e) { /* storage may be blocked */ }
    }
    try {
      window.dispatchEvent(new CustomEvent('pr-theme', { detail: t }));
    } catch (e) { /* older engines */ }
    return t;
  }

  function toggle() {
    return set(current === 'dark' ? 'light' : 'dark');
  }

  // Follow OS changes only while the visitor has not chosen a theme manually.
  try {
    if (window.matchMedia) {
      var mq = window.matchMedia('(prefers-color-scheme: dark)');
      var onChange = function (ev) {
        if (readSaved()) return;
        var t = ev.matches ? 'dark' : 'light';
        if (t === current) return;
        current = apply(t);
        try { window.dispatchEvent(new CustomEvent('pr-theme', { detail: t })); } catch (e) { /* ignore */ }
      };
      if (mq.addEventListener) mq.addEventListener('change', onChange);
      else if (mq.addListener) mq.addListener(onChange);
    }
  } catch (e) { /* ignore */ }

  window.PRTheme = {
    STORAGE_KEY: STORAGE_KEY,
    THEMES: THEMES,
    current: function () { return current; },
    set: set,
    toggle: toggle,
    apply: apply
  };
})();
