/* BlackAngelSK.github.io — lightweight client-side i18n engine.
 *
 * Translations live in locales.js (window.I18N_LOCALES).
 * Mark up translatable content with:
 *   data-i18n="key"                     → replaces textContent
 *   data-i18n-html="key"                → replaces innerHTML (trusted dictionaries only)
 *   data-i18n-attr="attr:key;attr:key"  → sets attributes (e.g. placeholder / title / aria-label)
 *
 * The language picker is injected into every element with [data-lang-switcher].
 * The chosen language is stored in localStorage (key: bas-lang) and can be
 * forced with ?lang=xx. If nothing is stored, navigator.languages is used.
 *
 * Public API: window.I18n = { lang, supported, names, t, apply, setLang, onChange }
 * A window "i18n:change" CustomEvent is dispatched after every language change
 * (including the initial apply) so page scripts can re-render dynamic text.
 */
(function () {
  'use strict';

  var STORAGE_KEY = 'bas-lang';
  var DEFAULT_LANG = 'en';
  var SUPPORTED = ['en', 'sk', 'cs', 'pl', 'hu', 'de', 'fr', 'es', 'it', 'ru'];
  var NAMES = {
    en: 'English',
    sk: 'Slovenčina',
    cs: 'Čeština',
    pl: 'Polski',
    hu: 'Magyar',
    de: 'Deutsch',
    fr: 'Français',
    es: 'Español',
    it: 'Italiano',
    ru: 'Русский'
  };
  var LOCALES = window.I18N_LOCALES || {};
  var current = DEFAULT_LANG;
  var pluralRules = {};
  var listeners = [];

  function normalize(code) {
    if (!code) return '';
    var c = String(code).toLowerCase().split(/[-_]/)[0];
    return SUPPORTED.indexOf(c) !== -1 ? c : '';
  }

  function readStored() {
    try {
      return normalize(window.localStorage.getItem(STORAGE_KEY));
    } catch (e) {
      return '';
    }
  }

  function store(code) {
    try {
      window.localStorage.setItem(STORAGE_KEY, code);
    } catch (e) { /* storage disabled — language simply is not remembered */ }
  }

  function queryLang() {
    try {
      var m = /[?&]lang=([^&#]+)/.exec(window.location.search);
      return m ? normalize(decodeURIComponent(m[1])) : '';
    } catch (e) {
      return '';
    }
  }

  function detect() {
    var fromQuery = queryLang();
    if (fromQuery) return fromQuery;
    var stored = readStored();
    if (stored) return stored;
    var list = (navigator.languages && navigator.languages.length)
      ? navigator.languages
      : [navigator.language || ''];
    for (var i = 0; i < list.length; i++) {
      var n = normalize(list[i]);
      if (n) return n;
    }
    return DEFAULT_LANG;
  }

  function pluralCategory(n) {
    try {
      var pr = pluralRules[current] || (pluralRules[current] = new Intl.PluralRules(current));
      return pr.select(n);
    } catch (e) {
      return n === 1 ? 'one' : 'other';
    }
  }

  function lookup(key) {
    var dict = LOCALES[current] || {};
    var value = dict[key];
    if (value === undefined) {
      var fallback = LOCALES[DEFAULT_LANG] || {};
      value = fallback[key];
    }
    return value;
  }

  function t(key, vars) {
    var value = lookup(key);
    if (value === undefined) return key;
    if (value && typeof value === 'object') {
      var n = (vars && typeof vars.n === 'number') ? vars.n : 0;
      value = value[pluralCategory(n)] || value.other || value[Object.keys(value)[0]] || key;
    }
    if (vars) {
      value = String(value).replace(/\{(\w+)\}/g, function (match, name) {
        return (vars[name] !== undefined && vars[name] !== null) ? String(vars[name]) : match;
      });
    }
    return String(value);
  }

  function applyAttr(el, spec) {
    var pairs = String(spec).split(';');
    for (var i = 0; i < pairs.length; i++) {
      var pair = pairs[i].trim();
      if (!pair) continue;
      var sep = pair.indexOf(':');
      if (sep < 1) continue;
      var attr = pair.slice(0, sep).trim();
      var key = pair.slice(sep + 1).trim();
      if (lookup(key) !== undefined) el.setAttribute(attr, t(key));
    }
  }

  function apply(root) {
    var scope = root && root.querySelectorAll ? root : document;
    var i, el;

    var nodes = scope.querySelectorAll('[data-i18n]');
    for (i = 0; i < nodes.length; i++) {
      el = nodes[i];
      var key = el.getAttribute('data-i18n');
      if (key && lookup(key) !== undefined) el.textContent = t(key);
    }

    nodes = scope.querySelectorAll('[data-i18n-html]');
    for (i = 0; i < nodes.length; i++) {
      el = nodes[i];
      var htmlKey = el.getAttribute('data-i18n-html');
      if (htmlKey && lookup(htmlKey) !== undefined) el.innerHTML = t(htmlKey);
    }

    nodes = scope.querySelectorAll('[data-i18n-attr]');
    for (i = 0; i < nodes.length; i++) {
      applyAttr(nodes[i], nodes[i].getAttribute('data-i18n-attr'));
    }

    document.documentElement.setAttribute('lang', current);

    var selects = document.querySelectorAll('.lang-switcher__select');
    for (i = 0; i < selects.length; i++) {
      selects[i].value = current;
      selects[i].setAttribute('aria-label', t('lang.label'));
      selects[i].setAttribute('title', t('lang.label'));
    }

    updateHreflang();
  }

  function updateHreflang() {
    var head = document.head;
    if (!head) return;
    var base = window.location.href.split('#')[0].split('?')[0];
    var existing = head.querySelectorAll('link[data-i18n-hreflang]');
    for (var i = 0; i < existing.length; i++) existing[i].remove();
    var add = function (hreflang, href) {
      var link = document.createElement('link');
      link.rel = 'alternate';
      link.hreflang = hreflang;
      link.href = href;
      link.setAttribute('data-i18n-hreflang', '');
      head.appendChild(link);
    };
    for (var j = 0; j < SUPPORTED.length; j++) {
      add(SUPPORTED[j], base + '?lang=' + SUPPORTED[j]);
    }
    add('x-default', base);
  }

  function buildSwitchers() {
    var hosts = document.querySelectorAll('[data-lang-switcher]');
    for (var i = 0; i < hosts.length; i++) {
      var host = hosts[i];
      if (host.querySelector('.lang-switcher__select')) continue;
      var select = document.createElement('select');
      select.className = 'lang-switcher__select';
      select.id = 'lang-select-' + i;
      select.setAttribute('data-i18n-skip', '');
      for (var j = 0; j < SUPPORTED.length; j++) {
        var code = SUPPORTED[j];
        var option = document.createElement('option');
        option.value = code;
        option.lang = code;
        option.textContent = NAMES[code];
        select.appendChild(option);
      }
      select.value = current;
      select.addEventListener('change', function (event) {
        setLang(event.target.value);
      });
      host.appendChild(select);
    }
  }

  function emit() {
    var detail = { lang: current };
    var event;
    try {
      event = new CustomEvent('i18n:change', { detail: detail });
    } catch (e) {
      event = document.createEvent('CustomEvent');
      event.initCustomEvent('i18n:change', false, false, detail);
    }
    window.dispatchEvent(event);
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](current); } catch (err) { /* listener must not break the rest */ }
    }
  }

  function setLang(code) {
    var next = normalize(code) || DEFAULT_LANG;
    if (next !== current) {
      current = next;
      store(current);
    }
    apply(document);
    emit();
  }

  function init() {
    current = detect();
    store(current);
    buildSwitchers();
    apply(document);
    emit();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  window.I18n = {
    get lang() { return current; },
    supported: SUPPORTED.slice(),
    names: NAMES,
    t: t,
    apply: apply,
    setLang: setLang,
    onChange: function (fn) { if (typeof fn === 'function') listeners.push(fn); }
  };
})();
