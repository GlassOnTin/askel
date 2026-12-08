/* Askel translation contribution page.
 * Browses docs/i18n/strings.json and hands off edits to GitHub's own
 * editor / fork / PR flow (GitHub handles auth). No backend, no secrets.
 * Ported from Haven and Mutiny's docs/i18n/translate.js for JSON locale catalogs. */
(function () {
  "use strict";

  var REPO = "GlassOnTin/askel", BRANCH = "main", RENDER_CAP = 800;

  var LOCALE_NAMES = {
    ar: "Arabic · العربية", bn: "Bengali · বাংলা", de: "German · Deutsch",
    es: "Spanish · Español", fr: "French · Français", hi: "Hindi · हिन्दी",
    ja: "Japanese · 日本語", ko: "Korean · 한국어", pt: "Portuguese · Português",
    ru: "Russian · Русский", zh: "Chinese (Simplified) · 简体中文"
  };

  var data = null;
  var total = 0;
  var index = {};           // key -> stringObj
  var edits = {};           // code -> { key -> value }

  function el(tag, props, kids) {
    var n = document.createElement(tag);
    if (props) for (var k in props) {
      if (k === "class") n.className = props[k];
      else if (k === "text") n.textContent = props[k];
      else if (k in n) n[k] = props[k];
      else n.setAttribute(k, props[k]);
    }
    (kids || []).forEach(function (c) {
      if (c != null) n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return n;
  }
  function $(id) { return document.getElementById(id); }

  function localeOf() {
    var sel = $("tr-locale").value;
    if (sel === "__new__") return ($("tr-newcode").value || "").trim().toLowerCase();
    return sel;
  }
  function isNewLocale(code) { return !data.locales.includes(code); }

  function completeness(code) {
    if (!code || isNewLocale(code)) return { done: 0, total: total };
    var done = 0;
    data.modules.forEach(function (m) {
      m.strings.forEach(function (s) { if (code in s.t) done++; });
    });
    return { done: done, total: total };
  }
  function moduleCompleteness(m, code) {
    if (isNewLocale(code)) return { done: 0, total: m.strings.length };
    var done = 0;
    m.strings.forEach(function (s) { if (code in s.t) done++; });
    return { done: done, total: m.strings.length };
  }

  function originalValue(name, code) {
    var s = index[name];
    return (s && s.t && s.t[code]) || "";
  }
  function currentValue(name, code) {
    if (edits[code] && (name in edits[code])) return edits[code][name];
    return originalValue(name, code);
  }
  function onEdit(name, code, value, row) {
    if (!code) return;
    var orig = originalValue(name, code);
    edits[code] = edits[code] || {};
    if (value === orig) {
      delete edits[code][name];
      row.classList.remove("tr-changed");
    } else {
      edits[code][name] = value;
      row.classList.add("tr-changed");
    }
    updateCounter();
  }
  function countChanges(code) {
    return edits[code] ? Object.keys(edits[code]).length : 0;
  }
  function updateCounter() {
    var code = localeOf(), n = countChanges(code), btn = $("tr-propose");
    btn.textContent = "Propose " + n + " change" + (n === 1 ? "" : "s");
    btn.disabled = n === 0 || !code;
  }

  function isUntranslated(s, code) { return isNewLocale(code) || !(code in s.t); }
  function matches(s, module, q) {
    if (!q) return true;
    return s.name.toLowerCase().indexOf(q) >= 0 ||
           s.en.toLowerCase().indexOf(q) >= 0 ||
           module.toLowerCase().indexOf(q) >= 0;
  }

  function buildRow(s, code) {
    var multiline = s.en.length > 52 || s.en.indexOf("\n") >= 0;
    var input = el(multiline ? "textarea" : "input",
      { class: "tr-input", value: currentValue(s.name, code) });
    if (code && code.indexOf("ar") === 0) input.dir = "rtl";
    var meta = el("div", { class: "tr-meta" },
      [el("code", { class: "tr-name", text: s.name })].concat(
        (s.args || []).map(function (a) { return el("span", { class: "tr-arg", text: a }); })));
    var row = el("div", { class: "tr-row" },
      [meta, el("div", { class: "tr-en", text: s.en }), input]);
    if (edits[code] && (s.name in edits[code])) row.classList.add("tr-changed");
    input.addEventListener("input", function () { onEdit(s.name, code, input.value, row); });
    return row;
  }

  function render() {
    var code = localeOf();
    var list = $("tr-list"), status = $("tr-status");
    list.textContent = "";
    if (!code) { status.textContent = "Pick a language to begin."; status.hidden = false; return; }

    var q = ($("tr-search").value || "").trim().toLowerCase();
    var modFilter = $("tr-module").value;
    var onlyUntr = $("tr-untranslated").checked;
    var shown = 0, capped = false;

    data.modules.forEach(function (m) {
      if (capped) return;
      if (modFilter && m.module !== modFilter) return;
      var picks = m.strings.filter(function (s) {
        return matches(s, m.module, q) && (!onlyUntr || isUntranslated(s, code));
      });
      if (!picks.length) return;

      var mc = moduleCompleteness(m, code);
      list.appendChild(el("div", { class: "tr-modhead" }, [
        el("code", { text: m.module }),
        el("span", { class: "tr-modpct", text: mc.done + " / " + mc.total + " translated" })
      ]));

      for (var i = 0; i < picks.length; i++) {
        if (shown >= RENDER_CAP) { capped = true; break; }
        list.appendChild(buildRow(picks[i], code));
        shown++;
      }
    });

    if (!shown) {
      status.textContent = onlyUntr
        ? "All strings are translated - uncheck \"Only untranslated\" to review or improve existing strings."
        : "No strings match your filter.";
      status.hidden = false;
    } else if (capped) {
      status.textContent = "Showing the first " + RENDER_CAP + " strings - use search or section filter.";
      status.hidden = false;
    } else {
      status.hidden = true;
    }
  }

  function updateProgress() {
    var code = localeOf(), wrap = $("tr-progress");
    if (!code) { wrap.hidden = true; return; }
    var c = completeness(code), pct = c.total ? Math.round(100 * c.done / c.total) : 0;
    wrap.hidden = false;
    $("tr-bar-fill").style.width = pct + "%";
    $("tr-progress-label").textContent =
      pct + "% - " + c.done + " / " + c.total +
      (isNewLocale(code) ? " (new language)" : " translated");
  }

  function buildCatalogJson(code) {
    var out = {};
    var keys = Object.keys(index).sort();
    keys.forEach(function (k) {
      var val = currentValue(k, code);
      if (val) out[k] = val;
    });
    return JSON.stringify(out, null, 2) + "\n";
  }

  function propose() {
    var code = localeOf(); if (!code) return;
    var path = "locales/" + code + ".json";
    var content = buildCatalogJson(code);
    var body = $("tr-modal-body"); body.textContent = "";
    var card = el("div", { class: "tr-card" }, [el("h3", {}, [el("code", { text: path })])]);
    var ta = el("textarea", { class: "tr-out", readonly: true, rows: 16, value: content });
    card.appendChild(ta);
    var actions = el("div", { class: "tr-card-actions" });
    var copy = el("button", { class: "tr-copy", text: "Copy" });
    copy.addEventListener("click", function () {
      navigator.clipboard.writeText(content).then(function () {
        copy.textContent = "Copied!";
        setTimeout(function () { copy.textContent = "Copy"; }, 1500);
      });
    });
    var url = isNewLocale(code)
      ? "https://github.com/" + REPO + "/new/" + BRANCH + "?filename=" + encodeURIComponent(path)
      : "https://github.com/" + REPO + "/edit/" + BRANCH + "/" + path;
    var label = isNewLocale(code) ? "Create file on GitHub" : "Open in GitHub editor";
    actions.appendChild(copy);
    actions.appendChild(el("a", { class: "tr-open", href: url, target: "_blank", rel: "noopener", text: label }));
    card.appendChild(actions);
    body.appendChild(card);
    $("tr-modal").hidden = false;
  }

  function init() {
    var sel = $("tr-locale");
    sel.appendChild(el("option", { value: "", text: "Select a language…" }));
    data.locales.forEach(function (loc) {
      sel.appendChild(el("option", { value: loc, text: LOCALE_NAMES[loc] || loc }));
    });
    sel.appendChild(el("option", { value: "__new__", text: "+ Add a new language…" }));

    var ms = $("tr-module");
    data.modules.forEach(function (m) {
      ms.appendChild(el("option", { value: m.module, text: m.module }));
    });

    function onLocaleChange() {
      $("tr-newlang").hidden = sel.value !== "__new__";
      var code = localeOf();
      $("tr-filters").hidden = !code;
      $("tr-actionbar").hidden = !code;
      updateProgress(); updateCounter(); render();
    }
    sel.addEventListener("change", onLocaleChange);
    $("tr-newcode").addEventListener("input", function () { updateProgress(); updateCounter(); render(); });
    $("tr-search").addEventListener("input", render);
    $("tr-module").addEventListener("change", render);
    $("tr-untranslated").addEventListener("change", render);
    $("tr-propose").addEventListener("click", propose);
    $("tr-modal-close").addEventListener("click", function () { $("tr-modal").hidden = true; });
    $("tr-modal").addEventListener("click", function (ev) { if (ev.target === $("tr-modal")) $("tr-modal").hidden = true; });

    $("tr-status").textContent = "Pick a language to begin.";
    $("tr-status").hidden = false;
  }

  fetch("i18n/strings.json")
    .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(function (json) {
      data = json;
      data.modules.forEach(function (m) {
        m.strings.forEach(function (s) { index[s.name] = s; total++; });
      });
      init();
    })
    .catch(function (err) {
      $("tr-status").textContent = "Failed to load strings.json: " + err.message;
    });
})();
