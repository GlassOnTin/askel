// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Internationalisation (i18n) catalog and locale selection for Askel.
//!
//! Ships 12 languages matching Haven and Mutiny: English (`en`, source) plus
//! Arabic (`ar`, RTL), Bengali (`bn`), German (`de`), Spanish (`es`),
//! French (`fr`), Hindi (`hi`), Japanese (`ja`), Korean (`ko`),
//! Portuguese (`pt`), Russian (`ru`), and Chinese Simplified (`zh`).
//!
//! Catalogs live in `locales/<code>.json` and are embedded at compile time so a
//! standalone `askel` binary always carries every translation with zero runtime
//! filesystem dependencies.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocaleInfo {
    pub code: &'static str,
    pub native_name: &'static str,
    pub rtl: bool,
}

/// All 12 shipped locales in stable display order (English first, then
/// alphabetical by ISO 639-1 code). Matches Haven's shipped locale set.
pub const SUPPORTED_LOCALES: &[LocaleInfo] = &[
    LocaleInfo {
        code: "en",
        native_name: "English",
        rtl: false,
    },
    LocaleInfo {
        code: "ar",
        native_name: "Arabic · العربية",
        rtl: true,
    },
    LocaleInfo {
        code: "bn",
        native_name: "Bengali · বাংলা",
        rtl: false,
    },
    LocaleInfo {
        code: "de",
        native_name: "German · Deutsch",
        rtl: false,
    },
    LocaleInfo {
        code: "es",
        native_name: "Spanish · Español",
        rtl: false,
    },
    LocaleInfo {
        code: "fr",
        native_name: "French · Français",
        rtl: false,
    },
    LocaleInfo {
        code: "hi",
        native_name: "Hindi · हिन्दी",
        rtl: false,
    },
    LocaleInfo {
        code: "ja",
        native_name: "Japanese · 日本語",
        rtl: false,
    },
    LocaleInfo {
        code: "ko",
        native_name: "Korean · 한국어",
        rtl: false,
    },
    LocaleInfo {
        code: "pt",
        native_name: "Portuguese · Português",
        rtl: false,
    },
    LocaleInfo {
        code: "ru",
        native_name: "Russian · Русский",
        rtl: false,
    },
    LocaleInfo {
        code: "zh",
        native_name: "Chinese (Simplified) · 简体中文",
        rtl: false,
    },
];

const RAW_CATALOGS: [(&str, &str); 12] = [
    ("en", include_str!("../../../locales/en.json")),
    ("ar", include_str!("../../../locales/ar.json")),
    ("bn", include_str!("../../../locales/bn.json")),
    ("de", include_str!("../../../locales/de.json")),
    ("es", include_str!("../../../locales/es.json")),
    ("fr", include_str!("../../../locales/fr.json")),
    ("hi", include_str!("../../../locales/hi.json")),
    ("ja", include_str!("../../../locales/ja.json")),
    ("ko", include_str!("../../../locales/ko.json")),
    ("pt", include_str!("../../../locales/pt.json")),
    ("ru", include_str!("../../../locales/ru.json")),
    ("zh", include_str!("../../../locales/zh.json")),
];

struct CatalogStore {
    /// Indexed by position in `SUPPORTED_LOCALES`.
    tables: Vec<HashMap<String, String>>,
}

static STORE: OnceLock<CatalogStore> = OnceLock::new();
/// Active locale index into `SUPPORTED_LOCALES` (0 = `"en"`).
static ACTIVE_IDX: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
std::thread_local! {
    /// Isolates `cargo test` worker threads so concurrent CLI/UI tests never
    /// clobber a locale-switching test (or vice versa).
    static TEST_ACTIVE_IDX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn current_idx() -> usize {
    #[cfg(test)]
    {
        TEST_ACTIVE_IDX.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        ACTIVE_IDX.load(Ordering::Relaxed)
    }
}

fn set_current_idx(idx: usize) {
    ACTIVE_IDX.store(idx, Ordering::Relaxed);
    #[cfg(test)]
    TEST_ACTIVE_IDX.with(|c| c.set(idx));
}

fn store() -> &'static CatalogStore {
    STORE.get_or_init(|| {
        let mut tables = Vec::with_capacity(RAW_CATALOGS.len());
        for (code, raw) in RAW_CATALOGS {
            let map: HashMap<String, String> = serde_json::from_str(raw)
                .unwrap_or_else(|err| panic!("invalid locale catalog locales/{code}.json: {err}"));
            tables.push(map);
        }
        CatalogStore { tables }
    })
}

/// Normalize a POSIX/BCP-47 locale string (e.g. `zh_CN.UTF-8`, `pt-BR`,
/// `ar_EG@latin`) into one of Askel's 12 supported locale codes.
pub fn parse_locale_code(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let first = trimmed.split(':').next().unwrap_or(trimmed).trim();
    let base = first
        .split('.')
        .next()
        .unwrap_or(first)
        .split('@')
        .next()
        .unwrap_or(first);
    let lower = base.to_ascii_lowercase();
    if lower == "c" || lower == "posix" {
        return Some("en");
    }
    let lang = lower.split(['_', '-']).next().unwrap_or(lower.as_str());
    SUPPORTED_LOCALES
        .iter()
        .find(|info| info.code == lang)
        .map(|info| info.code)
}

/// Detect the system UI locale from `ASKEL_LANG`, `LC_ALL`, `LC_MESSAGES`,
/// `LANG`, or `LANGUAGE`, falling back to `"en"`.
pub fn detect_system_locale() -> &'static str {
    if let Ok(val) = crate::askel_env("LANG") {
        if !val.trim().is_empty() {
            if let Some(code) = parse_locale_code(&val) {
                return code;
            }
        }
    }
    for var in ["LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"] {
        if let Ok(val) = std::env::var(var) {
            if !val.trim().is_empty() {
                if let Some(code) = parse_locale_code(&val) {
                    return code;
                }
            }
        }
    }
    "en"
}

fn index_of(code: &str) -> usize {
    SUPPORTED_LOCALES
        .iter()
        .position(|info| info.code == code)
        .unwrap_or(0)
}

/// Initialize the active locale from the environment (`"auto"`).
pub fn init_from_env() -> &'static str {
    set_language_pref("auto")
}

/// Apply a language preference (`"auto"` or a locale code such as `"ja"`,
/// `"ar"`, `"zh"`). Returns `Err` if a non-`"auto"` code is unrecognized.
pub fn try_set_language_pref(pref: &str) -> Result<&'static str, String> {
    let trimmed = pref.trim();
    let code = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        detect_system_locale()
    } else {
        parse_locale_code(trimmed).ok_or_else(|| {
            let codes: Vec<&str> = SUPPORTED_LOCALES.iter().map(|l| l.code).collect();
            format!(
                "unknown locale '{}' (supported: auto, {})",
                trimmed,
                codes.join(", ")
            )
        })?
    };
    let idx = index_of(code);
    set_current_idx(idx);
    Ok(SUPPORTED_LOCALES[idx].code)
}

/// Apply a language preference (`"auto"` or a locale code), falling back to `"en"`.
pub fn set_language_pref(pref: &str) -> &'static str {
    try_set_language_pref(pref).unwrap_or_else(|_| {
        set_current_idx(0);
        "en"
    })
}

/// Currently active locale code (e.g. `"en"`, `"ja"`, `"ar"`).
pub fn active_locale() -> &'static str {
    SUPPORTED_LOCALES[current_idx()].code
}

/// Active locale metadata (`code`, `native_name`, `rtl`).
pub fn active_locale_info() -> LocaleInfo {
    SUPPORTED_LOCALES[current_idx()]
}

/// True when the active locale is right-to-left (Arabic).
pub fn is_rtl() -> bool {
    SUPPORTED_LOCALES[current_idx()].rtl
}

/// HTML `dir` attribute value (`"rtl"` or `"ltr"`) for the active locale.
pub fn html_dir() -> &'static str {
    if is_rtl() {
        "rtl"
    } else {
        "ltr"
    }
}

/// Format a compact 12-locale table marking the currently active locale with `*`.
pub fn format_locales_list() -> String {
    let cur = active_locale();
    let mut out = format!("{}\n", crate::i18n::tr_fmt("cli_lang_header", &[("active", cur)]));
    for info in SUPPORTED_LOCALES {
        let mark = if info.code == cur { "*" } else { " " };
        let dir_tag = if info.rtl { " (RTL)" } else { "" };
        out.push_str(&format!(
            "  {mark} {:<4} {}{dir_tag}\n",
            info.code, info.native_name
        ));
    }
    out
}

/// Look up a translated UI string by key, falling back to English if absent.
pub fn tr(key: &str) -> &'static str {
    let s = store();
    let idx = current_idx();
    if let Some(val) = s.tables.get(idx).and_then(|t| t.get(key)) {
        return val.as_str();
    }
    if let Some(val) = s.tables[0].get(key) {
        return val.as_str();
    }
    ""
}

/// Look up a translated template and substitute `{name}` placeholders.
pub fn tr_fmt(key: &str, args: &[(&str, &str)]) -> String {
    let mut out = tr(key).to_owned();
    for (name, val) in args {
        let token = format!("{{{name}}}");
        out = out.replace(&token, val);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn extract_placeholders(text: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                if let Some(end) = text[i + 1..].find('}') {
                    let name = &text[i + 1..i + 1 + end];
                    if !name.is_empty()
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    {
                        out.insert(name.to_owned());
                        i += end + 2;
                        continue;
                    }
                }
            }
            i += 1;
        }
        out
    }

    #[test]
    fn all_12_locales_have_complete_key_and_placeholder_parity() {
        let s = store();
        assert_eq!(s.tables.len(), SUPPORTED_LOCALES.len());
        let en = &s.tables[0];
        assert!(!en.is_empty(), "English catalog must not be empty");
        for (idx, info) in SUPPORTED_LOCALES.iter().enumerate().skip(1) {
            let tbl = &s.tables[idx];
            for (k, en_val) in en {
                let loc_val = tbl
                    .get(k)
                    .unwrap_or_else(|| panic!("locale '{}' is missing key '{}'", info.code, k));
                assert!(
                    !loc_val.trim().is_empty(),
                    "locale '{}' has empty value for '{}'",
                    info.code,
                    k
                );
                assert_eq!(
                    extract_placeholders(en_val),
                    extract_placeholders(loc_val),
                    "placeholder mismatch for key '{}' in locale '{}'",
                    k,
                    info.code
                );
            }
            for k in tbl.keys() {
                assert!(
                    en.contains_key(k),
                    "locale '{}' has extra unknown key '{}'",
                    info.code,
                    k
                );
            }
        }
    }

    #[test]
    fn locale_parsing_and_switching_work_including_rtl() {
        assert_eq!(parse_locale_code("en_US.UTF-8"), Some("en"));
        assert_eq!(parse_locale_code("zh_CN.UTF-8"), Some("zh"));
        assert_eq!(parse_locale_code("zh-Hans"), Some("zh"));
        assert_eq!(parse_locale_code("pt_BR"), Some("pt"));
        assert_eq!(parse_locale_code("ar_EG.UTF-8"), Some("ar"));
        assert_eq!(parse_locale_code("C.UTF-8"), Some("en"));
        assert_eq!(parse_locale_code("xx_YY"), None);

        assert_eq!(set_language_pref("ar"), "ar");
        assert!(is_rtl());
        assert_eq!(html_dir(), "rtl");
        assert_ne!(tr("ui_col_description"), "Description");

        assert_eq!(set_language_pref("ja"), "ja");
        assert!(!is_rtl());
        assert_eq!(html_dir(), "ltr");
        assert_ne!(tr("ui_col_description"), "Description");

        assert!(try_set_language_pref("zz").is_err());

        // Restore English for any subsequent tests on this thread.
        assert_eq!(set_language_pref("en"), "en");
        assert!(!is_rtl());
        assert_eq!(tr("ui_col_description"), "Description");
    }
}
