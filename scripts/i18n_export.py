#!/usr/bin/env python3
"""Export every Askel UI/CLI string (English source + all 11 translations) into
docs/i18n/strings.json for the static GitHub Pages translation contribution page.

Mirrors Haven and Mutiny's scripts/i18n_export.py. Output is deterministic so CI
can regenerate and verify `git diff --exit-code -- docs/i18n/strings.json`.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCALES_DIR = REPO / "locales"
OUT = REPO / "docs" / "i18n" / "strings.json"
LOCALES = ["ar", "bn", "de", "es", "fr", "hi", "ja", "ko", "pt", "ru", "zh"]
ARG_RE = re.compile(r"\{[A-Za-z0-9_]+\}")

PREFIX_GROUPS = [
    ("cli_help_", "CLI Help"),
    ("cli_lang_", "Language Switcher"),
    ("repl_", "Interactive Session & REPL"),
    ("onboard_", "Model Onboarding Hints"),
    ("doctor_", "Doctor Readiness Tiers"),
    ("tour_", "Zero-Model Capability Tour"),
    ("ui_", "Loopback WASIp2 Web UI"),
]


def group_for(key: str) -> str:
    for prefix, label in PREFIX_GROUPS:
        if key.startswith(prefix):
            return label
    return "General"


def main() -> int:
    en = json.loads((LOCALES_DIR / "en.json").read_text(encoding="utf-8"))
    translations = {
        loc: json.loads((LOCALES_DIR / f"{loc}.json").read_text(encoding="utf-8"))
        for loc in LOCALES
    }

    by_group: dict[str, list[dict]] = {}
    for key in sorted(en.keys()):
        val = en[key]
        grp = group_for(key)
        t = {}
        for loc in LOCALES:
            if key in translations[loc]:
                t[loc] = translations[loc][key]
        by_group.setdefault(grp, []).append({
            "name": key,
            "en": val,
            "comment": grp,
            "args": sorted(set(ARG_RE.findall(val))),
            "t": t,
        })

    modules = []
    for _, grp_label in PREFIX_GROUPS:
        if grp_label in by_group:
            modules.append({
                "module": grp_label,
                "path": "locales/en.json",
                "strings": by_group.pop(grp_label),
            })
    for grp_label in sorted(by_group):
        modules.append({
            "module": grp_label,
            "path": "locales/en.json",
            "strings": by_group[grp_label],
        })

    data = {"locales": LOCALES, "modules": modules}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {OUT.relative_to(REPO)}: {len(modules)} groups, "
        f"{len(LOCALES)} locales, {len(en)} strings"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
