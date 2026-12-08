#!/usr/bin/env bash
# Guard against hardcoded user-facing prose in Askel's localized CLI, REPL,
# doctor/tour, onboarding, and loopback WASIp2 UI surfaces that bypass
# askel_serve::i18n::tr() / tr_fmt(). Mirrors Haven and Mutiny's
# scripts/check-i18n-hardcoded.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import re
import sys
from pathlib import Path

REPO = Path.cwd()
SRC = REPO / "forge" / "askel-serve" / "src"

FILE_RULES = [
    (
        SRC / "wasm_ui_server.rs",
        [
            ("hardcoded <th> label", re.compile(r"<th>([A-Za-z][^<{]*)</th>")),
            ("unlocalized <html> tag", re.compile(r"<html(?![^>]*\blang=)(?![^>]*\bdir=)>")),
            ("hardcoded JS placeholder", re.compile(r"\.placeholder\s*=\s*'([^']+)'")),
            ("hardcoded JS button text", re.compile(r"\bbtn\.textContent\s*=\s*'([^']+)'")),
            ("hardcoded header back-link", re.compile(r'<a href="/">([^<{]+)</a>')),
        ],
    ),
    (
        SRC / "tour_doctor.rs",
        [
            ("hardcoded doctor tier line", re.compile(r'"\s*\[(READY|DEGRADED|SETUP|OPTIONAL)\]\s+Tier\s+[123]')),
            ("hardcoded doctor heading", re.compile(r'"\\n\s*Readiness tiers:')),
            ("hardcoded tour complete banner", re.compile(r'"\\nTour complete in ')),
        ],
    ),
    (
        SRC / "cli_ux.rs",
        [
            ("hardcoded missing-model onboarding", re.compile(r'"No compatible (CPU|GPU) GGUF model')),
            ("hardcoded unknown slash hint", re.compile(r'"unknown command \'\{other\}\' \(type /help\)"')),
        ],
    ),
    (
        SRC / "askel_main.rs",
        [
            ("hardcoded REPL prompt hint", re.compile(r"type a prompt or /help")),
            ("hardcoded main help Usage header", re.compile(r'"askel \{VERSION\} - resident tensor')),
            ("hardcoded slash help header", re.compile(r'"Commands \(plain text streams directly')),
        ],
    ),
]

hits = []
for path, rules in FILE_RULES:
    if not path.exists():
        hits.append((path, 0, "missing file", str(path)))
        continue
    rel = path.relative_to(REPO)
    text = path.read_text(encoding="utf-8")
    m_test = re.search(r"#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+", text)
    if m_test is not None:
        text = text[: m_test.start()]
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("//") or "i18n-ignore" in stripped:
            continue
        for kind, pat in rules:
            for m in pat.finditer(line):
                snippet = m.group(0)
                hits.append((rel, lineno, kind, snippet))

if hits:
    print("✖ Hardcoded user-facing strings found (move to locales/en.json + i18n::tr()):", file=sys.stderr)
    for rel, lineno, kind, snippet in hits:
        print(f"  {rel}:{lineno} [{kind}]: {snippet!r}", file=sys.stderr)
    sys.exit(1)

print("✓ No hardcoded user-facing prose in localized CLI, REPL, doctor/tour, or loopback UI surfaces.")
PY
