#!/usr/bin/env python3
"""Verify multilingual README parity across README.md and all 11 translated
docs/<locale>/README.md files (ar, bn, de, es, fr, hi, ja, ko, pt, ru, zh):
- Every translated README exists, has the exact same `## ` section count and
  fenced code-block count as README.md, and preserves mandatory CLI command
  anchors.
- Every relative Markdown and HTML link resolves on disk.
- Arabic (`docs/ar/README.md`) wraps RTL prose in `dir="rtl"` and code blocks in
  `dir="ltr"`.
- Zero em-dashes (U+2014), non-breaking hyphens (U+2011), or hardcoded `/home/`
  paths appear in any README.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCALES = ["ar", "bn", "de", "es", "fr", "hi", "ja", "ko", "pt", "ru", "zh"]

REQUIRED_ANCHORS = [
    "01-everyday-prompts.md",
    "02-web-studio-and-cartridges.md",
    "03-rf-signal-chain.md",
    "04-orbital-slingshot-reuse.md",
    "05-multi-model-studios.md",
    "baremetal-gates.md",
    "CONTRIBUTING.md",
    "SHA256SUMS.txt",
    "askel tour",
    "askel doctor",
    'askel tool find "pcm -> csv"',
    "askel tool forge ema_lp",
    "askel tool forge scope",
    "askel pack scope -o scope.ask",
    "askel ui --root <tool>",
    "AGPL-3.0-or-later",
    "GlassOnTin",
]

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_LINK_RE = re.compile(r'\b(?:href|src)="([^"]+)"')


def count_h2(md: str) -> int:
    # Strip fenced code blocks first so `# comments` inside ```sh blocks never count as headings.
    no_code = re.sub(r"```[\s\S]*?```", "", md)
    return len(re.findall(r"^## ", no_code, flags=re.M))


def count_code_blocks(md: str) -> int:
    return len(re.findall(r"```[\s\S]*?```", md))


def check_links(doc_path: Path, md: str) -> list[str]:
    errs = []
    no_code = re.sub(r"```[\s\S]*?```", "", md)
    targets = [m.group(1) for m in MD_LINK_RE.finditer(no_code)] + [
        m.group(1) for m in HTML_LINK_RE.finditer(no_code)
    ]
    for raw in targets:
        t = raw.strip()
        if (
            not t
            or t.startswith("http://")
            or t.startswith("https://")
            or t.startswith("#")
            or t.startswith("mailto:")
        ):
            continue
        rel = t.split("#", 1)[0].split("?", 1)[0]
        if not rel:
            continue
        resolved = (doc_path.parent / rel).resolve()
        if not resolved.exists():
            errs.append(f"broken relative link '{t}' (expected {resolved})")
    return errs


def main() -> int:
    root_readme = REPO / "README.md"
    en_text = root_readme.read_text(encoding="utf-8")
    en_h2 = count_h2(en_text)
    en_code = count_code_blocks(en_text)
    errors = 0

    all_docs = [("en", root_readme, en_text)]
    for loc in LOCALES:
        p = REPO / "docs" / loc / "README.md"
        if not p.is_file():
            print(f"✖ Missing translated README: docs/{loc}/README.md", file=sys.stderr)
            errors += 1
            continue
        all_docs.append((loc, p, p.read_text(encoding="utf-8")))

    # Verify root README links to all 11 locale READMEs.
    for loc in LOCALES:
        needle = f'href="docs/{loc}/README.md"'
        if needle not in en_text:
            errors += 1
            print(f"✖ README.md missing language switcher link {needle}", file=sys.stderr)

    for code, path, text in all_docs:
        rel = path.relative_to(REPO)
        if "\u2014" in text:
            errors += 1
            print(f"✖ {rel}: contains em-dash U+2014", file=sys.stderr)
        if "\u2011" in text:
            errors += 1
            print(f"✖ {rel}: contains non-breaking hyphen U+2011", file=sys.stderr)
        if "/home/" in text:
            errors += 1
            print(f"✖ {rel}: contains hardcoded /home/ path", file=sys.stderr)

        h2 = count_h2(text)
        cb = count_code_blocks(text)
        if h2 != en_h2:
            errors += 1
            print(f"✖ {rel}: heading count mismatch (got {h2}, expected {en_h2})", file=sys.stderr)
        if cb != en_code:
            errors += 1
            print(
                f"✖ {rel}: fenced code-block count mismatch (got {cb}, expected {en_code})",
                file=sys.stderr,
            )

        for anchor in REQUIRED_ANCHORS:
            if anchor not in text:
                errors += 1
                print(f"✖ {rel}: missing required CLI/license anchor {anchor!r}", file=sys.stderr)

        for step_num in range(1, 6):
            prefix = f"> {step_num}. **["
            if not any(line.startswith(prefix) for line in text.splitlines()):
                errors += 1
                print(
                    f"✖ {rel}: hero caption step {step_num} must be on its own line starting with {prefix!r}",
                    file=sys.stderr,
                )

        for lerr in check_links(path, text):
            errors += 1
            print(f"✖ {rel}: {lerr}", file=sys.stderr)

        if code == "ar":
            if 'dir="rtl"' not in text or 'dir="ltr"' not in text:
                errors += 1
                print(
                    f'✖ {rel}: Arabic README must wrap prose in dir="rtl" and code blocks in dir="ltr"',
                    file=sys.stderr,
                )
        elif code != "en":
            if 'href="../../README.md"' not in text:
                errors += 1
                print(f"✖ {rel}: missing switcher back-link to ../../README.md", file=sys.stderr)

    # Also verify CONTRIBUTING.md, docs/baremetal-gates.md, and every linked example walkthrough in docs/examples/*.md
    ex_files = [REPO / "CONTRIBUTING.md", REPO / "docs" / "baremetal-gates.md"] + sorted((REPO / "docs" / "examples").glob("*.md"))
    if len(ex_files) < 7:
        errors += 1
        print(f"✖ Expected CONTRIBUTING.md + baremetal-gates.md + at least 5 docs/examples/*.md guides, found {len(ex_files)}", file=sys.stderr)
    for ex_path in ex_files:
        ex_rel = ex_path.relative_to(REPO)
        ex_text = ex_path.read_text(encoding="utf-8")
        if "\u2014" in ex_text:
            errors += 1
            print(f"✖ {ex_rel}: contains em-dash U+2014", file=sys.stderr)
        if "\u2011" in ex_text:
            errors += 1
            print(f"✖ {ex_rel}: contains non-breaking hyphen U+2011", file=sys.stderr)
        if "/home/" in ex_text:
            errors += 1
            print(f"✖ {ex_rel}: contains hardcoded /home/ path", file=sys.stderr)
        for lerr in check_links(ex_path, ex_text):
            errors += 1
            print(f"✖ {ex_rel}: {lerr}", file=sys.stderr)

    if errors:
        print(f"\n{errors} multilingual README parity error(s).", file=sys.stderr)
        return 1

    print(
        f"✓ All 12 READMEs (README.md + 11 docs/<locale>/README.md) pass section ({en_h2}), "
        f"code-block ({en_code}), link, anchor, and RTL parity."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
