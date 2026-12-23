"""Find verification examples and limits without running a solver."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs/VALIDATION_KO.md"


def rows(text):
    section = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:]
        if line.startswith("| ") and " · " in line.split("|")[1]:
            feature, example, caution = (x.strip() for x in line.strip("|").split("|"))
            names = feature.split(" · ")[-1].split()
            yield section, names, feature, example, caution


def check(text):
    baseline = json.loads((ROOT / "PUBLICATION_MANIFEST.json").read_text(encoding="utf8"))
    original = {Path(r["file"]).stem for r in baseline["source_files"]
                if r["file"].startswith("lica_thermal/")}
    current = {p.stem for p in (ROOT / "lica_thermal").glob("*.py")}
    indexed = {name for _, names, *_ in rows(text) for name in names}
    links = re.findall(r"\]\(([^)#]+)\)", text)
    missing = [link for link in links if not (INDEX.parent / link).exists()]
    if missing or indexed - current or current - original - indexed:
        raise SystemExit(f"Broken links {missing}, unknown modules {sorted(indexed-current)}, "
                         f"unlisted additions {sorted(current-original-indexed)}")
    print(f"{len(current-original)} added modules listed, {len(links)} local links resolved. "
          "This checks coverage of the index only.")


if __name__ == "__main__":
    # A redirected Windows stream can default to the local ANSI code page
    # even in a UTF-8 terminal. Keep any explicit encoding override.
    if sys.platform == "win32" and not sys.stdout.isatty() and not os.getenv("PYTHONIOENCODING"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="Module name, path or search text")
    parser.add_argument("--check", action="store_true", help="Audit index links and module coverage")
    args = parser.parse_args()
    text = INDEX.read_text(encoding="utf8")
    if args.check:
        check(text)
    if args.query or not args.check:
        query = (args.query or "").casefold()
        if query.endswith(".py"):
            query = Path(query).stem
        entries = list(rows(text))
        matches = [r for r in entries if query in r[1]]
        if not matches:
            matches = [r for r in entries if query in " ".join(r[2:]).casefold()]
        if not matches:
            raise SystemExit("No indexed evidence for this search. Check the feature and case manually.")
        print(INDEX)
        for section, _, feature, example, caution in matches:
            print(f"\n[{section}] {feature}\n{example}\n{caution}")
