"""Fail if the manuscript references a macro numbers.tex does not define.

The point of generating numbers.tex is that prose cannot drift from the
evidence. That only holds if an undefined macro is caught: LaTeX will stop at
the call site, but it is cheaper to find it here than in a build log, and this
runs without a TeX installation.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEF = re.compile(r"\\newcommand\{\\(belka[A-Za-z]+)\}")
USE = re.compile(r"\\(belka[A-Za-z]+)")


def main() -> int:
    numbers = HERE / "numbers.tex"
    if not numbers.exists():
        print("numbers.tex missing; run `python -m belka.experiments.paper_numbers`")
        return 2
    defined = set(DEF.findall(numbers.read_text(encoding="utf-8")))

    bad = 0
    for tex in sorted(HERE.glob("*.tex")):
        if tex.name == "numbers.tex":
            continue
        body = tex.read_text(encoding="utf-8")
        # Strip comment bodies: a macro named only inside a TODO comment is a
        # plan, not a reference, and should not fail the check.
        live = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in body.splitlines())
        used_live = set(USE.findall(live))
        used_all = set(USE.findall(body))
        missing_live = sorted(used_live - defined)
        missing_cmt = sorted((used_all - used_live) - defined)
        print(f"{tex.name}: {len(used_all)} referenced "
              f"({len(used_live)} in live text), {len(defined)} defined")
        for m in missing_live:
            print(f"   UNDEFINED (live text): \\{m}")
            bad += 1
        for m in missing_cmt:
            print(f"   undefined, in a comment only: \\{m}")

        # Citations: a key with no bib entry renders as "?" and is easy to miss
        # in a long build log, so it fails here instead.
        cited = set()
        for grp in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", live):
            cited |= {k.strip() for k in grp.split(",") if k.strip()}
        if cited:
            bib = HERE / "references.bib"
            if not bib.exists():
                print(f"   references.bib missing but {len(cited)} key(s) cited")
                bad += len(cited)
            else:
                btext = bib.read_text(encoding="utf-8")
                defined_keys = set(re.findall(r"^@\w+\{([^,\s]+)", btext, re.M))
                for k in sorted(cited - defined_keys):
                    print(f"   UNDEFINED citation: {k}")
                    bad += 1
                # A placeholder entry is worse than a missing one: it builds
                # cleanly and ships a wrong reference.
                for k in sorted(cited & defined_keys):
                    entry = re.search(r"^@\w+\{" + re.escape(k) + r",.*?(?=^@|\Z)",
                                      btext, re.M | re.S)
                    if entry and ("PLACEHOLDER" in entry.group(0)
                                  or "UNRESOLVED" in entry.group(0)):
                        print(f"   PLACEHOLDER citation cited in live text: {k} "
                              f"-- resolve or drop the attribution before submission")
                        bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
