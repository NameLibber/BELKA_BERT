"""Catch what a LaTeX build would catch, without a LaTeX installation.

There is no TeX toolchain on this machine, so the manuscript cannot be
compiled here. Most of what a first build would reject is still checkable
statically, and a static check is worth having even once TeX is available: a
missing figure or a dangling \\ref produces a warning buried in several hundred
lines of build log, and warnings in that log are routinely skipped.

Checks, in order of how badly each fails:

1. **Macros** -- every \\belka... the manuscript uses is defined in numbers.tex.
2. **Citations** -- every key cited exists in references.bib, and no cited
   entry is still a PLACEHOLDER. A placeholder is worse than a missing entry:
   it builds cleanly and ships a wrong reference.
3. **Cross-references** -- every \\ref/\\autoref target has a \\label.
4. **Included files** -- every \\input and \\includegraphics resolves on disk.
5. **Environments** -- \\begin and \\end are balanced and correctly nested.
6. **Braces** -- balanced across the live (uncommented) document.

Exit code is the number of hard failures, so this is usable in a pipeline.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE / "belka_splits.tex"

DEF_MACRO = re.compile(r"\\newcommand\{\\(belka[A-Za-z]+)\}")
USE_MACRO = re.compile(r"\\(belka[A-Za-z]+)")
CITE = re.compile(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}")
LABEL = re.compile(r"\\label\{([^}]*)\}")
REF = re.compile(r"\\(?:auto|c)?ref\{([^}]*)\}")
INPUT = re.compile(r"\\input\{([^}]*)\}")
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}")
BEGIN = re.compile(r"\\begin\{([^}]*)\}")
END = re.compile(r"\\end\{([^}]*)\}")


def strip_comments(text: str) -> str:
    """Drop comment bodies but keep the lines, so numbering still matches."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())


def expand(path: Path, seen: set[Path] | None = None) -> str:
    """Inline \\input files so checks see the document LaTeX would see."""
    seen = seen or set()
    if path in seen or not path.exists():
        return ""
    seen.add(path)
    out = []
    for ln in strip_comments(path.read_text(encoding="utf-8")).splitlines():
        m = INPUT.search(ln)
        if m:
            target = m.group(1)
            p = HERE / (target if target.endswith(".tex") else target + ".tex")
            out.append(expand(p, seen))
        else:
            out.append(ln)
    return "\n".join(out)


def main() -> int:
    if not MAIN.exists():
        print(f"FAIL: {MAIN.name} not found")
        return 1

    raw = MAIN.read_text(encoding="utf-8")
    live = strip_comments(raw)
    full = expand(MAIN)
    fails: list[str] = []
    warns: list[str] = []

    # 1. macros ------------------------------------------------------------
    nums = HERE / "numbers.tex"
    defined = set(DEF_MACRO.findall(nums.read_text(encoding="utf-8"))) if nums.exists() else set()
    if not nums.exists():
        fails.append("numbers.tex missing -- run `python -m belka.experiments.paper_numbers`")
    used = set(USE_MACRO.findall(full))
    for m in sorted(used - defined):
        fails.append(f"undefined macro: \\{m}")

    # 2. citations ---------------------------------------------------------
    cited: set[str] = set()
    for grp in CITE.findall(full):
        cited |= {k.strip() for k in grp.split(",") if k.strip()}
    bib = HERE / "references.bib"
    if cited and not bib.exists():
        fails.append(f"references.bib missing but {len(cited)} key(s) cited")
    elif cited:
        btext = bib.read_text(encoding="utf-8")
        keys = set(re.findall(r"^@\w+\{([^,\s]+)", btext, re.M))
        for k in sorted(cited - keys):
            fails.append(f"citation with no bib entry: {k}")
        for k in sorted(cited & keys):
            entry = re.search(r"^@\w+\{" + re.escape(k) + r",.*?(?=^@|\Z)",
                              btext, re.M | re.S)
            if entry and re.search(r"PLACEHOLDER|UNRESOLVED", entry.group(0)):
                fails.append(f"PLACEHOLDER citation used in live text: {k}")
                continue
            # The verification marker is written as a comment ABOVE the entry,
            # so it must be read from the lines immediately preceding it.
            # Splitting the file on "^@" puts those comments at the tail of the
            # PREVIOUS block, which attributes every marker to the wrong key --
            # it reported the one entry that is verified as unverified.
            if entry:
                before = btext[:entry.start()].splitlines()
                preamble = []
                for ln in reversed(before):
                    # Stop at a blank line as well as at a non-comment line:
                    # blanks separate comment blocks, and walking through them
                    # reaches the file header, whose own prose explains what
                    # NEEDS-VERIFICATION means and so matched every entry.
                    if not ln.strip() or not ln.lstrip().startswith("%"):
                        break
                    preamble.append(ln)
                near = "\n".join(preamble)
                if "NEEDS-VERIFICATION" in near:
                    warns.append(f"citation not yet verified: {k}")

    # 3. cross-references --------------------------------------------------
    labels = set(LABEL.findall(full))
    for r in sorted(set(REF.findall(full)) - labels):
        fails.append(f"\\ref to a label that does not exist: {r}")
    for l in sorted(labels):
        if l not in set(REF.findall(full)):
            warns.append(f"label never referenced: {l}")

    # 4. included files ----------------------------------------------------
    for t in INPUT.findall(live):
        p = HERE / (t if t.endswith(".tex") else t + ".tex")
        if not p.exists():
            fails.append(f"\\input target missing on disk: {t}")
    for g in GRAPHIC.findall(full):
        p = HERE / g
        alts = [p] + [p.with_suffix(e) for e in (".pdf", ".png", ".jpg")]
        if not any(a.exists() for a in alts):
            fails.append(f"\\includegraphics target missing on disk: {g}")

    # 5. environments ------------------------------------------------------
    stack: list[str] = []
    for tok in re.finditer(r"\\(begin|end)\{([^}]*)\}", full):
        kind, name = tok.group(1), tok.group(2)
        if kind == "begin":
            stack.append(name)
        elif not stack:
            fails.append(f"\\end{{{name}}} with no matching \\begin")
        elif stack[-1] != name:
            fails.append(f"environment mismatch: \\begin{{{stack[-1]}}} closed by \\end{{{name}}}")
            stack.pop()
        else:
            stack.pop()
    for name in stack:
        fails.append(f"unclosed environment: \\begin{{{name}}}")

    # 6. braces ------------------------------------------------------------
    depth = 0
    for i, ch in enumerate(full):
        if ch == "{" and (i == 0 or full[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or full[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                fails.append("unbalanced braces: a '}' closes nothing")
                break
    if depth > 0:
        fails.append(f"unbalanced braces: {depth} unclosed '{{'")

    # 7. BibTeX's own log ---------------------------------------------------
    # BibTeX reports a malformed entry and carries on, the TeX build exits
    # zero, and the reference is silently missing from the output. Two such
    # errors were shipped while writing this file -- a "%" inside an entry,
    # and an "at" sign inside a comment -- and neither failed any other check.
    # The log is EVIDENCE FROM THE LAST COMPILE, not from this run. Reading it
    # as if it described the current .bib deadlocked the pipeline: a BibTeX
    # error failed preflight, rebuild refuses to compile when preflight fails,
    # and only compiling rewrites the log -- so a fixed .bib kept failing
    # against a stale record of the broken one, with no way out through the
    # pipeline. A log older than the .bib it describes is therefore a warning
    # that the check has not run yet, never a failure.
    blg = HERE / "build" / "belka_splits.blg"
    bib = HERE / "references.bib"
    if blg.exists():
        stale = bib.exists() and bib.stat().st_mtime > blg.stat().st_mtime
        bucket = warns if stale else fails
        found = []
        btxt = blg.read_text(encoding="utf-8", errors="replace")
        for ln in btxt.splitlines():
            s = ln.strip()
            if (s.startswith("You're missing") or s.startswith("I was expecting")
                    or "error message" in s or s.startswith("Warning--")):
                if "error message" in s and s.startswith("(There were 0"):
                    continue
                found.append(s)
        if found and stale:
            bucket.append("bibtex log predates references.bib; these are from "
                          "the previous compile and will be rechecked after "
                          "this one:")
        for s in found:
            bucket.append(f"bibtex: {s}")
    elif bib.exists():
        warns.append("no bibtex log yet; the .bib is checked after the first "
                     "compile")

    # Overfull boxes, same evidence-from-last-compile rule. A table that runs
    # past the margin still produces a PDF, and the warning scrolls by in a
    # wall of engine output: the matrix table printed 55pt into the margin for
    # a full build cycle before anyone looked. Small overfulls are routine in
    # justified text, so only report the ones a reader would see.
    # Staleness is measured against everything the compile reads, not just
    # the main file. Comparing to belka_splits.tex alone recreated the exact
    # deadlock the bibtex comment above describes: the fix went into
    # tables/matrix.tex, the main file was untouched, so the log looked
    # current, so the stale overfull failed preflight, so rebuild refused to
    # compile, so the log could never refresh.
    OVERFULL_PT = 10.0
    log = HERE / "build" / "belka_splits.log"
    if log.exists():
        inputs = [MAIN, HERE / "numbers.tex", *((HERE / "tables").glob("*.tex")),
                  *((HERE / "figures").glob("*.pdf"))]
        newest = max((p.stat().st_mtime for p in inputs if p.exists()),
                     default=0.0)
        stale = newest > log.stat().st_mtime
        bucket = warns if stale else fails
        seen = set()
        for mm in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\)"
                              r"(?:[^\n]*?)(?:\n[^\n]*?)?",
                              log.read_text(encoding="utf-8", errors="replace")):
            pt = float(mm.group(1))
            if pt < OVERFULL_PT:
                continue
            ctx = mm.group(0).replace("\n", " ")[:110]
            if ctx in seen:
                continue
            seen.add(ctx)
            bucket.append(f"overfull box {pt:.0f}pt past the margin: {ctx}"
                          + (" [from the previous compile]" if stale else ""))

    # Literal decimals in prose. The manuscript's rule is that every RESULT
    # is a macro, and the rule is load-bearing: of five literals found by
    # hand on 2026-12-14, three were stale -- an agreement spread of 0.235
    # measured at 0.2468, a duplicate rate of 0.15% measured at 0.145%, and a
    # -0.0002 that reproduced from no table at all. A literal has no source
    # to drift from, so nothing could have caught them.
    #
    # Not every decimal is a result, so each exemption is listed with its
    # reason rather than the check being loosened. A new literal fails this
    # list by default, which is the point: adding one should require saying
    # why it is not a result.
    ALLOWED_LITERALS = {
        "0.006": "a figure from the cited concurrent work, not ours",
        "0.999": "the Tanimoto threshold defining an identical neighbour",
        "0.25": "the attainable Wilcoxon p at n=3, which is 2^(1-n)",
        "0.05": "the conventional alpha, named to say we do not reach it",
    }
    live = "\n".join(l for l in raw.splitlines()
                     if not l.lstrip().startswith("%"))
    for m in re.finditer(r"\$[^$]{0,80}?(\d+\.\d+)[^$]{0,80}?\$", live):
        val = m.group(1)
        if val in ALLOWED_LITERALS:
            continue
        ctx = " ".join(live[max(0, m.start() - 60):m.end() + 20].split())
        warns.append(f"literal {val} in prose; every result should be a "
                     f"macro -- ...{ctx[-90:]}")

    # Punctuation run together with the next word. This is here because an
    # automated edit introduced seventeen of them at once: a rewrite that
    # replaced em-dash appositives with commas consumed the trailing space
    # along with the dash, producing "this work,sits exactly on top of it".
    # Each one survives LaTeX silently and is invisible in a diff skim.
    # Closing parentheses are included because the same rewrite that produced
    # the comma defects also converted some dash pairs to parentheses, and
    # five of those ran into the next word: "varied only by seed)where".
    # Checking only the punctuation that had already failed would have left
    # the other half of the same bug in the manuscript.
    for m in re.finditer(r"[,;)](?=[A-Za-z])", live):
        ctx = " ".join(live[max(0, m.start() - 45):m.end() + 35].split())
        fails.append(f"punctuation not followed by a space: ...{ctx}")

    # NOT IMPLEMENTED, deliberately: rung agreement between prose and macro.
    #
    # The macro system guarantees a number came from a results file. It does
    # not guarantee it is the number the sentence is about -- quoting the S3
    # value while discussing S4 builds cleanly and passes everything here. A
    # checker for that would be worth having.
    #
    # Three heuristics were tried and all failed on correct text. A wide
    # window flags "from \macroS0 to \macroS4" whenever a neighbouring
    # sentence happens to name one rung. Suppressing macro-dense windows goes
    # silent exactly where the mistake is most likely. Nearest-rung-by-
    # distance flags the legitimate "S0, S1 and S2 partition the corpus into
    # elkaLadderSzeroNtrain ...", where one rung's value correctly
    # describes three. The best version still produced twelve false positives
    # on a correct manuscript.
    #
    # Twelve standing false positives would train a reader to ignore this
    # channel, including the staged-rewrite warnings that do matter, so the
    # check is omitted rather than shipped noisy. Reading a section after
    # changing it remains the control for this class of error.
    # 9. staged rewrites ----------------------------------------------------
    # A sentence that is true now and will be false once a pending run lands
    # is the easiest thing in a manuscript to ship by accident: it reads
    # correctly, it passes every structural check, and nothing about it looks
    # unfinished. Marking it in a comment only helps if something looks.
    for i, ln in enumerate(raw.splitlines(), 1):
        if re.search(r"%.*\b(STALE|REWRITE BEFORE SUBMISSION|FIXME)\b", ln):
            warns.append(f"line {i}: staged rewrite pending -- "
                         f"{ln.strip().lstrip('%').strip()[:80]}")

    # report ---------------------------------------------------------------
    words = len(re.findall(r"\b[A-Za-z][A-Za-z'-]+\b", live))
    print(f"preflight: {MAIN.name}")
    print(f"  {len(raw.splitlines())} lines, ~{words:,} words in live text")
    print(f"  {len(used)} macro(s) used, {len(defined)} defined")
    print(f"  {len(cited)} citation(s), {len(labels)} label(s), "
          f"{len(GRAPHIC.findall(full))} graphic(s)")
    for w in warns:
        print(f"  warn  {w}")
    for f in fails:
        print(f"  FAIL  {f}")
    print(f"  => {len(fails)} failure(s), {len(warns)} warning(s)")
    return len(fails)


if __name__ == "__main__":
    sys.exit(main())
