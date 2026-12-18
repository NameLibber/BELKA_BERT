"""Regenerate every derived artifact in the manuscript, then check it.

The manuscript quotes no number, draws no table and plots no figure by hand.
Everything is generated from the results CSVs, so the whole paper can be
rebuilt from the evidence with one command:

    python paper/rebuild.py

Order matters: numbers and tables and figures all read the CSVs, and preflight
reads what they produce, so preflight runs last. A non-zero exit means the
manuscript is not in a submittable state and the report says why.

Use ``--check`` to run only the verification step, without regenerating.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV2 = HERE.parent
PY = sys.executable

STEPS = [
    ("numbers", [PY, "-m", "belka.experiments.paper_numbers"]),
    ("tables", [PY, "-m", "belka.experiments.paper_tables"]),
    ("figures", [PY, "-m", "belka.experiments.paper_figures"]),
    ("figures2", [PY, "-m", "belka.experiments.paper_figures2"]),
    ("figures3", [PY, "-m", "belka.experiments.paper_figures3"]),
    # Not a figure step any more: it checks the hand-drawn diagram's
    # labels against the recorded config, and fails the build on a
    # mismatch.
    ("arch-check", [PY, "-m", "belka.experiments.paper_arch"]),
]

# Local TeX: a self-contained tectonic binary under tools/, with its package
# cache beside it so nothing is written to the user profile drive. Tectonic
# fetches what a document needs on first build and reuses it afterwards.
TECTONIC = REV2.parent / "tools" / "tectonic" / "tectonic.exe"
TEX_CACHE = REV2.parent / "tools" / "tectonic" / "cache"
MAIN_TEX = "belka_splits.tex"
BUILD = HERE / "build"


def run(label: str, cmd: list[str], cwd: Path) -> int:
    print(f"\n=== {label} " + "=" * (62 - len(label)))
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    for ln in out.strip().splitlines()[-14:]:
        print("  " + ln)
    if p.returncode:
        print(f"  !! {label} exited {p.returncode}")
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="run preflight only; regenerate nothing")
    ap.add_argument("--no-pdf", action="store_true",
                    help="skip the local TeX build")
    a = ap.parse_args()

    bad = 0
    if not a.check:
        for label, cmd in STEPS:
            bad += 1 if run(label, cmd, REV2) else 0

    print("\n=== preflight " + "=" * 52)
    p = subprocess.run([PY, "preflight.py"], cwd=HERE, capture_output=True,
                       text=True)
    print(((p.stdout or "") + (p.stderr or "")).rstrip())
    bad += p.returncode

    # Only compile once the manuscript checks out: a build on a document with
    # a placeholder citation or a missing figure produces a PDF that looks
    # finished and is not, which is the failure this pipeline exists to avoid.
    if not bad and not a.no_pdf:
        if not TECTONIC.exists():
            print(f"\n  note: no local TeX at {TECTONIC}; skipping the PDF build")
        else:
            BUILD.mkdir(exist_ok=True)
            import os
            env = dict(os.environ, TECTONIC_CACHE_DIR=str(TEX_CACHE))
            print("\n=== pdf " + "=" * 58)
            p = subprocess.run(
                [str(TECTONIC), "-X", "compile", MAIN_TEX,
                 "--outdir", str(BUILD), "--keep-logs"],
                cwd=HERE, capture_output=True, text=True, env=env)
            out = ((p.stdout or "") + (p.stderr or "")).splitlines()
            # Package downloads are noise after the first build; errors and
            # overfull boxes are not.
            for ln in out:
                if ln.startswith("note: downloading"):
                    continue
                print("  " + ln)
            bad += p.returncode
            pdf = BUILD / MAIN_TEX.replace(".tex", ".pdf")
            if pdf.exists():
                print(f"  -> {pdf} ({pdf.stat().st_size / 1024:.0f} KiB)")

    print("\n" + "=" * 66)
    if bad:
        print(f"  NOT SUBMITTABLE -- {bad} problem(s) above.")
    else:
        print("  All artifacts regenerated, checked, and compiled.")
    print("=" * 66)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
