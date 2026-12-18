#!/usr/bin/env bash
# Full campaign driver. Run from revision2/.
#
# Deliberately NOT a single blind invocation: each phase has an acceptance
# criterion, and campaign rule 5 requires stopping before any run projected
# over 8 GPU-hours. Phases are therefore separate targets you invoke knowingly.
#
#   ./run_all.sh selftest     # E0 acceptance, ~50 s, no GPU budget concern
#   ./run_all.sh phase1       # E0 + E1 + E9
#   ./run_all.sh phase2       # E2 + E3
#   ./run_all.sh phase3       # E4 E5 E6 E7 E8 on the 500k proxy
#   ./run_all.sh phase4       # E10 + figure regeneration + traceability
set -euo pipefail

PY="../.venv/Scripts/python.exe"   # the only environment with torch
export HF_HUB_OFFLINE=1            # ChemBERTa is cached; fail loudly if not
SEEDS="42,123,456,789,1011"

die() { echo "ERROR: $*" >&2; exit 1; }
[ -x "$PY" ] || die "$PY not found. See REPRODUCE.md section 0."

selftest() {
  echo "== E0 acceptance =="
  $PY -m belka.selftest
}

phase1() {
  selftest
  echo "== E1 split equivalence (S0 vs S1) =="
  $PY -m belka.experiments.e1 --seeds "$SEEDS"
  echo "== E9 manuscript audit (no GPU) =="
  $PY -m belka.experiments.e9 --tex ../belka_r3.tex --results results
}

phase2() {
  echo "== E2 split ladder (S0-S4) =="
  $PY -m belka.experiments.e2 --seeds "$SEEDS"
  echo "== E3 prevalence regimes (inference only) =="
  $PY -m belka.experiments.e3
}

phase3() {
  echo "== proxy validation: is 500k a valid stand-in for 3M? =="
  $PY -m belka.experiments.proxy_validation
  for e in e4 e5 e6 e7 e8; do
    echo "== ${e^^} =="
    $PY -m "belka.experiments.$e" --corpus 500000
  done
}

phase4() {
  echo "== E10 official Kaggle test split =="
  $PY -m belka.experiments.e10
  echo "== regenerate figures =="
  $PY -m belka.figures --all
  echo "== number traceability against final CSVs =="
  $PY -m belka.experiments.e9 --tex ../belka_r3.tex --results results --strict
}

case "${1:-}" in
  selftest) selftest ;;
  phase1)   phase1 ;;
  phase2)   phase2 ;;
  phase3)   phase3 ;;
  phase4)   phase4 ;;
  *) die "usage: $0 {selftest|phase1|phase2|phase3|phase4}" ;;
esac
