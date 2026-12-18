"""Check the artifact tree against itself. Run it before believing a table.

Both times a results CSV lost rows, it was found by accident -- once while
answering a status question, once while rebuilding the first loss. Nothing was
watching, so the campaign's guarantee that "a result without a manifest does
not exist" had no enforcement in the other direction: a *manifest* without a
result row was invisible.

That is what this module is for. Run manifests are the primary record and the
results CSVs are derived from them, so any disagreement between the two is a
defect in the derived file, and a defect that can be repaired without GPU
time. This finds it, says which side is wrong, and offers the repair.

    python -m belka.audit                 # check everything, exit 1 on defects
    python -m belka.audit --exp E1        # one experiment
    python -m belka.audit --rebuild E1    # repair E1's results CSV from manifests

Checks per experiment:

*   every manifest has a row in the results CSV (the loss mode seen twice)
*   every results row has a manifest (a stale row from a deleted run)
*   saved prediction arrays agree in length with each other and with the
    recorded emission order, so an alignment bug cannot reach an analysis
*   whether each run recorded its emission order or will need the
    reconstruction fallback, since that is the difference between a checked
    join and a trusted one
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REVISION2
from .order import ORDER_FILENAME

RUNS = REVISION2 / "runs"
RESULTS = REVISION2 / "results"

# The results CSV that is expected to carry one row per run, per experiment.
# Statistics and audit tables are derived differently and are not checked here.
PRIMARY_CSV = {
    "E1": "E1_split_equivalence.csv",
    "E2": "E2_split_ladder.csv",
    "E4": "E4_ablations.csv",
    "E6": "E6_classical_baselines.csv",
    "E7": "E7_permuted_bb.csv",
    "E10": "E10_full_confirmation.csv",
}


def _manifests(exp_id: str) -> dict[str, dict[str, Any]]:
    d = RUNS / exp_id
    if not d.is_dir():
        return {}
    out = {}
    for m in sorted(d.glob("*/manifest.json")):
        try:
            man = json.loads(m.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            out[m.parent.name] = {"run_id": m.parent.name, "_unreadable": str(exc)}
            continue
        out[man.get("run_id", m.parent.name)] = man
    return out


def _check_arrays(run_dir: Path) -> list[str]:
    """Shape agreement between the arrays an analysis will join."""
    probs_p, labels_p = run_dir / "test_probs.npy", run_dir / "test_labels.npy"
    if not probs_p.exists():
        return []  # a GPU-free run (E6 writes its own); nothing to check
    problems = []
    probs = np.load(probs_p, mmap_mode="r")
    if labels_p.exists():
        labels = np.load(labels_p, mmap_mode="r")
        if labels.shape[0] != probs.shape[0]:
            problems.append(
                f"test_probs has {probs.shape[0]} rows but test_labels has "
                f"{labels.shape[0]}: every metric from this run is wrong"
            )
    order_p = run_dir / ORDER_FILENAME
    if order_p.exists():
        order = np.load(order_p)
        if order.shape[0] != probs.shape[0]:
            problems.append(
                f"{ORDER_FILENAME} has {order.shape[0]} entries for "
                f"{probs.shape[0]} predictions"
            )
        elif not np.array_equal(np.sort(order), np.arange(order.shape[0])):
            problems.append(f"{ORDER_FILENAME} is not a permutation of 0..n-1")
    return problems


def audit_exp(exp_id: str) -> dict[str, Any]:
    mans = _manifests(exp_id)
    csv_name = PRIMARY_CSV.get(exp_id)
    rep: dict[str, Any] = {
        "exp_id": exp_id, "n_manifests": len(mans), "csv": csv_name,
        "problems": [], "notes": [],
    }

    unreadable = [k for k, v in mans.items() if "_unreadable" in v]
    if unreadable:
        rep["problems"].append(f"unreadable manifest(s): {', '.join(unreadable)}")

    recorded = reconstructed = natural = 0
    for run_id, man in mans.items():
        if "_unreadable" in man:
            continue
        run_dir = RUNS / exp_id / run_id
        if not run_dir.is_dir():  # run_id differs from its directory name
            run_dir = next((p.parent for p in (RUNS / exp_id).glob("*/manifest.json")
                            if json.loads(p.read_text(encoding="utf-8")).get("run_id") == run_id),
                           run_dir)
        for p in _check_arrays(run_dir):
            rep["problems"].append(f"{run_id}: {p}")
        if (run_dir / ORDER_FILENAME).exists():
            recorded += 1
        elif (run_dir / "test_probs.npy").exists():
            # The absence of an order file means "reconstruction needed" only
            # for runs whose predictions are length-bucketed. Arms that score
            # rows in test_idx order -- the classical baselines, and E13's
            # retrieval floor -- have no permutation to recover, and counting
            # them as reconstructed overstates how much of the campaign rests
            # on `eval_row_order`. That count is quoted in the manuscript, so
            # a run may declare its own convention in its manifest.
            order_note = str(man.get("row_order", "")).lower()
            cfg = man.get("config") or {}
            bucketed = bool((cfg.get("train") or {}).get("length_bucketing"))
            if "test_idx" in order_note or "not length-bucketed" in order_note:
                natural += 1
            elif not bucketed:
                # No length bucketing was configured, so the predictions came
                # out in the order the rows went in. E6's classical arms score
                # a CSR matrix built straight from test_idx; calling those
                # "reconstructed" inflated the count by 58 runs.
                natural += 1
            else:
                reconstructed += 1
    rep["order_recorded"] = recorded
    rep["order_reconstructed"] = reconstructed
    rep["order_natural"] = natural
    if reconstructed:
        rep["notes"].append(
            f"{reconstructed} run(s) predate recorded emission order and rely on "
            "eval_row_order; selftest pins that reconstruction, but prefer "
            "re-running over trusting it for a headline number"
        )

    if not csv_name or not mans:
        return rep
    path = RESULTS / csv_name
    if not path.exists():
        if mans:
            rep["problems"].append(
                f"{csv_name} is missing but {len(mans)} run(s) exist; "
                f"rebuild with --rebuild {exp_id}"
            )
        return rep
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        rep["problems"].append(f"{csv_name} is empty but {len(mans)} run(s) exist")
        return rep
    rep["n_csv_rows"] = len(df)
    if "run_id" not in df.columns:
        rep["problems"].append(f"{csv_name} has no run_id column; cannot be checked")
        return rep
    in_csv = set(df["run_id"].astype(str))
    in_runs = {k for k, v in mans.items() if "_unreadable" not in v}
    missing, stale = sorted(in_runs - in_csv), sorted(in_csv - in_runs)
    if missing:
        rep["problems"].append(
            f"{len(missing)} run(s) have a manifest but no row in {csv_name} "
            f"({', '.join(missing[:4])}{'...' if len(missing) > 4 else ''}); "
            f"rebuild with --rebuild {exp_id}"
        )
    if stale:
        rep["problems"].append(
            f"{len(stale)} row(s) in {csv_name} have no manifest "
            f"({', '.join(stale[:4])}{'...' if len(stale) > 4 else ''}): "
            "results from a run that is no longer on disk"
        )
    if df["run_id"].duplicated().any():
        dupes = df.loc[df["run_id"].duplicated(), "run_id"].unique()
        rep["problems"].append(f"duplicate run_id row(s): {', '.join(map(str, dupes[:4]))}")
    return rep


def render(reports: list[dict[str, Any]]) -> str:
    lines = ["", "=" * 78, "  artifact audit: manifests vs results CSVs", "=" * 78]
    bad = 0
    for r in reports:
        if not r["n_manifests"]:
            continue
        head = f"\n{r['exp_id']:<4} {r['n_manifests']} manifest(s)"
        if "n_csv_rows" in r:
            head += f", {r['n_csv_rows']} CSV row(s)"
        if r["order_reconstructed"] or r.get("order_natural"):
            bits = [f"{r['order_recorded']} recorded"]
            if r["order_reconstructed"]:
                bits.append(f"{r['order_reconstructed']} reconstructed")
            if r.get("order_natural"):
                bits.append(f"{r['order_natural']} natural (no permutation)")
            head += "  [order: " + ", ".join(bits) + "]"
        lines.append(head)
        for p in r["problems"]:
            bad += 1
            lines.append(f"      DEFECT  {p}")
        for n in r["notes"]:
            lines.append(f"      note    {n}")
        if not r["problems"]:
            lines.append("      ok")
    lines += ["", "-" * 78,
              f"  {bad} defect(s)" if bad else "  no defects",
              "-" * 78, ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .experiments.common import rebuild_from_manifests

    p = argparse.ArgumentParser(description="Audit the artifact tree")
    p.add_argument("--exp", help="audit one experiment instead of all")
    p.add_argument("--rebuild", metavar="EXP",
                   help="rebuild EXP's primary results CSV from its run manifests")
    args = p.parse_args(argv)

    if args.rebuild:
        exp_id = args.rebuild.upper()
        csv_name = PRIMARY_CSV.get(exp_id)
        if not csv_name:
            raise SystemExit(f"{exp_id} has no primary results CSV to rebuild")
        rebuild_from_manifests(exp_id, RESULTS / csv_name)
        print(render([audit_exp(exp_id)]))
        return 0

    exps = [args.exp.upper()] if args.exp else [p.name for p in sorted(RUNS.iterdir())
                                                if p.is_dir()] if RUNS.is_dir() else []
    reports = [audit_exp(e) for e in exps]
    print(render(reports))
    return 1 if any(r["problems"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
