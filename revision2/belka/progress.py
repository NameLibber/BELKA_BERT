"""Campaign progress: where are we, what is running, what has it cost.

Two things live here. ``progress_bar`` is the one-line bar the experiment
modules print as they go. ``campaign`` reconstructs the whole campaign's state
from artifacts on disk -- run manifests, result CSVs, checkpoints -- so it is
accurate even for a job this session did not launch, after a crash, or after a
resume. Nothing here holds state of its own; the filesystem is the state.

    python -m belka.progress            # snapshot
    python -m belka.progress --watch 30 # refresh every 30 s
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from .config import REVISION2

RUNS = REVISION2 / "runs"
RESULTS = REVISION2 / "results"

# Expected run counts per experiment at the campaign's standard 5 seeds. These
# are the denominators in the progress bars; a run is "done" when it has
# written a manifest, because the manifest is written last and atomically.
PLAN: list[tuple[str, str, int, str]] = [
    ("E0", "infrastructure + acceptance test", 1, "cpu"),
    ("E1", "split equivalence (S0 vs S1) + extra seeds", 13, "gpu"),
    ("E2", "split ladder (S2 Murcko, S3/S4 BB-disjoint)", 15, "gpu"),
    ("E3", "prevalence regimes (inference only)", 0, "cpu"),
    # 10 variants x 6 seeds. Six, not the brief's five: the exact Wilcoxon
    # floor is 2**(1-n), so n=5 can never clear alpha=0.05.
    ("E4", "ablation family at FULL training budget", 60, "gpu"),
    ("E5", "calibration + decision quality", 0, "cpu"),
    ("E6", "classical ECFP4 baselines", 26, "cpu"),
    ("E7", "permuted-BB control", 5, "gpu"),
    ("E8", "branch representation analysis", 0, "cpu"),
    ("E9", "manuscript audit", 0, "cpu"),
    ("E10", "full-3M confirmation of the headline", 5, "gpu"),
]

# Experiments whose runs live in another experiment's directory, as
# {exp_id: (source_exp_id, run-name prefix)}. E10's models are the 3M headline
# runs: the same E4 harness on a different corpus, so train_run writes them to
# runs/E4/full3M_*. Counting them here puts their GPU-hours in the row that
# commissioned them, and the campaign total is unaffected because each
# manifest is still counted exactly once.
RUN_PREFIX: dict[str, tuple[str, str]] = {"E10": ("E4", "full3M_")}

# What an experiment is waiting on when the blocker is not compute. Printed
# next to the bar so a partial row is not mistaken for a stalled one.
BLOCKED_ON: dict[str, str] = {
    # Scored 2026-11-14: refs 58331233 (3M) and 58331245 (500k). The last two
    # steps left no manifest because they are a submission and a third party's
    # scoring, not a training run, so the bar reads 3/5 while the experiment is
    # done. The note says which.
    "E10": "SCORED 2026-11-14 -- private 0.14892 (3M) / 0.14080 (500k), which "
           "lands on the S4 rung (macro-AP 0.1534, error 0.0045). The last 2 of "
           "5 steps are a submission and third-party scoring, so they leave no "
           "manifest; see results/E10_ladder_verdict.csv. Still unverified: the "
           "exact weighting of the Leash Average mAP metric.",
}

BAR_FILLED, BAR_EMPTY = "#", "."


def fmt_hms(seconds: float) -> str:
    """Compact duration: 45s, 12m, 1h58m."""
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def progress_bar(done: int, total: int, label: str = "", width: int = 24,
                 mean_sec: float | None = None) -> str:
    """One-line textual bar, safe for a log file as well as a terminal.

    No carriage returns and no ANSI: these lines are written to log files that
    get read back with ``tail``, where a redrawing bar becomes unreadable.
    """
    total = max(1, total)
    frac = min(1.0, done / total)
    fill = int(round(frac * width))
    bar = BAR_FILLED * fill + BAR_EMPTY * (width - fill)
    out = f"[{bar}] {done}/{total} {frac * 100:3.0f}%"
    if label:
        out += f"  {label}"
    if mean_sec and done < total:
        out += f"  eta {fmt_hms(mean_sec * (total - done))}"
    return out


def _read_manifests(exp_id: str) -> list[dict[str, Any]]:
    src, prefix = RUN_PREFIX.get(exp_id, (exp_id, ""))
    d = RUNS / src
    if not d.is_dir():
        return []
    out = []
    lent = [pf for e, (sp, pf) in RUN_PREFIX.items()
            if sp == exp_id and e != exp_id and pf]
    for m in sorted(d.glob(f"{prefix}*/manifest.json")):
        if any(m.parent.name.startswith(pf) for pf in lent):
            continue  # counted in the row that commissioned it
        try:
            out.append(json.loads(m.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue  # being written right now; it will appear next refresh
    return out


def _in_flight(exp_id: str, stale_sec: float = 900.0) -> list[str]:
    """Run directories with a checkpoint but no manifest, touched recently.

    ``train_run`` writes ``last.pt`` every epoch and the manifest only at the
    end, so this is the signature of a run that is still going. A directory
    whose checkpoint has not been touched for ``stale_sec`` is reported as
    stalled rather than live -- that distinction matters after a crash.
    """
    src, prefix = RUN_PREFIX.get(exp_id, (exp_id, ""))
    d = RUNS / src
    if not d.is_dir():
        return []
    live = []
    now = time.time()
    for sub in sorted(d.iterdir()):
        if not sub.is_dir() or (sub / "manifest.json").exists():
            continue
        if not sub.name.startswith(prefix):
            continue
        ck = [p for p in (sub / "last.pt", sub / "best.pt") if p.exists()]
        if not ck:
            continue
        age = now - max(p.stat().st_mtime for p in ck)
        live.append(f"{sub.name} ({'running' if age < stale_sec else f'STALLED {fmt_hms(age)}'})")
    return live


def campaign() -> dict[str, Any]:
    """Collect per-experiment state from disk."""
    rows = []
    total_h = 0.0
    for exp_id, desc, expected, kind in PLAN:
        mans = _read_manifests(exp_id)
        secs = [float(m.get("wall_clock_s", 0.0)) for m in mans]
        gpu_h = sum(secs) / 3600 if kind == "gpu" else 0.0
        total_h += gpu_h
        mean = (sum(secs) / len(secs)) if secs else None
        csvs = sorted(p.name for p in RESULTS.glob(f"{exp_id}_*.csv"))
        rows.append({
            "exp_id": exp_id, "desc": desc, "kind": kind,
            "done": len(mans), "expected": expected,
            "gpu_h": gpu_h, "mean_sec": mean,
            "in_flight": _in_flight(exp_id), "csvs": csvs,
        })
    return {"rows": rows, "total_gpu_h": total_h}


def render(state: dict[str, Any]) -> str:
    lines = [
        "",
        "=" * 78,
        f"  BELKA revision-2 campaign      {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 78,
    ]
    for r in state["rows"]:
        expected = r["expected"]
        if expected:
            # An ETA is a statement that the remainder is compute-bound. When
            # the blocker is a human step it is not, and printing one invites
            # someone to wait four hours for nothing.
            eta = None if r["exp_id"] in BLOCKED_ON else r["mean_sec"]
            bar = progress_bar(r["done"], expected, width=20, mean_sec=eta)
        elif r["done"]:
            bar = f"[{BAR_FILLED * 20}] {r['done']} run(s), no fixed plan"
        else:
            bar = f"[{BAR_EMPTY * 20}] not started"
        flag = "GPU" if r["kind"] == "gpu" else "cpu"
        lines.append(f"\n{r['exp_id']:<4} {flag}  {r['desc']}")
        lines.append(f"      {bar}")
        if r["gpu_h"]:
            lines.append(f"      {r['gpu_h']:.2f} GPU-h spent"
                         + (f", {fmt_hms(r['mean_sec'])}/run" if r["mean_sec"] else ""))
        for f in r["in_flight"]:
            lines.append(f"      -> in flight: {f}")
        if r["exp_id"] in BLOCKED_ON:
            lines.append(f"      note: {BLOCKED_ON[r['exp_id']]}")
        if r["csvs"]:
            lines.append(f"      results: {', '.join(r['csvs'])}")

    lines += [
        "",
        "-" * 78,
        f"  campaign GPU-hours spent: {state['total_gpu_h']:.2f}",
        f"  measured throughput note: see REPRODUCE.md section 3",
        "-" * 78,
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Campaign progress from on-disk artifacts")
    p.add_argument("--watch", type=float, default=0.0,
                   help="refresh every N seconds instead of printing once")
    args = p.parse_args(argv)

    if args.watch <= 0:
        print(render(campaign()))
        return 0
    try:
        while True:
            print(render(campaign()), flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
