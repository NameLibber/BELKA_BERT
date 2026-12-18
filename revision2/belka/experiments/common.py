"""Shared experiment plumbing: corpus caching, featurisation caching, cost gates.

Two things here exist to stop the campaign wasting GPU time:

*   **Corpora and features are built once and cached**, keyed by a config
    hash, then reused across every seed and variant. Tokenisation must never
    land inside the training loop -- that is what made the submitted
    throughput figure (99.5 samples/s) a measurement of the dataloader rather
    than the GPU.
*   **Every experiment projects its cost before training** and refuses to
    exceed the 8 GPU-hour gate without an explicit ``--confirm``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import PROTEINS, SMILES_COL
from ..config import REVISION2, DataConfig, ModelConfig

CORPORA = REVISION2 / "corpora"
FEATURES = REVISION2 / "features"
RESULTS = REVISION2 / "results"
FIGURES = RESULTS / "figures"

# Measured over the ten completed E1 runs, not estimated: aggregate 993
# samples/s counting every forward pass -- training epochs, the per-epoch
# validation pass, and the final test pass -- at batch 32 with length
# bucketing and bf16. Spread across runs was 975-1001, so this is a tight
# number rather than a planning guess. Keeps the paper's batch size 32, so no
# learning-rate rescaling is implied.
#
# The earlier 500 samples/s figure was a deliberate 2x safety margin taken
# before anything had run. It made every projection pessimistic by ~1.6x,
# which is the wrong kind of wrong: it trips the GPU-hour gate on experiments
# that comfortably fit, training the user to wave --confirm through.
THROUGHPUT_SAMPLES_PER_SEC = 993.0
GPU_HOUR_GATE = 8.0


def _tag(cfg: Any, extra: str = "") -> str:
    blob = json.dumps(cfg.__dict__ if hasattr(cfg, "__dict__") else cfg, sort_keys=True, default=str)
    return hashlib.sha1((blob + extra).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# corpora
# ---------------------------------------------------------------------------

# The 500k experimental corpus.
#
# This MUST be built from a full pass over train.parquet, not by row-group
# sampling. The file is ordered by building block 1, and row groups are
# ~1M contiguous rows, so sampling 11 of them yields only ~21 distinct
# position-1 building blocks against the true 271 (measured). That would make
# any position-1 holdout in S3/S4 degenerate and the corpus unrepresentative
# of the library's chemistry. A full pass costs a few minutes, once, cached.
#
# row_group_stride is still the right tool for the selftest, where speed
# matters and BB coverage does not.
PROXY_500K = DataConfig(
    row_group_stride=None,    # full pass: preserves BB vocabulary coverage
    binder_cap=50_000,        # 50k binders + 450k negatives = 500k at 10%
    negative_ratio=9.0,
    neg_sample_frac=0.005,    # ~485k negatives sampled from ~96.9M
    seed=42,
)

FULL_3M = DataConfig(
    row_group_stride=None,    # whole file
    binder_cap=300_000,
    negative_ratio=9.0,
    neg_sample_frac=0.05,
    seed=42,
)


def get_corpus(cfg: DataConfig, name: str, rebuild: bool = False) -> tuple[pd.DataFrame, dict]:
    """Build or load a cached molecule-level corpus plus its provenance."""
    CORPORA.mkdir(parents=True, exist_ok=True)
    pq_path = CORPORA / f"{name}_{_tag(cfg)}.parquet"
    js_path = pq_path.with_suffix(".provenance.json")
    if pq_path.exists() and js_path.exists() and not rebuild:
        print(f"[corpus] cached {pq_path.name}")
        return pd.read_parquet(pq_path), json.loads(js_path.read_text(encoding="utf-8"))

    from ..data import build_corpus

    print(f"[corpus] building {name} ...", flush=True)
    t0 = time.time()
    df, prov = build_corpus(cfg)
    prov["name"] = name
    prov["build_sec"] = round(time.time() - t0, 1)
    prov["cache_path"] = str(pq_path)
    df.to_parquet(pq_path, index=False)
    js_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    a = prov["achieved"]
    print(f"[corpus] {name}: n={a['n_molecules']:,} "
          f"molecule_pos={a['molecule_pos_rate']:.4f} "
          f"micro_prev={a['micro_pair_prevalence']:.4f} "
          f"({prov['build_sec']:.0f}s)")
    return df, prov


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


def get_features(df: pd.DataFrame, name: str, mcfg: ModelConfig, rebuild: bool = False) -> dict[str, Any]:
    """Featurise a corpus once into memmaps; reuse across seeds and variants."""
    from ..featurize import build_fp_memmap, build_token_memmaps

    d = FEATURES / f"{name}_{_tag(mcfg)}"
    d.mkdir(parents=True, exist_ok=True)
    fp_p, ids_p, am_p = d / "fp_packed.npy", d / "tok_input_ids.npy", d / "tok_attention_mask.npy"
    done = d / "done.json"

    if not (done.exists() and all(p.exists() for p in (fp_p, ids_p, am_p))) or rebuild:
        smiles = df[SMILES_COL].tolist()
        print(f"[features] ECFP for {len(smiles):,} molecules ...", flush=True)
        t0 = time.time()
        build_fp_memmap(smiles, fp_p, mcfg)
        print(f"[features] tokenising ...", flush=True)
        build_token_memmaps(smiles, d / "tok", mcfg)
        done.write_text(json.dumps({"n": len(smiles), "sec": round(time.time() - t0, 1),
                                    "model_config": mcfg.__dict__}, indent=2), encoding="utf-8")
        print(f"[features] done in {time.time() - t0:.0f}s -> {d}")
    else:
        print(f"[features] cached {d.name}")

    return {
        "ids": np.load(ids_p, mmap_mode="r"),
        "am": np.load(am_p, mmap_mode="r"),
        "fp": np.load(fp_p, mmap_mode="r"),
        "y": df[list(PROTEINS)].to_numpy().astype(np.float32),
        "dir": d,
    }


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

_campaign_total = 0.0


def _run_samples(n_train: int, n_val: int, n_test: int, epochs: int) -> int:
    """Forward passes in one run: training epochs, a val pass per epoch, one test pass.

    Counting only ``n_train * epochs`` understates any split whose evaluation
    sets are large relative to its training set. That is not a corner case: in
    E2's ladder, S3 trains on 196k molecules but validates on 152k and tests
    on 152k, so evaluation is 49% of the work and a train-only estimate is
    nearly half the real cost.
    """
    return n_train * epochs + n_val * epochs + n_test


def project_cost(runs: list[tuple], epochs: int = 4, confirm: bool = False) -> float:
    """Print projected GPU-hours for a set of runs and enforce the 8 h gate.

    ``runs`` is a list of ``(label, n_runs, n_train)``, or
    ``(label, n_runs, n_train, n_val, n_test)``, or
    ``(label, n_runs, n_train, n_val, n_test, epochs)`` when arms differ in
    epoch count. The three-element form assumes val and test are each 1/7 of
    the corpus, as they are for S0/S1/S2, and warns rather than silently
    mispricing a ladder rung. The six-element form exists because E4's
    ``w/o_FT`` arm skips phase B entirely: charging it four epochs would
    overstate the family's cost and train the operator to wave the gate
    through, which is worse than a wrong number.
    """
    global _campaign_total
    print("\n" + "-" * 76)
    print(f"{'projected cost':<30} {'runs':>5} {'n_train':>10} {'passes/run':>12} {'GPU-h':>8}")
    print("-" * 76)
    total = 0.0
    per_run_h = []
    for entry in runs:
        ep = epochs
        if len(entry) == 6:
            label, n_runs, n_train, n_val, n_test, ep = entry
        elif len(entry) == 5:
            label, n_runs, n_train, n_val, n_test = entry
        else:
            label, n_runs, n_train = entry
            # S0/S1/S2 geometry: train 5/7, val 1/7, test 1/7.
            n_val = n_test = int(round(n_train / 5))
        samples = _run_samples(n_train, n_val, n_test, ep)
        h1 = samples / THROUGHPUT_SAMPLES_PER_SEC / 3600
        h = n_runs * h1
        total += h
        per_run_h.append(h1)
        print(f"{label:<30} {n_runs:>5} {n_train:>10,} {samples:>12,} {h:>8.2f}")
    per_run = max(per_run_h) if per_run_h else 0.0
    _campaign_total += total
    print("-" * 68)
    print(f"{'this experiment':<34} {'':>5} {'':>10} {total:>8.2f}")
    print(f"{'largest single run':<34} {'':>5} {'':>10} {per_run:>8.2f}")
    print(f"{'campaign running total':<34} {'':>5} {'':>10} {_campaign_total:>8.2f}")
    print(f"(at {THROUGHPUT_SAMPLES_PER_SEC:.0f} samples/s, {epochs} epochs/run)")
    print("-" * 68 + "\n")

    if total > GPU_HOUR_GATE and not confirm:
        raise SystemExit(
            f"STOP: projected {total:.2f} GPU-h exceeds the {GPU_HOUR_GATE:.0f} GPU-h gate "
            "(campaign rule 5). Re-run with --confirm to proceed."
        )
    return total


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seeds", default="42,123,456,789,1011")
    p.add_argument("--corpus", default="500k", choices=["500k", "3M"])
    p.add_argument("--confirm", action="store_true", help="acknowledge the >8 GPU-h gate")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--structural-only", action="store_true",
                   help="run the CPU-only analysis and skip all training")
    p.add_argument("--max-runs", type=int, default=None, help="cap runs (for smoke checks)")
    return p


def seeds_of(args) -> list[int]:
    return [int(s) for s in str(args.seeds).split(",") if s.strip()]


def corpus_of(args) -> tuple[DataConfig, str]:
    return (PROXY_500K, "proxy500k") if args.corpus == "500k" else (FULL_3M, "full3M")


def save_csv(rows: list[dict], path: Path) -> Path:
    """Replace a results CSV wholesale, keeping a copy if the table shrinks.

    ``merge_csv`` is the right call for anything accumulated run-by-run; this
    one stays for tables genuinely recomputed in full each time (statistics,
    sizing, audits). The distinction is easy to get wrong and the symptom -- a
    table quietly losing rows -- stays invisible until someone reads the file:
    E1's CSV lost nine of ten rows this way, then lost them again because a
    long-running process still held the pre-fix module in memory.

    A shrink backs the old file up and warns rather than raising. Raising
    would be the stricter guard, but this is called at the *end* of a
    multi-hour GPU sweep, where an exception throws away the run's statistics
    and the operator's evening. Loud and recoverable beats fatal; the data was
    never actually at risk, only the derived table, and ``belka.audit``
    catches the drift on the next check either way.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    if path.exists():
        try:
            old = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            old = pd.DataFrame()
        before = len(old)
        new = pd.DataFrame(flat)

        # A row count is not coverage. E6_statistics went from eight S2 rows
        # to eight S1 rows and the count guard saw nothing to report, so the
        # S0/S2/S3/S4 comparisons vanished without a backup and without a
        # warning -- the one failure mode this function exists to catch. What
        # matters is which (rung, seed) pairs the table still speaks for.
        lost: set = set()
        for col in ("split_id", "seed"):
            if col not in old.columns:
                break
        else:
            def _pairs(d):
                return {(str(a), str(b)) for a, b in
                        zip(d.split_id.astype(str), d.seed.astype(str))}
            lost = _pairs(old) - (_pairs(new) if {"split_id", "seed"}
                                  <= set(new.columns) else set())

        if len(flat) < before or lost:
            bak = path.parent / ".backup" / f"{path.stem}.{int(time.time())}.csv"
            bak.parent.mkdir(parents=True, exist_ok=True)
            bak.write_bytes(path.read_bytes())
            why = (f"{before} rows -> {len(flat)}" if len(flat) < before
                   else f"same row count, but {len(lost)} (rung, seed) "
                        f"combination(s) are no longer covered: "
                        f"{sorted(lost)[:6]}")
            print(f"[WARN] {path.name}: {why}. Previous contents copied to "
                  f"{bak}. A statistics table recomputed over a SUBSET of "
                  f"seeds or splits silently narrows to that subset; re-run "
                  f"the stats-only pass over the full set.", flush=True)
    pd.DataFrame(flat).to_csv(path, index=False)
    print(f"[write] {path}  ({len(flat)} rows)")
    return path


def merge_csv(rows: list[dict], path: Path, key: str = "run_id") -> Path:
    """Accumulate results into a CSV instead of replacing its contents.

    ``save_csv`` writes whatever list it is handed, which is correct inside a
    single sweep but destructive across invocations: running an experiment a
    second time with different seeds starts from an empty ``rows`` list and
    overwrites the first sweep's table. That happened -- E1's ten-run CSV was
    reduced to one row by a three-seed follow-up. The run manifests made it
    recoverable, but a results CSV should not depend on that.

    Rows already present under the same ``key`` are replaced by the newer
    version, so re-running a seed updates it rather than duplicating it.
    """
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
            for r in rows]
    new = pd.DataFrame(flat)
    if path.exists():
        old = pd.read_csv(path)
        if key in old.columns and key in new.columns:
            combined = pd.concat([old, new], ignore_index=True)
            combined = combined.drop_duplicates(subset=[key], keep="last")
        else:
            combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    if key in combined.columns:
        combined = combined.sort_values(key, kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    print(f"[write] {path}  ({len(combined)} rows, {len(new)} from this sweep)")
    return path


def merge_csv_on(rows: list[dict], path: Path, keys: tuple[str, ...]) -> Path:
    """Merge a DERIVED table on the tuple that identifies what a row is about.

    ``merge_csv`` keys on ``run_id``, which derived rows do not have: a
    statistics row is a statement about a *comparison*, a representation row
    about a *branch pair*, an E10 row about a *submission file*. Without a key
    these tables went through ``save_csv``, which is correct only when the
    analysis covers every run -- and a scoped invocation (one corpus, one
    variant, --skip-representation) does not. Then the narrow view silently
    replaces the wide table, and if the row count happens to match, even the
    shrink guard stays quiet.

    Rows whose key tuple is already present are replaced by the newer version,
    so re-running an analysis updates its own rows and leaves every other
    scope's rows standing.
    """
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
             for k, v in r.items()} for r in rows]
    new = pd.DataFrame(flat)
    if not path.exists() or not len(new):
        if not len(new) and path.exists():
            # Nothing to add -- a single-variant sweep has no comparisons to
            # make. Leaving the file untouched is the whole point.
            print(f"[keep] {path}  (no new rows; existing table left intact)")
            return path
        return save_csv(rows, path)
    old = pd.read_csv(path)
    k = [c for c in keys if c in old.columns and c in new.columns]
    combined = pd.concat([old, new], ignore_index=True)
    if k:
        combined = combined.drop_duplicates(subset=k, keep="last")
    else:
        print(f"[WARN] {path.name}: none of {keys} present in both tables; "
              f"appending without dedup.", flush=True)
    combined.to_csv(path, index=False)
    print(f"[write] {path}  ({len(combined)} rows, {len(new)} from this scope, "
          f"keyed on {k or 'nothing'})")
    return path


# Config keys that identify which arm a run belongs to, carried into any
# rebuilt results CSV. Metrics live in extra.test_metrics; these do not.
CONFIG_KNOBS: tuple[str, ...] = (
    "lambda_promiscuity", "pos_weight_mode", "use_pos_weight", "use_dapt",
    "use_fp", "use_bb", "use_smiles", "do_finetune", "permute_bb_ids",
)


def _knobs(cfg: dict) -> dict:
    """Pull arm-identifying knobs out of a manifest config.

    The config is nested one level -- train holds lambda_promiscuity and
    the pos_weight knobs, model holds use_fp/use_bb/use_dapt and
    permute_bb_ids -- so a flat lookup finds nothing, which is how E5's
    rebuild came to blank those columns in the first place.
    """
    out: dict = {}
    for sub in cfg.values():
        if isinstance(sub, dict):
            out.update({k: v for k, v in sub.items() if k in CONFIG_KNOBS})
    out.update({k: v for k, v in cfg.items() if k in CONFIG_KNOBS})
    return out


def _arm_and_corpus(d: dict) -> dict:
    """Recover the ``ablation`` and ``corpus`` columns a rebuild would drop.

    ``variant`` is the MODEL variant, and several arms share one. At E4 the
    optimisation arms -- w/o_FT, w/o_pos_weight, w/o_promisc_reg -- are all
    model variant FULL, so a table that lost the ``ablation`` column let
    ``variant == "FULL"`` select four different training recipes at once.
    Anything pivoting on variant then averaged them into the FULL reference:
    at S3 that inflated it by up to +0.0207 micro-AP, understating every
    ablation measured against it. The run wrote both facts into its note and
    its run_id; only the rebuild path threw them away.

    The note is authoritative because the experiment wrote it. The run_id is
    the fallback, and it carries the arm with the slash stripped (``wo_FT``),
    which is why it is second choice rather than first.
    """
    out: dict = {}
    note = str(d.get("note", "") or "")
    mm = re.search(r"\bablation\s+(\S+)\s", note)
    if mm:
        out["ablation"] = mm.group(1)
    mm = re.search(r"\bcorpus=([^;\s]+)", note)
    if mm:
        out["corpus"] = mm.group(1)

    rid, sid = str(d.get("run_id", "")), str(d.get("split_id", "") or "")
    if "corpus" not in out and sid and f"_{sid}_" in rid:
        out["corpus"] = rid.split(f"_{sid}_", 1)[0]
    if "ablation" not in out and sid and f"_{sid}_" in rid:
        tail = rid.split(f"_{sid}_", 1)[1]
        arm = tail.rsplit("_seed", 1)[0]
        if arm:
            out["ablation"] = arm
    return out


def rebuild_from_manifests(exp_id: str, path: Path, key: str = "run_id") -> Path:
    """Reconstruct a results CSV from run manifests.

    Every run writes its full test metric block into ``extra.test_metrics``,
    so a results CSV is derived data and can always be regenerated. This is
    the recovery path when a CSV is lost or clobbered.
    """
    runs_dir = REVISION2 / "runs" / exp_id
    rows = []
    for m in sorted(runs_dir.glob("*/manifest.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        cfg = d.get("config", {}) or {}
        # Arm-identifying knobs come from the config dict, not the metric
        # block. Without them a rebuild silently blanks the columns that say
        # WHICH arm a row is -- E5's first rebuild left lambda_promiscuity
        # and pos_weight_mode as NaN across all 27 rows, leaving the run_id
        # string as the only record of the sweep axis. An allowlist rather
        # than the whole config: config holds dozens of keys and some would
        # collide with metric names.
        knobs = _knobs(cfg)
        rows.append({
            **d.get("extra", {}).get("test_metrics", {}),
            "exp_id": d["exp_id"], "run_id": d["run_id"], "variant": d.get("variant"),
            "split_id": d.get("split_id"), "seed": d.get("seed"),
            "note": d.get("note", ""), **d.get("row_counts", {}), **knobs,
            **_arm_and_corpus(d),
            "wall_clock_s": d.get("wall_clock_s"),
            "rebuilt_from": "manifest.json",
        })
    if not rows:
        raise SystemExit(f"no manifests under {runs_dir}")
    return merge_csv(rows, path, key=key)
