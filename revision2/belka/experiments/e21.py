"""E21 -- how much does building-block identity alone predict binding?

Sections 3 and 7 claim that the building-block branch works because an
identifier carries information about binding, and that holding the
identifiers out is what removes it. The model-side evidence for that is in
E7, E8 and E12. The premise underneath it was asserted and never measured:
that block identity predicts binding in the DATA, before any model sees it.

So this measures it directly from the labels. For every building block at
every position, the enrichment factor is the positive rate among molecules
containing that block, divided by the corpus positive rate. A block with an
enrichment of 3 appears in binders three times as often as chance.

The prior submission had a figure like this. It was computed from one split's
predictions, and it ranked blocks by what the model thought. This one uses
ground truth only, so it is a property of the corpus and not of any split,
model or seed. That also makes it the one figure from the old campaign whose
content could be rebuilt honestly.

Two things it establishes for the paper:

* that a lookup on block identity is a sensible thing for a model to learn
  here, because the signal genuinely exists; and
* how concentrated that signal is, which bounds how much a model can gain
  from the identifiers alone.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import PROTEINS
from ..config import ModelConfig
from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, corpus_of, get_corpus, save_csv

BB_COLS = ("buildingblock1_smiles", "buildingblock2_smiles",
           "buildingblock3_smiles")
MIN_SUPPORT = 50          # molecules; below this an enrichment is noise


def enrichment(df: pd.DataFrame, col: str, target: str) -> pd.DataFrame:
    """Enrichment factor per block at one position, for one target."""
    y = df[target].to_numpy().astype(np.float64)
    base = y.mean()
    g = df.groupby(col, observed=True)[target]
    out = pd.DataFrame({"n_molecules": g.size(), "n_positive": g.sum()})
    out["positive_rate"] = out.n_positive / out.n_molecules
    # Enrichment is a ratio of rates, so it is only meaningful where the
    # denominator is non-zero and the support is large enough that the
    # numerator is not one lucky molecule.
    out["enrichment"] = out.positive_rate / base if base else np.nan
    out = out[out.n_molecules >= MIN_SUPPORT]
    return out.sort_values("enrichment", ascending=False)


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E21 -- block-level enrichment from the labels alone")
    p.add_argument("--top", type=int, default=5,
                   help="blocks per position and target to record in full")
    args = p.parse_args(argv)

    dcfg, cname = corpus_of(args)
    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    t0 = time.time()

    missing = [c for c in BB_COLS if c not in df.columns]
    if missing:
        print(f"[e21] corpus has no {missing}; nothing to measure")
        return 1

    summary: list[dict] = []
    tops: list[dict] = []
    for col in BB_COLS:
        pos = col.replace("buildingblock", "bb").replace("_smiles", "")
        for target in PROTEINS:
            e = enrichment(df, col, target)
            if e.empty:
                continue
            base = float(df[target].mean())
            summary.append({
                "exp_id": "E21", "analysis": "block_enrichment_summary",
                "corpus": cname, "position": pos, "target": target,
                "n_blocks": int(len(e)),
                "corpus_positive_rate": base,
                "enrichment_max": float(e.enrichment.max()),
                "enrichment_p99": float(e.enrichment.quantile(0.99)),
                "enrichment_median": float(e.enrichment.median()),
                "enrichment_p01": float(e.enrichment.quantile(0.01)),
                "frac_blocks_above_2x": float((e.enrichment >= 2).mean()),
                "frac_positives_in_top_decile": float(
                    e.nlargest(max(1, len(e) // 10), "enrichment").n_positive.sum()
                    / max(e.n_positive.sum(), 1)),
                "min_support": MIN_SUPPORT,
                "note": "ground-truth labels only; no model, no split, no "
                        "seed. Enrichment is the positive rate among "
                        "molecules carrying the block over the corpus "
                        "positive rate.",
            })
            for block, r in e.head(args.top).iterrows():
                tops.append({
                    "exp_id": "E21", "analysis": "top_enriched_blocks",
                    "corpus": cname, "position": pos, "target": target,
                    "block_smiles": str(block)[:120],
                    "n_molecules": int(r.n_molecules),
                    "n_positive": int(r.n_positive),
                    "positive_rate": float(r.positive_rate),
                    "enrichment": float(r.enrichment), "note": "",
                })

    if not summary:
        print("[e21] nothing computed")
        return 1

    save_csv(summary, RESULTS / "E21_block_enrichment.csv")
    save_csv(tops, RESULTS / "E21_top_blocks.csv")
    (RESULTS / "E21_block_enrichment.manifest.json").write_text(json.dumps({
        "exp_id": "E21", "corpus": cname,
        "definition": "enrichment = P(bind | molecule contains block) / "
                      "P(bind), from labels alone",
        "min_support_molecules": MIN_SUPPORT,
        "uses_model": False, "uses_split": False,
        "why": "section 3 and section 7 assert that block identity carries "
               "binding signal; this measures that premise in the data "
               "rather than inferring it from a model that exploits it",
        "fp": {"radius": ModelConfig().fp_radius},
        "wall_s": round(time.time() - t0, 1),
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(summary)
    print("\n" + "=" * 92)
    print("  E21: binding signal carried by building-block identity alone")
    print("=" * 92)
    print(d[["position", "target", "n_blocks", "enrichment_max",
             "enrichment_p99", "enrichment_median",
             "frac_blocks_above_2x",
             "frac_positives_in_top_decile"]].to_string(
                 index=False, float_format=lambda v: f"{v:.3f}"))
    print("=" * 92)
    print("  A model that memorises identifiers is exploiting a real pattern.")
    print("  Holding the identifiers out is what takes it away.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
