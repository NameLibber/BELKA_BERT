"""E20 -- where the parameters actually are.

The manuscript twice described a "46-million parameter" model, once in the
abstract and once, wrongly, as the size of the transformer branch alone. The
number is right for the whole model and wrong for the branch, and neither
occurrence came from anywhere: both were literals.

Counting them properly turns a corrected literal into a result. The
distribution is the interesting part and it bears directly on the paper's
argument: almost all of the parameters sit in the branch that the probes,
the cross-prediction and the agreement analysis all find contributes least.

Counts come from a trained checkpoint's state dict, not from instantiating
the architecture, so what is reported is what was trained.
"""
from __future__ import annotations

import json

import pandas as pd

from ..config import REVISION2
from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, save_csv

# Prefix in the state dict -> the branch a reader would call it.
GROUPS = {
    "encoder.": "smiles_encoder",
    "pool.": "smiles_pool",
    "bb_": "bb_table",
    "fp_": "fp_mlp",
    "head.": "head",
}


def count(cname: str, sid: str, seed: int) -> list[dict] | None:
    import torch

    run = REVISION2 / "runs" / "E4" / f"{cname}_{sid}_FULL_seed{seed}"
    ckpt = run / "best.pt"
    if not ckpt.exists():
        return None
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]

    per: dict[str, int] = {g: 0 for g in GROUPS.values()}
    other = 0
    for k, v in state.items():
        for pref, name in GROUPS.items():
            if k.startswith(pref):
                per[name] += int(v.numel())
                break
        else:
            # Anything unclassified is reported, not folded into a bucket:
            # a silent "other" is how a breakdown stops adding up.
            other += int(v.numel())
    total = sum(per.values()) + other
    rows = [{
        "exp_id": "E20", "analysis": "parameter_counts", "corpus": cname,
        "split_id": sid, "seed": seed, "component": name,
        "n_parameters": n, "frac_of_total": n / total if total else float("nan"),
        "checkpoint": str(ckpt.relative_to(REVISION2)),
        "note": "",
    } for name, n in per.items()]
    if other:
        rows.append({
            "exp_id": "E20", "analysis": "parameter_counts", "corpus": cname,
            "split_id": sid, "seed": seed, "component": "unclassified",
            "n_parameters": other, "frac_of_total": other / total,
            "checkpoint": str(ckpt.relative_to(REVISION2)),
            "note": "did not match any known prefix; reported rather than "
                    "folded into another group",
        })
    rows.append({
        "exp_id": "E20", "analysis": "parameter_counts", "corpus": cname,
        "split_id": sid, "seed": seed, "component": "TOTAL",
        "n_parameters": total, "frac_of_total": 1.0,
        "checkpoint": str(ckpt.relative_to(REVISION2)), "note": "",
    })
    return rows


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E20 -- parameter counts per branch, from a checkpoint")
    p.add_argument("--split", default="S0")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"

    rows = None
    for seed in [int(s) for s in str(args.seeds).split(",") if s.strip()] + [42]:
        rows = count(cname, args.split, seed)
        if rows:
            break
    if not rows:
        print("[e20] no checkpoint found; nothing counted")
        return 1

    save_csv(rows, RESULTS / "E20_parameter_counts.csv")
    (RESULTS / "E20_parameter_counts.manifest.json").write_text(json.dumps({
        "exp_id": "E20", "corpus": cname,
        "source": rows[0]["checkpoint"],
        "method": "sum of numel() over the saved state dict, grouped by "
                  "parameter-name prefix; counts what was trained, not what "
                  "the architecture would instantiate",
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows)
    print("\n" + "=" * 68)
    print("  E20: where the parameters are")
    print("=" * 68)
    for _, r in d.iterrows():
        print(f"  {r.component:16s} {r.n_parameters:>12,}  "
              f"{100 * r.frac_of_total:5.1f}%")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
