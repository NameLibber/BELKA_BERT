"""Remove fusion comparison rows for rungs that have no fusion arms.

`E8.fusion_statistics` selected the fusion side of its comparison by variant
alone while filtering the baseline by rung, so running E8 at a rung with no
fusion arms of its own paired S3-trained models against that rung's baseline
and recorded the difference as a result. The deltas it produced were an order
of magnitude larger than the real ones and had the right shape to be believed.

The bug is fixed in `e8.py`, but a process that had already imported the old
module keeps writing those rows until it exits, so this removes them
afterwards. Invalid rows are moved to `results/.backup/`, not deleted: an
error that reached a results file is part of the record.

Run with no arguments after any E8 invocation that covered a rung without
fusion arms.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import pandas as pd

from .common import RESULTS

TARGET = RESULTS / "E8_representation_analysis.csv"
ARMS = RESULTS / "E8_fusion_comparison.csv"
BACKUP = RESULTS / ".backup"


def main(argv: list[str] | None = None) -> int:
    if not TARGET.exists():
        print(f"[clean] {TARGET.name} absent; nothing to do")
        return 0
    if not ARMS.exists():
        print(f"[clean] {ARMS.name} absent; cannot tell which rungs have arms")
        return 1

    trained = set(pd.read_csv(ARMS).split_id.dropna().unique())
    d = pd.read_csv(TARGET)
    bad = d[(d.analysis == "fusion_vs_concat") & (~d.split_id.isin(trained))]
    if bad.empty:
        print(f"[clean] no cross-split fusion rows; arms exist at "
              f"{sorted(trained)}")
        return 0

    BACKUP.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = BACKUP / f"E8_fusion_rows_CROSSSPLIT_BUG_{stamp}.csv"
    bad.to_csv(out, index=False)
    d.drop(bad.index).to_csv(TARGET, index=False)

    print(f"[clean] removed {len(bad)} fusion row(s) at rung(s) "
          f"{sorted(set(bad.split_id))}, which have no trained arms")
    print(f"[clean] preserved at {out}")
    for _, r in bad.iterrows():
        print(f"    {r.split_id} {r.fusion}: AP_fusion={r.AP_fusion:.4f} "
              f"vs AP_concat={r.AP_concat:.4f}  delta={r.delta_AP:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
