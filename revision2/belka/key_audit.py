"""Does a grouped split's grouping key actually bind?

A grouped cross-validator guarantees that no group straddles a fold. It does
not guarantee that the constraint means anything, and the failure is silent in
the worst possible way: when every group holds exactly one sample, the grouped
splitter reduces exactly to its ungrouped counterpart. ``StratifiedGroupKFold``
on singleton groups is ``StratifiedKFold``. Nothing warns, because nothing is
wrong with the splitter -- the degeneracy is in the key.

The downstream claim then becomes vacuous rather than false, which is harder to
catch on review. "We confirmed zero building-block-triplet overlap between
train and test" is *true by construction* when every molecule has its own
triplet: the overlap could not have been anything but zero, so the sentence
reports no evidence at all while reading exactly like evidence.

This module is the check that catches it, and it is three numbers: how many
rows, how many groups, and how big the largest group is. If groups equal rows,
the key does not bind.

Usage::

    from belka.key_audit import audit_key
    audit_key(df, df["bb1"] + df["bb2"] + df["bb3"], name="bb_triplet")

``verdict`` is the field to read. It is ``DEGENERATE`` when the key cannot
constrain any split, ``WEAK`` when it constrains so little that the resulting
partition is close to random, and ``BINDS`` otherwise.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

# A key that leaves most rows in their own group constrains almost nothing: the
# fraction of rows a splitter could still place on either side is ~the
# singleton fraction. 0.99 is deliberately permissive -- a key has to be nearly
# perfectly degenerate to be called DEGENERATE, so the verdict is hard to argue
# with when it fires.
DEGENERATE_SINGLETON_FRAC = 0.99
WEAK_SINGLETON_FRAC = 0.90


def audit_key(values: Sequence[Any], name: str = "key",
              n_rows: int | None = None) -> dict[str, Any]:
    """Summarise whether grouping on ``values`` can constrain a split.

    ``values`` is the grouping key, one entry per row, exactly as it would be
    handed to a grouped splitter's ``groups=`` argument.
    """
    s = pd.Series(np.asarray(values, dtype=object))
    n = int(n_rows if n_rows is not None else len(s))
    if n == 0:
        raise ValueError("empty key")
    sizes = s.value_counts()
    n_groups = int(len(sizes))
    largest = int(sizes.iloc[0]) if n_groups else 0
    n_singleton = int((sizes == 1).sum())
    frac_singleton_rows = n_singleton / n
    frac_in_largest = largest / n

    if n_groups == n or frac_singleton_rows >= DEGENERATE_SINGLETON_FRAC:
        verdict = "DEGENERATE"
        why = (f"{n_groups:,} group(s) over {n:,} row(s); "
               f"{100 * frac_singleton_rows:.2f}% of rows are alone in their "
               f"group. A grouped splitter on this key reduces to its "
               f"ungrouped counterpart, so any 'no overlap' claim it supports "
               f"is true by construction and carries no information.")
    elif frac_singleton_rows >= WEAK_SINGLETON_FRAC:
        verdict = "WEAK"
        why = (f"{100 * frac_singleton_rows:.2f}% of rows are singletons; the "
               f"key constrains only the remaining "
               f"{100 * (1 - frac_singleton_rows):.2f}%.")
    else:
        verdict = "BINDS"
        why = (f"{n_groups:,} group(s) over {n:,} row(s); median group size "
               f"{float(sizes.median()):.1f}, largest {largest:,}.")

    return {
        "key": name,
        "n_rows": n,
        "n_groups": n_groups,
        "groups_per_row": n_groups / n,
        "max_group_size": largest,
        "median_group_size": float(sizes.median()) if n_groups else float("nan"),
        "mean_group_size": float(n / n_groups) if n_groups else float("nan"),
        "n_singleton_groups": n_singleton,
        "frac_rows_in_singleton_group": frac_singleton_rows,
        "frac_rows_in_largest_group": frac_in_largest,
        "n_groups_gt1": int((sizes > 1).sum()),
        "verdict": verdict,
        "explanation": why,
    }


def audit_keys(df: pd.DataFrame, keys: dict[str, Sequence[Any]]) -> pd.DataFrame:
    """``audit_key`` over several candidate keys, newest-first by severity."""
    rows = [audit_key(v, name=k, n_rows=len(df)) for k, v in keys.items()]
    order = {"DEGENERATE": 0, "WEAK": 1, "BINDS": 2}
    rows.sort(key=lambda r: (order[r["verdict"]], r["groups_per_row"]))
    return pd.DataFrame(rows)


def assert_binds(values: Sequence[Any], name: str = "key") -> dict[str, Any]:
    """``audit_key`` that raises on a key which cannot constrain a split.

    Intended for the top of a split function, so a degenerate key fails the run
    rather than producing a partition whose guarantee is vacuous.
    """
    r = audit_key(values, name=name)
    if r["verdict"] == "DEGENERATE":
        raise ValueError(f"grouping key {name!r} does not bind: {r['explanation']}")
    return r
