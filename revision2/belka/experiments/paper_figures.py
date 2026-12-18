"""Emit the manuscript's figures from the results CSVs.

Same contract as ``paper_numbers`` and ``paper_tables``: generated, never drawn
by hand, so a figure cannot disagree with the table beside it.

Design decisions that are not taste:

* **Three categorical colours, validated.** The arm palette
  (#0072B2 / #D55E00 / #009E73) was checked with the dataviz validator and
  passes the lightness band, chroma floor, CVD separation (worst adjacent
  deutan dE 11.0), the normal-vision floor (25.8) and contrast against the
  surface. It is not eyeballed.
* **The retrieval floor is NOT a fourth series.** It is the reference the other
  three are measured against, so it is drawn in neutral ink as a baseline --
  a dashed line in panel A, the zero line in panel B. Giving it a categorical
  hue would read as a peer model, which is exactly the misreading the paper
  exists to prevent; the validator agrees, rejecting a gray in a categorical
  slot for insufficient chroma.
* **Per-seed points are plotted, not just means.** This paper's criterion for
  an effect requires a unanimous per-seed direction, so a mean alone is not
  readable. Points are jittered only along the categorical axis.
* **No dual axes anywhere**, and AP is never shown without its prevalence,
  which is drawn as its own baseline because AP is bounded below by it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS, base_parser

FIGS = Path(__file__).resolve().parents[2] / "paper" / "figures"

ARM_C = {"deep": "#0072B2", "lightgbm": "#D55E00", "logreg": "#009E73"}
ARM_L = {"deep": "BELKA-BERT", "lightgbm": "LightGBM + ECFP4",
         "logreg": "LogReg + ECFP4"}
INK, INK_MUTED, GRID = "#1f2328", "#5a6169", "#dcdfe3"
RUNGS = ["S0", "S1", "S2", "S3", "S4"]
RUNG_TICK = ["S0\nrandom", "S1\nBB-triplet", "S2\nscaffold",
             "S3\n$\\geq$1 held out", "S4\nall 3 held out"]


def _style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=3)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _read(name):
    p = RESULTS / name
    if not p.exists():
        print(f"[figures] MISSING {name}")
        return None
    return pd.read_csv(p)


def fig_floor(cname: str, metric: str = "macro_AP"):
    """Two panels: absolute performance over the floor, and the gap to it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e14 = _read("E14_floor_comparison.csv")
    e13 = _read("E13_retrieval_floor.csv")
    if e14 is None or e13 is None:
        return None
    e14 = e14[(e14.corpus == cname) & (e14.metric == metric)]
    e13 = e13[e13.corpus == cname]
    present = [r for r in RUNGS if (e14.split_id == r).any()]
    x = {r: i for i, r in enumerate(present)}

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # -- panel A: absolute score, with the floor as a reference baseline ----
    fl = e13.groupby("split_id")[metric].mean()
    a.plot([x[r] for r in present], [fl.get(r, np.nan) for r in present],
           color=INK_MUTED, lw=1.6, ls="--", marker="o", ms=4.5, zorder=2,
           label="Retrieval floor (no parameters)")
    for arm, c in ARM_C.items():
        g = e14[e14.arm == arm]
        if g.empty:
            continue
        # NaN at a rung the arm was never run on, so the line BREAKS there.
        # Plotting only the rungs that exist draws a segment straight through
        # the missing tick, which reads as a measured value. The classical arms
        # have no S2, and a reader should see a gap, not an interpolation.
        ys = [float(g[g.split_id == r].arm_score.iloc[0])
              if (g.split_id == r).any() else np.nan for r in present]
        a.plot([x[r] for r in present], ys, color=c, lw=2.0, marker="o",
               ms=5.5, zorder=3, label=ARM_L[arm])
    prev = e13.groupby("split_id").micro_prevalence.mean()
    a.plot([x[r] for r in present], [prev.get(r, np.nan) for r in present],
           color=GRID, lw=1.4, ls=":", zorder=1, label="Prevalence")
    a.set_xticks(range(len(present)))
    a.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in present])
    a.set_ylabel(f"{metric.replace('_', '-')}", color=INK, fontsize=9)
    a.set_title("A  Performance collapses with split rigour",
                color=INK, fontsize=9.5, loc="left", pad=46)
    a.set_ylim(0, None)
    _style(a)
    # Not "lower left": the prevalence line runs along the bottom of this
    # panel, and the legend's own prevalence swatch was drawn on top of it.
    # Across the top, outside the axes, nothing can collide.
    a.legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED,
             loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
             columnspacing=1.2, handlelength=1.5)

    # -- panel B: distance from the floor, with per-seed points ------------
    b.axhline(0, color=INK_MUTED, lw=1.3, zorder=2)
    for arm, c in ARM_C.items():
        g = e14[e14.arm == arm]
        if g.empty:
            continue
        ys = []
        for r in present:
            gg = g[g.split_id == r]
            if gg.empty:
                ys.append(np.nan)          # break the line; see panel A note
                continue
            ys.append(float(gg.delta.iloc[0]))
            per = str(gg.per_seed_delta.iloc[0]).split(";")
            vals = [float(v) for v in per if v]
            jit = np.linspace(-0.13, 0.13, max(len(vals), 1))
            b.scatter(np.full(len(vals), x[r]) + jit, vals, s=9, color=c,
                      alpha=0.45, linewidths=0, zorder=3)
        b.plot([x[r] for r in present], ys, color=c, lw=2.0, marker="o",
               ms=5.5, zorder=4, label=ARM_L[arm])
    b.set_xticks(range(len(present)))
    b.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in present])
    b.set_ylabel("arm $-$ retrieval floor", color=INK, fontsize=9)
    b.set_title("B  Below the line is worse than a lookup table",
                color=INK, fontsize=9.5, loc="left", pad=8)
    _style(b)
    b.legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED, loc="upper right")

    fig.tight_layout()
    out = FIGS / f"floor_{metric}.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_gap(cname: str):
    """The architecture's measured advantage, by rung, with per-seed points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = _read("E6b_architecture_value.csv")
    if d is None:
        return None
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    ax.axhline(0, color=INK_MUTED, lw=1.3, zorder=2)
    # Keep the SAME rung axis as the floor figure, including rungs this
    # comparison cannot be made on. Dropping S2 here would give two adjacent
    # figures different x-axes for the same ladder, which invites a reader to
    # line them up and mis-register them. A visible gap says "not measured";
    # a missing tick says nothing at all.
    present = [r for r in RUNGS if (d.split_id == r).any()
               or r in set(RUNGS[:RUNGS.index(max(
                   (s for s in RUNGS if (d.split_id == s).any()),
                   key=RUNGS.index)) + 1])]
    x = {r: i for i, r in enumerate(present)}

    nonunanimous: list[tuple[float, float, str]] = []
    for base, c in (("lightgbm", ARM_C["lightgbm"]), ("logreg", ARM_C["logreg"])):
        g = d[(d.baseline == base) & (d.metric == "macro_AP")]
        if g.empty:
            continue
        ys = []
        for r in present:
            gg = g[g.split_id == r]
            if gg.empty:
                ys.append(np.nan)      # break the line rather than interpolate
                continue
            ys.append(float(gg.delta.iloc[0]))
            vals = [float(v) for v in str(gg.per_seed_delta.iloc[0]).split(";") if v]
            jit = np.linspace(-0.13, 0.13, max(len(vals), 1))
            ax.scatter(np.full(len(vals), x[r]) + jit, vals, s=9, color=c,
                       alpha=0.45, linewidths=0, zorder=3)
            # Mark where the per-seed direction stops being unanimous: that is
            # the paper's criterion failing, not a footnote to it.
            if not bool(gg.unanimous.iloc[0]):
                # Marked ON the point, not labelled beside it. A floating
                # "not unanimous" has to go somewhere, and the only free
                # space at that rung is inside the other arm's per-seed
                # scatter: it printed over green points while describing an
                # orange one. A hollow marker cannot be misattributed, and
                # the footnote says what it means.
                nonunanimous.append((x[r], float(gg.delta.iloc[0]), c))
        ax.plot([x[r] for r in present], ys, color=c, lw=2.0, marker="o",
                ms=5.5, zorder=4, label=f"vs {ARM_L[base]}")
    for px, py, pc in nonunanimous:
        ax.plot([px], [py], marker="o", ms=5.5, markerfacecolor="white",
                markeredgecolor=pc, markeredgewidth=1.8, zorder=5)

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in present])
    ax.set_ylabel("BELKA-BERT $-$ baseline (macro-AP)", color=INK, fontsize=9)
    ax.set_title("The measured value of the architecture,\n"
             "by how strictly the split separates",
             color=INK, fontsize=9.5, loc="left", pad=8)
    _style(ax)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED)
    fig.text(0.5, -0.02,
             "Light points are per-seed values. A hollow marker is a rung "
             "where the per-seed direction is not unanimous.\nS2 is absent "
             "because no classical arm was trained at the scaffold rung.",
             ha="center", va="top", fontsize=7, color=INK_MUTED)
    fig.tight_layout()
    out = FIGS / "gap_by_rung.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    p = base_parser("emit paper/figures/* from the results CSVs")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    FIGS.mkdir(parents=True, exist_ok=True)
    made = []
    for fn, a in ((fig_floor, (cname, "macro_AP")), (fig_floor, (cname, "micro_AP")),
                  (fig_gap, (cname,))):
        out = fn(*a)
        if out:
            made.append(out.name)
            print(f"[figures] wrote {out}")
    print(f"[figures] {len(made)} figure(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
