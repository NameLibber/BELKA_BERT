"""Emit the manuscript's tables as LaTeX, generated from the results CSVs.

Same contract as ``paper_numbers``: nothing in the manuscript is typed by hand,
so nothing can drift from the evidence. Each table is written to its own file
under ``paper/tables/`` and pulled in with ``\\input``.

Tables emitted:

* ``keys``   -- Section 3, grouping-key audit (E15).
* ``ladder`` -- Section 4, rung geometry (E2 + E15 structural leak).
* ``gap``    -- Section 5, deep minus classical by rung (E6b).
* ``floor``  -- Section 5b, every arm against the retrieval floor (E13/E14).
* ``agree``  -- Section 7, prediction-level agreement at S3 (E12).

Formatting choices that are not cosmetic: every average-precision table carries
the prevalence of the set the number was computed on, because AP is bounded
below by it; and every comparison carries its per-seed agreement count, because
this paper's criterion for an effect is a non-zero mean AND a unanimous
per-seed direction, so a mean without its count is not readable.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common import RESULTS, base_parser

TABLES = Path(__file__).resolve().parents[2] / "paper" / "tables"
RUNG_ORDER = ["S0", "S1", "S2", "S3", "S4"]
RUNG_LABEL = {"S0": "S0 random", "S1": "S1 BB-triplet", "S2": "S2 scaffold",
              "S3": r"S3 $\geq 1$ BB held out", "S4": "S4 all 3 held out"}
ARM_LABEL = {"deep": "BELKA-BERT", "lightgbm": "LightGBM + ECFP4",
             "logreg": "LogReg + ECFP4"}


def esc(s: object) -> str:
    return (str(s).replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def wrap(body: str, header: str, align: str, caption: str, label: str,
         note: str = "", size: str = "\\small", colsep: str | None = None) -> str:
    """One table, in the house style.

    ``size`` and ``colsep`` exist because a table that overflows the text
    block is a defect the compiler reports and nobody reads: the matrix table
    ran 55pt past the margin and still produced a PDF. Narrowing the column
    padding costs nothing a reader notices; a line of type in the margin does.
    """
    out = ["\\begin{table}[tbp]", "\\centering", size,
           f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}"]
    if colsep:
        out.append(f"\\setlength{{\\tabcolsep}}{{{colsep}}}")
    out += [f"\\begin{{tabular}}{{{align}}}", "\\toprule", header, "\\midrule",
            body, "\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(f"\\\\[2pt]\n\\begin{{minipage}}{{\\linewidth}}\\footnotesize "
                   f"{note}\\end{{minipage}}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def _read(name: str) -> pd.DataFrame | None:
    p = RESULTS / name
    if not p.exists():
        print(f"[tables] MISSING {name}; skipping its table")
        return None
    return pd.read_csv(p)


def table_keys(cname: str) -> str | None:
    d = _read("E15_grouping_key_audit.csv")
    if d is None:
        return None
    d = d[d.corpus == cname]
    order = {"DEGENERATE": 0, "WEAK": 1, "BINDS": 2}
    d = d.assign(o=d.verdict.map(order)).sort_values(["o", "n_groups"])
    rows = []
    for _, r in d.iterrows():
        v = r.verdict
        vtex = (r"\textsc{degenerate}" if v == "DEGENERATE"
                else r"\textsc{weak}" if v == "WEAK" else r"\textsc{binds}")
        rows.append(f"\\texttt{{{esc(r.key)}}} & {int(r.n_groups):,} & "
                    f"{int(r.max_group_size):,} & {int(r.n_groups_gt1):,} & "
                    f"{r.frac_rows_in_singleton_group:.4f} & {vtex} \\\\")
    return wrap(
        "\n".join(rows),
        "Grouping key & Groups & Largest & Groups $>1$ & Singleton rows & Verdict \\\\",
        "lrrrrl",
        f"Grouping-key audit over {int(d.n_rows.iloc[0]):,} molecules. A key "
        f"with one group per row cannot constrain any partition, so a grouped "
        f"splitter on it reduces to its ungrouped counterpart.",
        "keys",
        note=r"\texttt{molecule\_smiles} is included as a positive control for "
             r"degeneracy: it is a per-row unique identifier. "
             r"\texttt{bb\_triplet}, the key used in the prior version of this "
             r"work, matches it in every column.")


def table_ladder(cname: str) -> str | None:
    d = _read("E2_ladder_sizes.csv")
    if d is None:
        return None
    d = d[d.corpus == cname]
    leak = _read("E15_structural_leak.csv")
    lk = {}
    if leak is not None:
        leak = leak[leak.corpus == cname]
        lk = leak.groupby("split_id").frac_test_molecules_affected.mean().to_dict()
    rows = []
    for sid in RUNG_ORDER:
        g = d[d.split_id == sid]
        if g.empty:
            continue
        twin = f"{lk[sid]:.4f}" if sid in lk else "--"
        rows.append(f"{RUNG_LABEL[sid]} & {int(g.n_train.mean()):,} & "
                    f"{int(g.n_test.mean()):,} & {g.test_prevalence.mean():.4f} & "
                    f"{g.frac_test_all3_unseen_bb.mean():.4f} & {twin} \\\\")
    return wrap(
        "\n".join(rows),
        "Rung & Train & Test & Prevalence & All 3 unseen & Twinned \\\\",
        "lrrrrr",
        "Geometry of the split ladder, averaged over seeds.",
        "ladder",
        note=r"``Twinned'' is the fraction of test molecules containing at "
             r"least one building block that is ECFP4-identical to a block "
             r"seen in training: a residual structural leak in our own ladder, "
             r"measured rather than assumed (Section~\ref{sec:ladder}).")


def table_gap(cname: str) -> str | None:
    d = _read("E6b_architecture_value.csv")
    if d is None:
        return None
    rows = []
    for sid in RUNG_ORDER:
        for base in ("lightgbm", "logreg"):
            g = d[(d.split_id == sid) & (d.baseline == base)]
            if g.empty:
                continue
            cells = []
            for met in ("micro_AP", "macro_AP"):
                gm = g[g.metric == met]
                if gm.empty:
                    cells += ["--", "--"]
                    continue
                r = gm.iloc[0]
                mark = "" if bool(r.unanimous) else r"^{\dagger}"
                sd = float(r.get("delta_sd_across_seeds", float("nan")))
                # The spread, not just the mean and the count: it is what
                # separates "a small effect" from "a rung that cannot
                # resolve one".
                sd_txt = "" if sd != sd else f" \\pm {sd:.4f}"
                cells.append(f"${r.delta:+.4f}{sd_txt}{mark}$")
                cells.append(f"{int(r.seeds_favouring_deep)}/{int(r.n_paired_seeds)}")
            rows.append(f"{RUNG_LABEL[sid]} & {ARM_LABEL[base]} & "
                        + " & ".join(cells) + " \\\\")
    return wrap(
        "\n".join(rows),
        "Rung & Baseline & $\\Delta$ micro-AP & seeds & $\\Delta$ macro-AP & seeds \\\\",
        "llrcrc",
        "Deep model minus classical baseline, paired within seed.",
        "gap",
        note=r"Each difference is the mean over seeds $\pm$ the across-seed "
             r"standard deviation. $\dagger$ marks a difference whose "
             r"per-seed direction is not unanimous. Seeds are never pooled "
             r"across rungs: S3 and S4 draw a different partition per seed, "
             r"so a spread at those rungs mixes seed variance with split "
             r"variance, which Section~\ref{sec:leakvar} separates.")


def table_floor(cname: str) -> str | None:
    d = _read("E14_floor_comparison.csv")
    if d is None:
        return None
    d = d[d.corpus == cname]
    rows = []
    for sid in RUNG_ORDER:
        for arm in ("deep", "lightgbm", "logreg"):
            g = d[(d.split_id == sid) & (d.arm == arm)]
            if g.empty:
                continue
            cells = []
            for met in ("micro_AP", "macro_AP"):
                gm = g[g.metric == met]
                if gm.empty:
                    cells += ["--", "--"]
                    continue
                r = gm.iloc[0]
                bad = "" if bool(r.clears_floor) else r"^{\ast}"
                cells.append(f"${r.delta:+.4f}{bad}$")
                cells.append(f"{int(r.seeds_above_floor)}/{int(r.n_paired_seeds)}")
            fl = g.iloc[0]
            rows.append(f"{RUNG_LABEL[sid]} & {ARM_LABEL[arm]} & "
                        f"{fl.floor_score:.4f} & " + " & ".join(cells) + " \\\\")
    return wrap(
        "\n".join(rows),
        "Rung & Arm & Floor & $\\Delta$ micro & seeds & $\\Delta$ macro & seeds \\\\",
        "llrrcrc",
        "Every trained arm minus a parameter-free nearest-neighbour retrieval "
        "floor over the same ECFP4 bits, paired within split and seed.",
        "floor",
        note=r"$\ast$ marks an arm that does not clear the floor: either the "
             r"mean difference is negative, or the per-seed direction is not "
             r"unanimous. The floor fits no parameters.")


def table_agree(cname: str, sid: str = "S3") -> str | None:
    d = _read("E12_prediction_agreement.csv")
    if d is None:
        return None
    d = d[(d.corpus == cname) & (d.axis == "micro") & (d.split_id == sid)]
    if d.empty:
        return None
    kind_rank = {"within_architecture_reference": 0, "within_codebase": 1,
                 "cross_architecture": 2, "within_classical": 3}
    g = d.groupby(["pair_kind", "pair"]).agg(
        seeds=("seed", "nunique"), rho=("spearman_rho", "mean"),
        topk=("topk_overlap", "mean"), fp=("topk_fp_jaccard", "mean")).reset_index()
    g = g.assign(o=g.pair_kind.map(kind_rank)).sort_values(["o", "rho"],
                                                           ascending=[True, False])
    rows = []
    for _, r in g.iterrows():
        rows.append(f"\\texttt{{{esc(r.pair)}}} & {int(r.seeds)} & {r.rho:.3f} & "
                    f"{r.topk:.3f} & {r.fp:.3f} \\\\")
    # How many pairs beat the reference is a property of the data, not a fact
    # to assert in prose: an earlier footnote said "pairs below it exceed it",
    # which reads as several when exactly one does.
    ref = g[g.pair_kind == "within_architecture_reference"]
    over = ""
    if not ref.empty:
        r0 = float(ref.rho.iloc[0])
        above = g[(g.pair_kind != "within_architecture_reference") & (g.rho > r0)]
        if len(above) == 1:
            nm = esc(above.pair.iloc[0])
            over = (f" It is a yardstick, not an upper bound: one pair, "
                    f"\\texttt{{{nm}}}, exceeds it.")
        elif len(above) > 1:
            over = (f" It is a yardstick, not an upper bound: {len(above)} "
                    f"pairs exceed it.")
        else:
            over = " No other pair exceeds it here."
    return wrap(
        "\n".join(rows),
        "Pair & Seeds & Spearman $\\rho$ & top-$k$ & FP Jaccard \\\\",
        "lrrrr",
        f"Prediction-level agreement between arms at {sid}, aligned on "
        f"identical molecules.",
        "agree",
        note=r"The reference pair is \texttt{deep|deep\_woBB}, an ablation whose "
             r"aggregate differs by $-0.0002$." + over)


def table_floork(cname: str) -> str | None:
    """The retrieval floor as a function of its one free parameter.

    k = 25 was fixed before the comparison ran, so this is a robustness check
    and not a tuning sweep: the row that matters is the last column, which
    says whether any verdict moved.
    """
    d = _read("E18_floor_k_sensitivity.csv")
    st = _read("E18_verdict_stability.csv")
    if d is None or st is None:
        return None
    d = d[(d.corpus == cname) & (d.metric == "micro_AP")]
    # The floor columns are micro-AP, but the stability column counts BOTH
    # metrics, because that is what section 8's count does. Filtering one and
    # not the other is how a table comes to disagree with the prose citing it.
    st = st[st.corpus == cname]
    if d.empty:
        return None
    col = ("verdict_stable_over_usable_k"
           if "verdict_stable_over_usable_k" in st.columns
           else "verdict_stable_over_k")
    ks = sorted(int(v) for v in d.k.unique())
    rows = []
    for sid in RUNG_ORDER:
        g = d[d.split_id == sid]
        if g.empty:
            continue
        cells = []
        for k in ks:
            gk = g[g.k == k]
            cells.append(f"{gk.floor_score.iloc[0]:.4f}" if len(gk) else "--")
        sg = st[st.split_id == sid]
        n_tot = len(sg)
        n_st = int(sg[col].sum()) if n_tot else 0
        flag = "" if n_tot == n_st else r"$^{\ast}$"
        cells.append(f"{n_st}/{n_tot}{flag}" if n_tot else "--")
        rows.append(f"{RUNG_LABEL[sid]} & " + " & ".join(cells) + " \\\\")
    usable = [k for k in ks if k != 1]
    header = ("Rung & " + " & ".join(f"$k={k}$" for k in ks) +
              r" & stable, $k \geq " + str(min(usable)) + r"$ \\")
    return wrap(
        "\n".join(rows), header, "l" + "r" * len(ks) + "c",
        "The retrieval floor (micro-AP) against its one free parameter, the "
        "neighbourhood size $k$, and whether the clears-floor verdicts of "
        "Table~\\ref{tab:floor} depend on it.",
        "floork",
        note=r"$k=25$ is the value used throughout; it was fixed in the "
             r"floor's design, and it also maximises the floor at the "
             r"\belkaFloorkNmaximised\ easier rungs "
             r"(\belkaFloorkMaximisedrungs). The last column counts the arm verdicts at that "
             r"rung --- both metrics --- whose value is the same at every "
             r"$k \geq 5$. $k=1$ is shown but excluded from that count: a "
             r"single neighbour's label is binary, so average precision "
             r"becomes a function of tie-breaking. A verdict is the dual "
             r"standard of Table~\ref{tab:floor}: positive mean difference "
             r"AND unanimous per-seed direction.")


def table_matrix(cname: str) -> str | None:
    """Sizes and coverage per rung: what exists, and on how many seeds.

    A reviewer should not have to reconstruct the experimental grid from
    prose. Every cell is read from the result files, so a rung that gains an
    arm appears here without anyone editing the table.
    """
    sizes = _read("E2_ladder_sizes.csv")
    if sizes is None:
        return None
    sizes = sizes[sizes.corpus == cname] if "corpus" in sizes.columns else sizes
    if sizes.empty:
        return None

    def seeds_at(fname, extra=None):
        """Seeds per rung in one result file, as {rung: n}."""
        d = _read(fname)
        if d is None or "split_id" not in d.columns or "seed" not in d.columns:
            return {}
        if "corpus" in d.columns and d.corpus.notna().any():
            d = d[d.corpus.fillna(cname) == cname]
        elif "run_id" in d.columns:
            d = d[d.run_id.astype(str).str.startswith(cname)]
        if extra is not None:
            d = extra(d)
        return {k: int(v) for k, v in d.groupby("split_id").seed.nunique().items()}

    deep = {}
    for f, keep in (("E1_split_equivalence.csv", {"S0", "S1"}),
                    ("E2_split_ladder.csv", {"S2", "S3", "S4"})):
        got = seeds_at(f)
        deep.update({k: v for k, v in got.items() if k in keep})
    classical = seeds_at("E6_classical_baselines.csv")
    floor = seeds_at("E13_retrieval_floor.csv",
                     lambda d: d[d.k == 25] if "k" in d.columns else d)
    agree = seeds_at("E12_prediction_agreement.csv")
    repr_ = seeds_at("E8_probes.csv")
    geom = seeds_at("E19_embedding_geometry.csv")

    def cell(m, r):
        return str(m[r]) if m.get(r) else "--"

    rows = []
    for sid in RUNG_ORDER:
        g = sizes[sizes.split_id == sid]
        if g.empty:
            continue
        tr, va, te = (int(g.n_train.mean()), int(g.n_val.mean()),
                      int(g.n_test.mean()))
        disc = int(g.n_discarded.mean())
        prev = float(g.test_prevalence.mean())
        rows.append(
            f"{RUNG_LABEL[sid]} & {tr:,} & {va:,} & {te:,} & {disc:,} & "
            f"{prev:.4f} & {cell(deep, sid)} & {cell(classical, sid)} & "
            f"{cell(floor, sid)} & {cell(agree, sid)} & {cell(repr_, sid)} & "
            f"{cell(geom, sid)} \\\\")
    if not rows:
        return None

    return wrap(
        "\n".join(rows),
        "Rung & train & val & test & unused & prev. & deep & class. & floor & "
        "agree & probe & geom. \\\\",
        "lrrrrrcccccc",
        "The experimental grid: split sizes per rung, and the number of seeds "
        "behind each analysis.",
        "matrix",
        note=r"Sizes are means over seeds; S3 and S4 redraw their partition "
             r"for every seed, so they vary. \emph{unused} is the part of "
             r"the corpus that satisfies neither the training nor the test "
             r"condition at that rung and is discarded. The last six columns "
             r"are seed counts: deep arm, classical arms, retrieval floor, "
             r"prediction agreement, linear probes, embedding geometry. A "
             r"dash is an analysis not run at that rung, and "
             r"Section~\ref{sec:model} and the limitations say why in each "
             r"case.",
        size="\\footnotesize", colsep="3.6pt")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("emit paper/tables/*.tex from the results CSVs")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    TABLES.mkdir(parents=True, exist_ok=True)

    made = []
    for name, fn in (("matrix", table_matrix), ("keys", table_keys),
                     ("ladder", table_ladder),
                     ("gap", table_gap), ("floor", table_floor),
                     ("floork", table_floork), ("agree", table_agree)):
        tex = fn(cname)
        if tex is None:
            continue
        out = TABLES / f"{name}.tex"
        out.write_text(
            f"% Generated by belka.experiments.paper_tables -- DO NOT EDIT.\n{tex}",
            encoding="utf-8")
        made.append(out.name)
        print(f"[tables] wrote {out}")
    print(f"[tables] {len(made)} table(s): {', '.join(made)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
