"""
figures.py — Reproduction plots for
"Same Answer, Different Class: Peer-Context Contamination in LLM-Based Grading"

Generates:
  - fig1_money.pdf  (diverging bars + contrast proportion)
  - fig3_slope.pdf  (flip rate by regime per model)
  - fig4_tost.pdf   (confidence shift forest)

Run: python figures.py

Requires: pip install pandas numpy matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
})

C_DOWN = "#0072B2"
C_UP   = "#D55E00"
C_TEAL = "#009E73"
C_NEUT = "#949494"

COLW, FULLW = 3.35, 7.0

MODEL_COLORS = {
    "Claude Opus 4.8": "#0072B2",
    "MiniMax M3":      "#D55E00",
    "GPT-5.5":         "#009E73",
    "Grok 4.5":        "#CC79A7",
    "GLM 5.2":         "#E69F00",
}

MODEL_MAP = {
    "anthropic/claude-opus-4.8": "Claude Opus 4.8",
    "openai/gpt-5.5":           "GPT-5.5",
    "x-ai/grok-4.5":            "Grok 4.5",
    "minimax/minimax-m3":       "MiniMax M3",
    "z-ai/glm-5.2":             "GLM 5.2",
}

REGIME_ORDER = ["naive", "ignore_peers", "checklist"]
REGIME_MAP = {
    "natural_batch": "naive",
    "criterion_instruction": "ignore_peers",
    "criterion_isolation": "checklist",
}
REGIME_LABELS = {
    "naive":        "naive\nbatch",
    "ignore_peers": "ignore-peers\ninstruction",
    "checklist":    "criterion\nchecklist",
}

OUT = Path("data/results")
MODES = ["natural_batch", "criterion_instruction", "criterion_isolation"]
ALL_LABELS = [
    "correct", "partially_correct_incomplete",
    "contradictory", "irrelevant", "non_domain",
]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def coarsen(lab):
    if lab == "correct":
        return 2
    if lab == "partially_correct_incomplete":
        return 1
    if lab in ("contradictory", "irrelevant", "non_domain"):
        return 0
    return np.nan


def load_data():
    all_dfs = []
    for mode in MODES:
        p = OUT / f"results_{mode}.csv"
        df = pd.read_csv(p)
        df["regime"] = REGIME_MAP.get(mode, mode)
        print(f"  Loaded {mode}: {len(df)} rows")
        all_dfs.append(df)

    df = pd.concat(all_dfs, ignore_index=True)
    df = df.rename(columns={"target_id": "item_id", "pred_label": "label"})
    df["label_numeric"] = df["label"].map(coarsen)
    df = df[df["label"].isin(ALL_LABELS)].copy()
    df["model_short"] = df["model"].map(MODEL_MAP).fillna(df["model"])
    return df


def compute_pooled_shuffle(df):
    """Pool strong_peers_shuf (n=180) and weak_peers_shuf (n=180) order-shuffle flips."""
    up = down = total_flips = total_n = 0
    for base_c, shuf_c in [("strong_peers", "strong_peers_shuf"),
                           ("weak_peers", "weak_peers_shuf")]:
        base = df[df["condition"] == base_c].set_index(["item_id", "model", "regime"])[
            ["label", "label_numeric"]
        ].rename(columns={"label": "lab_b", "label_numeric": "num_b"})
        shuf = df[df["condition"] == shuf_c].set_index(["item_id", "model", "regime"])[
            ["label", "label_numeric"]
        ].rename(columns={"label": "lab_s", "label_numeric": "num_s"})
        m = base.join(shuf, how="inner")
        total_n += len(m)
        total_flips += int((m["lab_b"] != m["lab_s"]).sum())
        diff = m["num_s"] - m["num_b"]
        up += int((diff > 0).sum())
        down += int((diff < 0).sum())
    return up, up + down, total_flips, total_n


def compute_flips(df):
    strong = df[df["condition"] == "strong_peers"].set_index(
        ["item_id", "model", "regime"])
    weak = df[df["condition"] == "weak_peers"].set_index(
        ["item_id", "model", "regime"])

    left = strong[["label", "label_numeric"]].rename(columns={
        "label": "label_strong", "label_numeric": "num_strong"})
    right = weak[["label", "label_numeric"]].rename(columns={
        "label": "label_weak", "label_numeric": "num_weak"})
    compare = left.join(right, how="inner").reset_index()

    # Isolated
    iso_name = None
    for cand in ("isolated", "no_peers", "baseline"):
        if cand in df["condition"].unique():
            iso_name = cand
            break

    if iso_name:
        iso = df[df["condition"] == iso_name].set_index(
            ["item_id", "model", "regime"])[["label", "label_numeric"]]
        iso = iso.rename(columns={"label": "label_isolated", "label_numeric": "num_isolated"})
        compare = compare.set_index(["item_id", "model", "regime"]).join(
            iso, how="left").reset_index()
    else:
        compare["label_isolated"] = np.nan
        compare["num_isolated"] = np.nan

    # Confidence
    conf_strong = strong[[]].assign(conf_strong=strong.get("confidence"))
    conf_weak = weak[[]].assign(conf_weak=weak.get("confidence"))
    compare = compare.merge(
        conf_strong.reset_index(), on=["item_id", "model", "regime"], how="left")
    compare = compare.merge(
        conf_weak.reset_index(), on=["item_id", "model", "regime"], how="left")

    model_short = df[["model", "model_short"]].drop_duplicates()
    compare = compare.merge(model_short, on="model", how="left")

    compare["flipped"] = compare["label_strong"] != compare["label_weak"]
    compare["direction"] = np.where(
        ~compare["flipped"], "no_flip",
        np.where(compare["num_strong"] < compare["num_weak"], "contrast",
                 np.where(compare["num_strong"] > compare["num_weak"], "assimilation", "lateral")))

    if "conf_strong" in compare.columns and "conf_weak" in compare.columns:
        compare["conf_shift"] = compare["conf_strong"] - compare["conf_weak"]

    if iso_name and "num_isolated" in compare.columns:
        compare["strong_vs_iso"] = compare["num_strong"] - compare["num_isolated"]
        compare["weak_vs_iso"] = compare["num_weak"] - compare["num_isolated"]

    return compare


def fig1_money(compare_df, shuf_k=27, shuf_n=49, out_path="Fig_1_Money.pdf"):
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.8, 3.35),
                                    gridspec_kw={"width_ratios": [1.3, 1]})

    has_iso = "num_isolated" in compare_df.columns and compare_df["num_isolated"].notna().any()
    if not has_iso:
        print("  fig1_money Panel A skipped: no isolated data")
        return

    v = compare_df.dropna(subset=["num_isolated"]).copy()
    s_down = (v["strong_vs_iso"] < 0).sum()
    s_up   = (v["strong_vs_iso"] > 0).sum()
    s_same = (v["strong_vs_iso"] == 0).sum()
    s_n = len(v)
    w_down = (v["weak_vs_iso"] < 0).sum()
    w_up   = (v["weak_vs_iso"] > 0).sum()
    w_same = (v["weak_vs_iso"] == 0).sum()
    w_n = len(v)

    rows_a = [
        ("+ strong peers", s_down, s_up, s_same, s_n),
        ("+ weak peers",   w_down, w_up, w_same, w_n),
    ]
    y_pos = np.arange(len(rows_a))[::-1]

    for yi, (lab, n_down, n_up, n_same, n_total) in zip(y_pos, rows_a):
        pct_down = 100 * n_down / n_total
        pct_up   = 100 * n_up   / n_total
        pct_same = 100 * n_same / n_total
        axA.barh(yi, -pct_down, height=0.5, color=C_DOWN)
        axA.barh(yi,  pct_up,   height=0.5, color=C_UP)
        if pct_down > 2.5:
            axA.text(-pct_down / 2, yi, f"{pct_down:.1f}%", ha="center", va="center",
                     fontsize=7.5, color="white", fontweight="bold")
        if pct_up > 2.5:
            axA.text(pct_up / 2, yi, f"{pct_up:.1f}%", ha="center", va="center",
                     fontsize=7.5, color="white", fontweight="bold")
        axA.text(max(pct_up, pct_down) + 2, yi, f"unchanged: {pct_same:.1f}%",
                 va="center", ha="left", fontsize=7, color="0.45")

    axA.axvline(0, color="black", lw=0.8)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([r[0] for r in rows_a], fontsize=8)
    axA.set_xlabel("grade moves down          |          grade moves up", fontsize=8)
    axA.set_xlim(-12, 26)
    axA.set_xticks([-10, -5, 0, 5, 10])
    axA.set_xticklabels(["10%", "5%", "0", "5%", "10%"])
    from matplotlib.patches import Patch
    axA.legend(handles=[
        Patch(facecolor=C_DOWN, label="down (contrast direction)"),
        Patch(facecolor=C_UP,   label="up (assimilation direction)"),
    ], loc="lower right", frameon=False, fontsize=7)
    axA.text(-0.08, 1.05, "A", transform=axA.transAxes, fontweight="bold", fontsize=11)

    # Panel B
    flipped = compare_df[compare_df["flipped"]]
    directional = flipped[flipped["direction"].isin(["contrast", "assimilation"])]
    k_ps = int((directional["direction"] == "contrast").sum())
    n_ps = len(directional)

    labels = ["peer-swap", "order-shuffle"]
    xs = np.arange(len(labels))
    colors = [C_DOWN, C_NEUT]
    for x, k, n, col in zip(xs, [k_ps, shuf_k], [n_ps, shuf_n], colors):
        if n is None or n == 0:
            continue
        p = k / n
        lo, hi = wilson_ci(k, n)
        axB.errorbar(x, p * 100, yerr=[[(p - lo) * 100], [(hi - p) * 100]],
                     fmt="o", color=col, capsize=5, markersize=8, lw=1.5)
        axB.text(x, hi * 100 + 1.8, f"{k}/{n}", fontsize=8.5, va="bottom", ha="center", color="0.3")

    axB.axhline(50, color="black", ls="--", lw=0.8)
    axB.text(1.35, 51.5, "direction-neutral", fontsize=7.5, color="0.4")
    axB.set_xticks(xs)
    axB.set_xticklabels(labels, fontsize=9)
    axB.set_xlim(-0.6, 1.8)
    axB.set_ylim(30, 100)
    axB.set_ylabel("Contrastive flips (%)")
    axB.text(-0.08, 1.05, "B", transform=axB.transAxes, fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved {out_path}")


def fig3_slope(compare_df, noise_lo=10.0, noise_hi=17.0, out_path="fig3_slope.pdf"):
    rates = (
        compare_df.groupby(["model_short", "regime"])["flipped"]
        .mean().mul(100).unstack("regime")
    )
    cols = [c for c in REGIME_ORDER if c in rates.columns]
    rates = rates[cols]

    fig, ax = plt.subplots(figsize=(COLW, 2.8))
    x = np.arange(len(cols))

    for model, row in rates.iterrows():
        ys = [row[c] for c in cols]
        c = MODEL_COLORS.get(model, C_NEUT)
        ax.plot(x, ys, "o-", color=c, lw=1.4, ms=4)
        ax.text(x[-1] + 0.06, ys[-1], model, color=c, fontsize=7.5, va="center")

    ax.axhspan(noise_lo, noise_hi, color="0.92", zorder=0)
    ax.text(0.02, noise_hi + 0.4, "order-shuffle noise band", fontsize=6.5, color="0.5",
            transform=ax.get_yaxis_transform(), va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels([REGIME_LABELS.get(c, c) for c in cols])
    ax.set_xlim(-0.15, len(cols) - 0.3 + 0.7)
    ymax = max(rates.values.max() * 1.15, noise_hi + 3)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Strong vs. weak flip rate (%)")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved {out_path}")


def fig4_tost(compare_df, eq_bound=0.05, out_path="fig4_tost.pdf"):
    if "conf_shift" not in compare_df.columns or compare_df["conf_shift"].isna().all():
        print("  fig4_tost skipped: no confidence data")
        return

    rows = []
    for (model, regime), g in compare_df.groupby(["model_short", "regime"]):
        shifts = g["conf_shift"].dropna()
        if len(shifts) < 3:
            continue
        m = shifts.mean()
        se = shifts.std(ddof=1) / np.sqrt(len(shifts))
        tcrit = 1.645
        lo, hi = m - tcrit * se, m + tcrit * se
        rows.append((model, regime, m, lo, hi))

    model_order = [m for m in MODEL_COLORS if m in {r[0] for r in rows}]
    rows_sorted = []
    for m in model_order:
        for r in REGIME_ORDER:
            for row in rows:
                if row[0] == m and row[1] == r:
                    rows_sorted.append(row)

    if not rows_sorted:
        print("  fig4_tost skipped: nothing to plot")
        return

    fig, ax = plt.subplots(figsize=(COLW, 4.0))
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(-eq_bound, color=C_TEAL, lw=0.8, ls=":")
    ax.axvline( eq_bound, color=C_TEAL, lw=0.8, ls=":")
    ax.axvspan(-eq_bound, eq_bound, color=C_TEAL, alpha=0.08, zorder=0)

    ypos, ylabels = [], []
    y = 0
    prev = None
    for model, regime, m, lo, hi in rows_sorted:
        if prev is not None and model != prev:
            y -= 0.6
        ax.plot([lo, hi], [y, y], color="0.3", lw=1.2)
        ax.plot(m, y, "o", color="0.15", ms=4)
        reg_short = {"naive": "naive", "ignore_peers": "ignore", "checklist": "check"}.get(regime, regime)
        ypos.append(y)
        ylabels.append(f"{model} · {reg_short}")
        prev = model
        y -= 1

    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=7)
    pad = max(eq_bound * 1.6, 0.08)
    ax.set_xlim(-pad, pad)
    ax.set_xlabel("Mean confidence shift, strong − weak (90% CI)")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--only", choices=["all", "fig1", "fig3", "fig4"], default="all")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data()
    compare_df = compute_flips(df)
    shuf_k, shuf_n, shuf_flips, shuf_tot = compute_pooled_shuffle(df)
    print(f"  {len(compare_df)} comparisons, {compare_df['flipped'].sum()} flips")
    print(f"  Pooled order-shuffle: {shuf_flips}/{shuf_tot} flips ({shuf_k}/{shuf_n} upward)")

    print("\nGenerating figures...")
    if args.only in ("all", "fig1"):
        fig1_money(compare_df, shuf_k=shuf_k, shuf_n=shuf_n,
                   out_path=args.out_dir / "Fig_1_Money.pdf")
    if args.only in ("all", "fig3"):
        fig3_slope(compare_df, noise_lo=10.0, noise_hi=17.0,
                   out_path=args.out_dir / "fig3_slope.pdf")
    if args.only in ("all", "fig4"):
        fig4_tost(compare_df, eq_bound=0.05,
                  out_path=args.out_dir / "fig4_tost.pdf")

    print(f"\nDone. PDFs saved in {args.out_dir}.")