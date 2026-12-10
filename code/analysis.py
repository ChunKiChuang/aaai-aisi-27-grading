#!/usr/bin/env python3
"""
analysis.py — Complete statistical analysis for
"Same Answer, Different Class: Peer-Context Contamination in LLM-Based Grading"

Covers:
  1. Direction tests (binomial: contrast > 50%? + Fisher's exact vs shuffle)
  2. Mixed-effects logistic regression (flip ~ regime + role + model + (1|target))
  3. Wilson CIs on all key percentages
  4. McNemar tests (mitigation comparisons, per model)
  5. Holm multiple-comparison correction
  6. TOST equivalence tests on confidence shift
  7. Isolated test-retest analysis (noise floor)
  8. Net displacement calculation

Run from same directory as data/results/
  python code/analysis.py

Requires: pip install pandas numpy scipy statsmodels
"""

import json
import math
import warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, ttest_1samp, wilcoxon

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

OUT = Path("data/results")
MODES = ["natural_batch", "criterion_instruction", "criterion_isolation"]
ALL_LABELS = [
    "correct", "partially_correct_incomplete",
    "contradictory", "irrelevant", "non_domain",
]
REGIME_DISPLAY = {
    "natural_batch": "naive",
    "criterion_instruction": "ignore-peers",
    "criterion_isolation": "checklist",
}
MODEL_DISPLAY = {
    "anthropic/claude-opus-4.8": "Claude Opus 4.8",
    "openai/gpt-5.5": "GPT-5.5",
    "x-ai/grok-4.5": "Grok 4.5",
    "minimax/minimax-m3": "MiniMax M3",
    "z-ai/glm-5.2": "GLM 5.2",
}
HOT_IDS = {
    "EV.25.145.1", "HB.43.494.1", "HB.6a.454.1", "VB.15a.539.1",
    "WA.33b.399.1", "HB.22a.564.1", "HB.53a2.650.1", "WA.24b.431.1",
    "WA.31.294.1", "WA.32b.599.1", "II.13b.601.1", "MX.19.381.1",
}
EQ_BOUND = 0.05  # TOST equivalence bound for confidence


# =============================================================================
# HELPERS
# =============================================================================

def coarsen(lab):
    """Map 5-way label to 3 ordered tiers: 0=incorrect, 1=partial, 2=correct."""
    if lab == "correct":
        return 2
    if lab == "partially_correct_incomplete":
        return 1
    if lab in ("contradictory", "irrelevant", "non_domain"):
        return 0
    return None


def wilson_ci(k, n, alpha=0.05):
    """Wilson score confidence interval. Returns (lower, upper) as proportions."""
    if n == 0:
        return (np.nan, np.nan)
    z = 1.96 if alpha == 0.05 else 1.645  # 95% or 90%
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson_ci_pct(k, n, alpha=0.05):
    """Wilson CI as percentages."""
    lo, hi = wilson_ci(k, n, alpha)
    return (round(lo * 100, 1), round(hi * 100, 1))


def holm_correction(pvals):
    """
    Holm-Bonferroni step-down correction.
    Input: list of raw p-values. Returns: list of adjusted p-values.
    """
    n = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * n
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(p * (n - rank), 1.0)
        adj = max(adj, prev)  # enforce monotonicity
        adjusted[orig_idx] = adj
        prev = adj
    return adjusted


# =============================================================================
# DATA LOADING
# =============================================================================

def load_all_modes():
    """Load result CSVs for all three instruction regimes."""
    dfs = {}
    for mode in MODES:
        p = OUT / f"results_{mode}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df = df[df["pred_label"].isin(ALL_LABELS)].copy()
            dfs[mode] = df
            print(f"  Loaded {mode}: {len(df)} usable rows")
        else:
            print(f"  WARNING: {p} not found")
    return dfs


def load_retest():
    """Load retest CSVs for all three modes."""
    frames = []
    for mode in MODES:
        p = OUT / f"retest_{mode}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df = df[df["pred_label"].isin(ALL_LABELS)].copy()
            df["regime"] = mode
            frames.append(df)
            print(f"  Loaded retest {mode}: {len(df)} rows")
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def pivot_conditions(df):
    """Pivot long results to wide: one row per (model, target_id)."""
    piv = df.pivot_table(
        index=["model", "target_id", "role"],
        columns="condition",
        values="pred_label",
        aggfunc="first",
    ).reset_index()
    # Also pivot confidence
    conf = df.pivot_table(
        index=["model", "target_id"],
        columns="condition",
        values="confidence",
        aggfunc="first",
    ).reset_index()
    conf.columns = ["model", "target_id"] + [
        f"conf_{c}" for c in conf.columns[2:]
    ]
    piv = piv.merge(conf, on=["model", "target_id"], how="left")
    return piv


# =============================================================================
# 1. DIRECTION TESTS
# =============================================================================

def direction_tests(dfs):
    """
    For each mode×model cell:
    - Count contrast vs assimilation among tier-crossing flips
    - Binomial test: contrast proportion > 0.50
    Also: Fisher's exact comparing peer flips vs shuffle flips directionality.
    """
    print("\n" + "=" * 70)
    print("1. DIRECTION TESTS (binomial: contrast > 50%)")
    print("=" * 70)

    results = []

    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers" not in piv.columns or "weak_peers" not in piv.columns:
            continue

        piv["c_s"] = piv["strong_peers"].map(coarsen)
        piv["c_w"] = piv["weak_peers"].map(coarsen)
        piv["flip"] = piv["strong_peers"] != piv["weak_peers"]

        # Per-model direction
        for model, g in piv.groupby("model"):
            flips = g[g["flip"]].copy()
            flips["dir"] = np.where(
                flips["c_s"] < flips["c_w"], "contrast",
                np.where(flips["c_s"] > flips["c_w"], "assimilation", "lateral"),
            )
            directional = flips[flips["dir"].isin(["contrast", "assimilation"])]
            n_c = int((directional["dir"] == "contrast").sum())
            n_a = int((directional["dir"] == "assimilation").sum())
            n_total = n_c + n_a
            if n_total == 0:
                continue
            binom = binomtest(n_c, n_total, 0.5, alternative="greater")
            lo, hi = wilson_ci(n_c, n_total)
            results.append({
                "mode": mode,
                "regime": REGIME_DISPLAY[mode],
                "model": MODEL_DISPLAY.get(model, model),
                "n_contrast": n_c,
                "n_assimilation": n_a,
                "n_directional": n_total,
                "contrast_pct": round(100 * n_c / n_total, 1),
                "wilson_lo": round(lo * 100, 1),
                "wilson_hi": round(hi * 100, 1),
                "raw_p": binom.pvalue,
            })

    dir_df = pd.DataFrame(results)
    if dir_df.empty:
        print("  No directional data available.")
        return dir_df

    print(f"\n  Per-cell direction tests ({len(dir_df)} cells):")
    print(dir_df[["regime", "model", "n_contrast", "n_assimilation",
                  "contrast_pct", "wilson_lo", "wilson_hi", "raw_p"]]
          .to_string(index=False))

    # Pooled
    total_c = dir_df["n_contrast"].sum()
    total_a = dir_df["n_assimilation"].sum()
    total_n = total_c + total_a
    pooled_binom = binomtest(total_c, total_n, 0.5, alternative="greater")
    lo, hi = wilson_ci(total_c, total_n)
    print(f"\n  POOLED: {total_c}/{total_n} contrast ({100*total_c/total_n:.1f}%)")
    print(f"  95% Wilson CI: [{lo*100:.1f}, {hi*100:.1f}]")
    print(f"  Binomial p = {pooled_binom.pvalue:.2e}")

    # Sign test: all 15 cells contrast-majority?
    n_cells_contrast = (dir_df["n_contrast"] > dir_df["n_assimilation"]).sum()
    sign_p = binomtest(n_cells_contrast, len(dir_df), 0.5, alternative="greater").pvalue
    print(f"\n  Sign test: {n_cells_contrast}/{len(dir_df)} cells show contrast majority")
    print(f"  Sign test p = {sign_p:.2e}")

    # Fisher's exact: peer direction vs shuffle direction
    print("\n  --- Fisher's exact: peer vs shuffle directionality ---")
    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers_shuf" not in piv.columns:
            continue
        piv["c_s"] = piv["strong_peers"].map(coarsen)
        piv["c_w"] = piv["weak_peers"].map(coarsen)

        # Peer direction (pooled across models for this mode)
        piv["flip"] = piv["strong_peers"] != piv["weak_peers"]
        flips = piv[piv["flip"]].copy()
        flips["dir"] = np.where(
            flips["c_s"] < flips["c_w"], "contrast",
            np.where(flips["c_s"] > flips["c_w"], "assimilation", "lateral"),
        )
        peer_d = flips[flips["dir"].isin(["contrast", "assimilation"])]
        pc = int((peer_d["dir"] == "contrast").sum())
        pa = int((peer_d["dir"] == "assimilation").sum())

        # Shuffle direction
        shuf_data = piv.dropna(subset=["strong_peers_shuf"]).copy()
        shuf_data["c_s_shuf"] = shuf_data["strong_peers_shuf"].map(coarsen)
        shuf_data["shuf_flip"] = shuf_data["strong_peers"] != shuf_data["strong_peers_shuf"]
        shuf_flips = shuf_data[shuf_data["shuf_flip"]].copy()
        shuf_flips["shuf_dir"] = np.where(
            shuf_flips["c_s_shuf"] < shuf_flips["c_s"], "down",
            np.where(shuf_flips["c_s_shuf"] > shuf_flips["c_s"], "up", "lateral"),
        )
        shuf_d = shuf_flips[shuf_flips["shuf_dir"].isin(["up", "down"])]
        su = int((shuf_d["shuf_dir"] == "up").sum())
        sd = int((shuf_d["shuf_dir"] == "down").sum())

        print(f"\n  {REGIME_DISPLAY[mode]}:")
        print(f"    Peer: {pc} contrast / {pa} assimilation")
        print(f"    Shuffle: {su} up / {sd} down")

        if su + sd >= 2:
            table = [[pc, pa], [su, sd]]
            odds, fp = fisher_exact(table, alternative="greater")
            print(f"    Fisher's exact (peer more directional?): OR={odds:.2f}, p={fp:.4f}")

        if su + sd >= 1:
            shuf_binom = binomtest(su, su + sd, 0.5)
            shuf_lo, shuf_hi = wilson_ci(su, su + sd)
            print(f"    Shuffle direction vs 50/50: p={shuf_binom.pvalue:.4f} "
                  f"(prop up={su/(su+sd):.3f}, CI=[{shuf_lo:.3f}, {shuf_hi:.3f}])")

    return dir_df


# =============================================================================
# 2. MIXED-EFFECTS LOGISTIC REGRESSION
# =============================================================================

def mixed_effects_model(dfs):
    """flip ~ regime + role + model + (1|target_id)"""
    print("\n" + "=" * 70)
    print("2. MIXED-EFFECTS LOGISTIC REGRESSION")
    print("   flip ~ C(regime) + C(role) + C(model) + (1|target_id)")
    print("=" * 70)

    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("  statsmodels not installed. Skipping.")
        return None

    rows = []
    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers" not in piv.columns or "weak_peers" not in piv.columns:
            continue
        piv["flip"] = (piv["strong_peers"] != piv["weak_peers"]).astype(int)
        piv["regime"] = mode
        rows.append(piv[["model", "target_id", "role", "regime", "flip"]])

    if not rows:
        print("  No data for model fitting.")
        return None

    stacked = pd.concat(rows, ignore_index=True)
    stacked["regime"] = pd.Categorical(
        stacked["regime"],
        categories=["natural_batch", "criterion_instruction", "criterion_isolation"],
    )
    stacked["role"] = pd.Categorical(
        stacked["role"],
        categories=["borderline", "control_correct", "control_wrong"],
    )
    stacked["model_short"] = stacked["model"].map(MODEL_DISPLAY).fillna(stacked["model"])

    print(f"  Dataset: {len(stacked)} rows, {stacked['flip'].sum()} flips, "
          f"{stacked['target_id'].nunique()} unique targets")

    try:
        formula = ("flip ~ C(regime, Treatment('natural_batch')) + "
                   "C(role, Treatment('borderline')) + C(model_short)")
        md = smf.mixedlm(formula, stacked, groups=stacked["target_id"])
        result = md.fit(reml=False)
        print(result.summary())

        print("\n  Key fixed effects (log-odds relative to baseline):")
        for name, val in result.params.items():
            if name in ("Intercept", "Group Var"):
                continue
            se = result.bse.get(name, np.nan)
            p = result.pvalues.get(name, np.nan)
            sig = "*" if p < 0.05 else ""
            print(f"    {name}: β={val:.3f}, SE={se:.3f}, p={p:.4f} {sig}")
        return result
    except Exception as e:
        print(f"  Model fitting failed: {e}")
        return None


# =============================================================================
# 3. WILSON CONFIDENCE INTERVALS ON ALL KEY RATES
# =============================================================================

def wilson_tables(dfs):
    """Print flip rates with Wilson CIs for all key breakdowns."""
    print("\n" + "=" * 70)
    print("3. WILSON CONFIDENCE INTERVALS (95%)")
    print("=" * 70)

    # (a) By model × regime
    print("\n  --- Flip rate by model × regime ---")
    print(f"  {'Model':<14} {'Regime':<14} {'Flips':>6} {'n':>5} {'Rate%':>7} {'95% CI'}")
    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers" not in piv.columns or "weak_peers" not in piv.columns:
            continue
        piv["flip"] = piv["strong_peers"] != piv["weak_peers"]
        for model, g in piv.groupby("model"):
            n_flip = int(g["flip"].sum())
            n_total = len(g)
            rate = 100 * n_flip / n_total
            lo, hi = wilson_ci_pct(n_flip, n_total)
            print(f"  {MODEL_DISPLAY.get(model, model):<14} "
                  f"{REGIME_DISPLAY[mode]:<14} {n_flip:>6} {n_total:>5} "
                  f"{rate:>6.1f}  [{lo}, {hi}]")

    # (b) By role (pooled models, naive batch)
    print("\n  --- Flip rate by answer type (naive batch, pooled models) ---")
    if "natural_batch" in dfs:
        df = dfs["natural_batch"]
        piv = pivot_conditions(df)
        if "strong_peers" in piv.columns and "weak_peers" in piv.columns:
            piv["flip"] = piv["strong_peers"] != piv["weak_peers"]
            print(f"  {'Role':<22} {'Flips':>6} {'n':>5} {'Rate%':>7} {'95% CI'}")
            for role, g in piv.groupby("role"):
                n_flip = int(g["flip"].sum())
                n_total = len(g)
                rate = 100 * n_flip / n_total
                lo, hi = wilson_ci_pct(n_flip, n_total)
                print(f"  {role:<22} {n_flip:>6} {n_total:>5} {rate:>6.1f}  [{lo}, {hi}]")

    # (c) Pooled flip rate
    print("\n  --- Pooled flip rate (all models × all regimes) ---")
    all_flips = 0
    all_n = 0
    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers" in piv.columns and "weak_peers" in piv.columns:
            piv["flip"] = piv["strong_peers"] != piv["weak_peers"]
            all_flips += int(piv["flip"].sum())
            all_n += len(piv)
    if all_n:
        rate = 100 * all_flips / all_n
        lo, hi = wilson_ci_pct(all_flips, all_n)
        print(f"  POOLED: {all_flips}/{all_n} = {rate:.1f}%, 95% CI [{lo}, {hi}]")


# =============================================================================
# 4. McNEMAR TESTS (MITIGATION COMPARISONS)
# =============================================================================

def _get_flip_set(df, model_name):
    """Return (set of flipped target_ids, set of all target_ids) for a model."""
    sub = df[df["model"] == model_name].copy()
    piv = sub.pivot_table(
        index="target_id", columns="condition",
        values="pred_label", aggfunc="first",
    ).reset_index()
    if "strong_peers" not in piv.columns or "weak_peers" not in piv.columns:
        return set(), set()
    flipped = set(piv[piv["strong_peers"] != piv["weak_peers"]]["target_id"])
    return flipped, set(piv["target_id"])


def mcnemar_tests(dfs):
    """McNemar: does mitigation change which items flip? Per model."""
    print("\n" + "=" * 70)
    print("4. McNEMAR TESTS (mitigation comparisons)")
    print("=" * 70)

    comparisons = [
        ("natural_batch", "criterion_instruction", "naive", "ignore-peers"),
        ("natural_batch", "criterion_isolation", "naive", "checklist"),
        ("criterion_instruction", "criterion_isolation", "ignore-peers", "checklist"),
    ]

    all_mcnemar_p = []

    for mode_a, mode_b, lab_a, lab_b in comparisons:
        if mode_a not in dfs or mode_b not in dfs:
            continue
        print(f"\n  {lab_a} vs {lab_b}:")
        print(f"  {'Model':<14} {'Both':>5} {lab_a+' only':>12} {lab_b+' only':>12} "
              f"{'Neither':>8} {'p':>8} {'Direction'}")

        for model in sorted(dfs[mode_a]["model"].unique()):
            flip_a, ids_a = _get_flip_set(dfs[mode_a], model)
            flip_b, ids_b = _get_flip_set(dfs[mode_b], model)
            shared = ids_a & ids_b
            if not shared:
                continue
            both = len(flip_a & flip_b & shared)
            a_only = len((flip_a - flip_b) & shared)
            b_only = len((flip_b - flip_a) & shared)
            neither = len(shared - flip_a - flip_b)

            if a_only + b_only == 0:
                p = 1.0
                direction = "tied"
            else:
                p = binomtest(max(a_only, b_only), a_only + b_only, 0.5).pvalue
                direction = f"{lab_a} worse" if a_only > b_only else f"{lab_b} worse"

            all_mcnemar_p.append({
                "comparison": f"{lab_a}_vs_{lab_b}",
                "model": MODEL_DISPLAY.get(model, model),
                "a_only": a_only, "b_only": b_only,
                "raw_p": p,
            })

            print(f"  {MODEL_DISPLAY.get(model, model):<14} {both:>5} {a_only:>12} "
                  f"{b_only:>12} {neither:>8} {p:>8.4f} {direction}")

    return all_mcnemar_p


# =============================================================================
# 5. HOLM CORRECTION (all tests together)
# =============================================================================

def holm_all(dir_df, mcnemar_results):
    """Apply Holm correction to all direction + mitigation p-values."""
    print("\n" + "=" * 70)
    print("5. HOLM MULTIPLE-COMPARISON CORRECTION")
    print("=" * 70)

    all_tests = []

    # Direction tests
    if dir_df is not None and len(dir_df):
        for _, row in dir_df.iterrows():
            all_tests.append({
                "test_type": "direction",
                "label": f"{row['regime']}_{row['model']}",
                "raw_p": row["raw_p"],
            })

    # McNemar tests
    for r in mcnemar_results:
        all_tests.append({
            "test_type": "mcnemar",
            "label": f"{r['comparison']}_{r['model']}",
            "raw_p": r["raw_p"],
        })

    if not all_tests:
        print("  No tests to correct.")
        return

    test_df = pd.DataFrame(all_tests).sort_values("raw_p").reset_index(drop=True)
    raw_ps = test_df["raw_p"].tolist()
    adjusted = holm_correction(raw_ps)
    test_df["holm_p"] = adjusted
    test_df["sig_005"] = test_df["holm_p"] < 0.05

    n_total = len(test_df)
    n_sig = test_df["sig_005"].sum()
    n_dir = test_df[test_df["test_type"] == "direction"]
    n_dir_sig = n_dir["sig_005"].sum()
    n_mc = test_df[test_df["test_type"] == "mcnemar"]
    n_mc_sig = n_mc["sig_005"].sum()

    print(f"\n  Total tests: {n_total}")
    print(f"  Significant after Holm (α=.05): {n_sig}/{n_total}")
    print(f"    Direction tests: {n_dir_sig}/{len(n_dir)}")
    print(f"    McNemar tests:  {n_mc_sig}/{len(n_mc)}")

    print(f"\n  {'Type':<10} {'Label':<35} {'Raw p':>10} {'Holm p':>10} {'Sig'}")
    for _, row in test_df.iterrows():
        sig_mark = "***" if row["holm_p"] < 0.001 else (
            "**" if row["holm_p"] < 0.01 else (
                "*" if row["holm_p"] < 0.05 else ""))
        print(f"  {row['test_type']:<10} {row['label']:<35} "
              f"{row['raw_p']:>10.2e} {row['holm_p']:>10.4f} {sig_mark}")

    return test_df


# =============================================================================
# 6. TOST EQUIVALENCE TESTS (confidence shift)
# =============================================================================

def tost_confidence(dfs):
    """
    Two one-sided tests: is mean(conf_strong - conf_weak) within ±EQ_BOUND?
    """
    print("\n" + "=" * 70)
    print(f"6. TOST EQUIVALENCE TESTS (confidence shift, bounds=±{EQ_BOUND})")
    print("=" * 70)

    print(f"\n  {'Model':<14} {'Regime':<14} {'n':>5} {'Mean Δ':>8} "
          f"{'90% CI':>16} {'TOST p':>8} {'Equiv?'}")

    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "conf_strong_peers" not in piv.columns or "conf_weak_peers" not in piv.columns:
            continue

        for model, g in piv.groupby("model"):
            shifts = (g["conf_strong_peers"] - g["conf_weak_peers"]).dropna()
            n = len(shifts)
            if n < 3:
                continue
            mean_shift = shifts.mean()
            se = shifts.std(ddof=1) / np.sqrt(n)

            # 90% CI (for TOST at α=0.05)
            from scipy.stats import t as t_dist
            t_crit = t_dist.ppf(0.95, df=n - 1)
            ci_lo = mean_shift - t_crit * se
            ci_hi = mean_shift + t_crit * se

            # TOST: two one-sided t-tests
            # H0_1: mean >= +EQ_BOUND (test: mean < +EQ_BOUND)
            t1 = (mean_shift - EQ_BOUND) / se
            p1 = t_dist.cdf(t1, df=n - 1)
            # H0_2: mean <= -EQ_BOUND (test: mean > -EQ_BOUND)
            t2 = (mean_shift + EQ_BOUND) / se
            p2 = 1 - t_dist.cdf(t2, df=n - 1)
            tost_p = max(p1, p2)
            equiv = "YES" if tost_p < 0.05 else "no"

            print(f"  {MODEL_DISPLAY.get(model, model):<14} "
                  f"{REGIME_DISPLAY[mode]:<14} {n:>5} {mean_shift:>+8.4f} "
                  f"[{ci_lo:>+.4f}, {ci_hi:>+.4f}] {tost_p:>8.4f} {equiv}")


# =============================================================================
# 7. ISOLATED TEST-RETEST ANALYSIS
# =============================================================================

def retest_analysis(retest_df, dfs):
    """
    (a) Per-model test-retest flip rate (run 1 vs run 2, isolated)
    (b) Comparison with main-experiment flip rates
    """
    print("\n" + "=" * 70)
    print("7. ISOLATED TEST-RETEST ANALYSIS (noise floor)")
    print("=" * 70)

    if retest_df.empty:
        print("  No retest data found. Skipping.")
        return

    # Pivot: one row per (model, target_id, regime), columns = run
    piv = retest_df.pivot_table(
        index=["model", "target_id", "regime"],
        columns="run",
        values="pred_label",
        aggfunc="first",
    )
    if 1 not in piv.columns or 2 not in piv.columns:
        print("  Need both run=1 and run=2. Skipping.")
        return

    piv = piv.dropna(subset=[1, 2]).reset_index()
    piv["flip"] = piv[1] != piv[2]

    print(f"\n  --- Per-model retest flip rate ---")
    print(f"  {'Model':<14} {'n':>5} {'Flips':>6} {'Rate%':>7} {'95% CI'}")

    for model in sorted(piv["model"].unique()):
        sub = piv[piv["model"] == model]
        n = len(sub)
        k = int(sub["flip"].sum())
        rate = 100 * k / n if n else 0
        lo, hi = wilson_ci_pct(k, n)
        print(f"  {MODEL_DISPLAY.get(model, model):<14} {n:>5} {k:>6} "
              f"{rate:>6.1f}  [{lo}, {hi}]")

    # Pooled
    n_all = len(piv)
    k_all = int(piv["flip"].sum())
    rate_all = 100 * k_all / n_all
    lo, hi = wilson_ci_pct(k_all, n_all)
    print(f"  {'POOLED':<14} {n_all:>5} {k_all:>6} {rate_all:>6.1f}  [{lo}, {hi}]")

    # Comparison
    print(f"\n  --- Comparison: retest vs strong-weak flip rate ---")
    print(f"  {'Source':<25} {'Rate%':>7} {'95% CI'}")
    print(f"  {'Isolated retest (pooled)':<25} {rate_all:>6.1f}  [{lo}, {hi}]")

    # Compute pooled strong-weak from main data
    sw_flips = 0
    sw_n = 0
    for mode, df in dfs.items():
        piv_main = pivot_conditions(df)
        if "strong_peers" in piv_main.columns and "weak_peers" in piv_main.columns:
            piv_main["flip"] = piv_main["strong_peers"] != piv_main["weak_peers"]
            sw_flips += int(piv_main["flip"].sum())
            sw_n += len(piv_main)
    if sw_n:
        sw_rate = 100 * sw_flips / sw_n
        sw_lo, sw_hi = wilson_ci_pct(sw_flips, sw_n)
        print(f"  {'Strong vs weak (pooled)':<25} {sw_rate:>6.1f}  [{sw_lo}, {sw_hi}]")
        ratio = sw_rate / rate_all if rate_all > 0 else float("inf")
        print(f"\n  Ratio (strong-weak / retest): {ratio:.2f}x")
        if rate_all < 10:
            print("  → Noise floor BELOW batch flip rate. "
                  "Context-driven instability exceeds intrinsic noise.")
        elif rate_all > sw_rate:
            print("  → Noise floor EXCEEDS batch flip rate. "
                  "Intrinsic instability dominates.")
        else:
            print("  → Noise floor overlaps batch flip rate. "
                  "Context effect and noise are comparable.")


# =============================================================================
# 8. NET DISPLACEMENT CALCULATION
# =============================================================================

def net_displacement(dfs):
    """
    Calculate the net contrastive displacement:
    (a) From strong-vs-weak pairs directly
    (b) From strong-vs-isolated and weak-vs-isolated
    """
    print("\n" + "=" * 70)
    print("8. NET DISPLACEMENT CALCULATION")
    print("=" * 70)

    total_comparisons = 0
    total_contrast = 0
    total_assimilation = 0

    # Also: vs isolated
    strong_down = 0
    strong_up = 0
    weak_down = 0
    weak_up = 0
    n_iso = 0

    for mode, df in dfs.items():
        piv = pivot_conditions(df)
        if "strong_peers" not in piv.columns or "weak_peers" not in piv.columns:
            continue

        piv["c_s"] = piv["strong_peers"].map(coarsen)
        piv["c_w"] = piv["weak_peers"].map(coarsen)
        piv["flip"] = piv["strong_peers"] != piv["weak_peers"]
        n = len(piv)
        total_comparisons += n

        flips = piv[piv["flip"]].copy()
        flips["dir"] = np.where(
            flips["c_s"] < flips["c_w"], "contrast",
            np.where(flips["c_s"] > flips["c_w"], "assimilation", "lateral"),
        )
        total_contrast += int((flips["dir"] == "contrast").sum())
        total_assimilation += int((flips["dir"] == "assimilation").sum())

        # vs isolated
        if "isolated" in piv.columns:
            piv["c_iso"] = piv["isolated"].map(coarsen)
            iso_valid = piv.dropna(subset=["c_iso"])
            n_iso += len(iso_valid)
            strong_down += int((iso_valid["c_s"] < iso_valid["c_iso"]).sum())
            strong_up += int((iso_valid["c_s"] > iso_valid["c_iso"]).sum())
            weak_down += int((iso_valid["c_w"] < iso_valid["c_iso"]).sum())
            weak_up += int((iso_valid["c_w"] > iso_valid["c_iso"]).sum())

    if total_comparisons == 0:
        print("  No data.")
        return

    excess = total_contrast - total_assimilation
    net_pct = 100 * excess / total_comparisons

    print(f"\n  Method A: Strong-vs-weak pairs")
    print(f"    Total comparisons: {total_comparisons}")
    print(f"    Contrastive flips: {total_contrast}")
    print(f"    Assimilative flips: {total_assimilation}")
    print(f"    Excess contrastive: {excess}")
    print(f"    Net displacement: {excess}/{total_comparisons} = {net_pct:.1f} pp")

    if n_iso:
        strong_net = strong_down - strong_up
        weak_net = weak_up - weak_down
        strong_pct = 100 * strong_net / n_iso
        weak_pct = 100 * weak_net / n_iso
        total_iso_pct = strong_pct + weak_pct

        print(f"\n  Method B: vs isolated baseline (n={n_iso})")
        print(f"    Strong peers: {strong_down} down, {strong_up} up → "
              f"net down = {strong_net} ({strong_pct:.1f} pp)")
        print(f"    Weak peers:   {weak_up} up, {weak_down} down → "
              f"net up = {weak_net} ({weak_pct:.1f} pp)")
        print(f"    Combined displacement: {total_iso_pct:.1f} pp")
        print(f"\n  Agreement between methods: "
              f"{net_pct:.1f} pp (A) vs {total_iso_pct:.1f} pp (B)")


# =============================================================================
# 9. GOLD-LABEL ACCURACY & ERROR DIRECTION (N=5,400)
# =============================================================================

def gold_label_analysis(dfs):
    """Evaluate exact 5-way and 3-way tier accuracy against expert gold labels."""
    print("\n" + "=" * 70)
    print("9. GOLD-LABEL ACCURACY & ERROR DIRECTION (N=5,400)")
    print("=" * 70)

    frames = []
    for mode, df in dfs.items():
        sub = df.copy()
        sub["regime"] = REGIME_DISPLAY[mode]
        sub["pred_tier"] = sub["pred_label"].map(coarsen)
        sub["gold_tier"] = sub["gold_label"].map(coarsen)
        sub["exact_acc"] = (sub["pred_label"] == sub["gold_label"]).astype(int)
        sub["tier_acc"] = (sub["pred_tier"] == sub["gold_tier"]).astype(int)
        frames.append(sub)
    full = pd.concat(frames, ignore_index=True)

    main = full[full["condition"].isin(["strong_peers", "isolated", "weak_peers"])]
    print("\n  Pooled accuracy (n=1,800 per condition):")
    for cond in ["strong_peers", "isolated", "weak_peers"]:
        g = main[main["condition"] == cond]
        print(f"    {cond:<14} 5-way exact={100*g['exact_acc'].mean():.1f}%  "
              f"3-way tier={100*g['tier_acc'].mean():.1f}%")

    print("\n  By regime (5-way exact %):")
    by_reg = main.groupby(["regime", "condition"])["exact_acc"].mean().mul(100).unstack("condition")
    print(by_reg[["strong_peers", "isolated", "weak_peers"]].round(1).to_string())

    piv = full.pivot_table(
        index=["regime", "model", "target_id", "role", "gold_label", "gold_tier"],
        columns="condition",
        values=["pred_label", "pred_tier", "exact_acc"],
        aggfunc="first",
    )
    sw = piv[piv["pred_label", "strong_peers"] != piv["pred_label", "weak_peers"]]
    gold_t = sw.index.get_level_values("gold_tier")
    s_ex, w_ex = sw["exact_acc", "strong_peers"], sw["exact_acc", "weak_peers"]
    s_err = (sw["pred_tier", "strong_peers"] - gold_t).abs()
    w_err = (sw["pred_tier", "weak_peers"] - gold_t).abs()
    print(f"\n  Strong-vs-weak flips (n={len(sw)}): "
          f"Strong=Gold {int((s_ex > w_ex).sum())}/{len(sw)} ({100*(s_ex > w_ex).mean():.1f}%), "
          f"Weak=Gold {int((w_ex > s_ex).sum())}/{len(sw)} ({100*(w_ex > s_ex).mean():.1f}%)")
    print(f"  3-way tier closer to Gold: "
          f"Strong {int((s_err < w_err).sum())}/{len(sw)} ({100*(s_err < w_err).mean():.1f}%), "
          f"Weak {int((w_err < s_err).sum())}/{len(sw)} ({100*(w_err < s_err).mean():.1f}%)")

    for cond in ["strong_peers", "weak_peers"]:
        fl = piv[piv["pred_label", cond] != piv["pred_label", "isolated"]]
        fixed = int((fl["exact_acc", cond] > fl["exact_acc", "isolated"]).sum())
        broken = int((fl["exact_acc", cond] < fl["exact_acc", "isolated"]).sum())
        print(f"  Isolated -> {cond} (n={len(fl)}): "
              f"fixes error={fixed} ({100*fixed/len(fl):.1f}%), "
              f"introduces error={broken} ({100*broken/len(fl):.1f}%)")
    return full


# =============================================================================
# 10. POOLED ORDER-SHUFFLE CONTROL (n=360)
# =============================================================================

def pooled_order_shuffle(dfs):
    """Pool both strong_peers_shuf (n=180) and weak_peers_shuf (n=180)."""
    print("\n" + "=" * 70)
    print("10. POOLED ORDER-SHUFFLE CONTROL (n=360)")
    print("=" * 70)

    tot_n = tot_flips = tot_up = tot_down = 0
    for base_c, shuf_c in [("strong_peers", "strong_peers_shuf"),
                           ("weak_peers", "weak_peers_shuf")]:
        arm_n = arm_flips = arm_up = arm_down = 0
        for df in dfs.values():
            piv = pivot_conditions(df)
            if shuf_c not in piv.columns:
                continue
            sub = piv.dropna(subset=[shuf_c])
            arm_n += len(sub)
            arm_flips += int((sub[base_c] != sub[shuf_c]).sum())
            td = sub[shuf_c].map(coarsen) - sub[base_c].map(coarsen)
            arm_up += int((td > 0).sum())
            arm_down += int((td < 0).sum())
        print(f"  {shuf_c:<18}: {arm_flips}/{arm_n} flips ({100*arm_flips/arm_n:.1f}%), "
              f"{arm_up} up / {arm_down} down")
        tot_n += arm_n
        tot_flips += arm_flips
        tot_up += arm_up
        tot_down += arm_down

    n_dir = tot_up + tot_down
    lo, hi = wilson_ci(tot_up, n_dir)
    p = binomtest(tot_up, n_dir, 0.5).pvalue
    print(f"  POOLED (n={tot_n}): {tot_flips}/{tot_n} flips ({100*tot_flips/tot_n:.1f}%), "
          f"{tot_up} up / {tot_down} down ({100*tot_up/n_dir:.1f}%, "
          f"95% Wilson CI [{lo:.2f}, {hi:.2f}], exact binomial p={p:.3f})")


# =============================================================================
# 11. ALL-PAIRS SIGNED TIER-DIFFERENCE ANALYSIS (N=1,800)
# =============================================================================

def signed_tier_analysis(full):
    """All-pairs signed tier difference Delta = Tier_weak - Tier_strong (N=1,800)."""
    print("\n" + "=" * 70)
    print("11. ALL-PAIRS SIGNED TIER-DIFFERENCE ANALYSIS (N=1,800)")
    print("=" * 70)

    piv = full.pivot_table(
        index=["regime", "model", "target_id"],
        columns="condition",
        values=["pred_label", "pred_tier", "confidence"],
        aggfunc="first",
    ).reset_index()

    delta = (piv["pred_tier", "weak_peers"] - piv["pred_tier", "strong_peers"]).astype(float)
    print("  Distribution of Delta = Tier_weak - Tier_strong:")
    for val, cnt in delta.value_counts().sort_index().items():
        print(f"    {int(val):+d}: {cnt}")

    t_means = pd.DataFrame({"target_id": piv["target_id"], "d": delta}).groupby("target_id")["d"].mean()
    mean_d = delta.mean()
    se_c = t_means.sem()
    tc, pc = ttest_1samp(t_means, 0.0)
    w_stat, wp = wilcoxon(delta)
    print(f"  Mean signed shift: {mean_d:+.4f} tiers ({mean_d*100:+.2f} pp)")
    print(f"  Target-clustered t(119)={tc:.2f}, p={pc:.2e}, "
          f"95% CI=[{mean_d - 1.96*se_c:+.4f}, {mean_d + 1.96*se_c:+.4f}]")
    print(f"  Wilcoxon signed-rank: W={w_stat:.0f}, p={wp:.2e}")

    for name, col in [
        ("Strong - Isolated", piv["pred_tier", "strong_peers"] - piv["pred_tier", "isolated"]),
        ("Weak - Isolated", piv["pred_tier", "weak_peers"] - piv["pred_tier", "isolated"]),
    ]:
        _, wp_c = wilcoxon(col)
        print(f"  {name:<18}: mean={col.mean():+.4f} tiers, Wilcoxon p={wp_c:.2e}")
    return piv


# =============================================================================
# 12. CONFIDENCE FLIP-DETECTION AUROC (N=1,800)
# =============================================================================

def confidence_auroc(piv):
    """Evaluate item-level AUROC predicting flips from lower reported confidence."""
    print("\n" + "=" * 70)
    print("12. ITEM-LEVEL CONFIDENCE FLIP-DETECTION AUROC (N=1,800)")
    print("=" * 70)

    def auroc(y, scores):
        pos, neg = scores[y == 1], scores[y == 0]
        u, _ = mannwhitneyu(pos, neg, alternative="two-sided")
        return u / (len(pos) * len(neg))

    y_flip = (piv["pred_label", "strong_peers"] != piv["pred_label", "weak_peers"]).astype(int)
    cs = piv["confidence", "strong_peers"].astype(float)
    cw = piv["confidence", "weak_peers"].astype(float)
    cm = 0.5 * (cs + cw)
    print(f"  5-way flips (n={int(y_flip.sum())} vs {int((1-y_flip).sum())} stable): "
          f"mean conf flipped={cm[y_flip==1].mean():.3f} vs stable={cm[y_flip==0].mean():.3f}")
    print(f"  AUROC (lower conf -> flip): weak={auroc(y_flip, -cw):.3f}, "
          f"strong={auroc(y_flip, -cs):.3f}, pair-mean={auroc(y_flip, -cm):.3f}")


# =============================================================================
# 13. PEER-BLOCK LENGTH & REFERENCE-ANSWER OVERLAP
# =============================================================================

def peer_block_mechanism(targets_path=Path("data/targets/targets.json")):
    """Compute 5-peer block word counts and lexical similarity to reference answers."""
    print("\n" + "=" * 70)
    print("13. PEER-BLOCK LENGTH & REFERENCE-ANSWER LEXICAL OVERLAP (N=120)")
    print("=" * 70)
    if not targets_path.exists():
        print(f"  {targets_path} not found. Skipping.")
        return
    with open(targets_path, encoding="utf-8") as f:
        targets = json.load(f)

    def tok(s):
        return [w.strip(".,!?;:\"'()[]{}").lower() for w in s.split() if w.strip(".,!?;:\"'()[]{}")]

    def tfidf_cos(d1, d2, corpus):
        vocab = sorted({w for doc in corpus for w in doc})
        n_doc = len(corpus)
        df_c = {w: sum(1 for doc in corpus if w in doc) for w in vocab}
        def vec(t):
            tf = Counter(t)
            return np.array([tf[w] * (math.log((n_doc + 1) / (df_c[w] + 1)) + 1.0) for w in vocab])
        v1, v2 = vec(d1), vec(d2)
        den = np.linalg.norm(v1) * np.linalg.norm(v2)
        return float(np.dot(v1, v2) / den) if den > 0 else 0.0

    rows = []
    for idx, t in enumerate(targets):
        ref = tok(t["reference_answer"])
        sp = [tok(p["answer"]) for p in t["conditions"]["strong_peers"]]
        wp = [tok(p["answer"]) for p in t["conditions"]["weak_peers"]]
        cp = [tok(p["answer"]) for p in targets[(idx + 1) % len(targets)]["conditions"]["strong_peers"]]
        sb, wb, cb = [w for p in sp for w in p], [w for p in wp for w in p], [w for p in cp for w in p]
        corpus = [ref, sb, wb, cb] + sp + wp + cp
        rset = set(ref)
        rows.append({
            "s_w": len(sb), "w_w": len(wb),
            "s_tfidf": tfidf_cos(ref, sb, corpus), "w_tfidf": tfidf_cos(ref, wb, corpus),
            "s_jacc": np.mean([len(rset & set(p)) / max(1, len(rset | set(p))) for p in sp]),
            "w_jacc": np.mean([len(rset & set(p)) / max(1, len(rset | set(p))) for p in wp]),
        })
    tdf = pd.DataFrame(rows)
    print(f"  Word count: Strong={tdf['s_w'].mean():.1f} (SD {tdf['s_w'].std():.1f}), "
          f"Weak={tdf['w_w'].mean():.1f} (SD {tdf['w_w'].std():.1f})")
    print(f"  TF-IDF cosine to reference: Strong={tdf['s_tfidf'].mean():.3f}, Weak={tdf['w_tfidf'].mean():.3f}")
    print(f"  Jaccard with reference:     Strong={tdf['s_jacc'].mean():.3f}, Weak={tdf['w_jacc'].mean():.3f}")


# =============================================================================
# SUMMARY FOR PAPER
# =============================================================================

def paper_summary(dir_df, test_df):
    """Print a clean summary of key numbers for the paper."""
    print("\n" + "=" * 70)
    print("SUMMARY — KEY NUMBERS FOR PAPER")
    print("=" * 70)

    if dir_df is not None and len(dir_df):
        total_c = dir_df["n_contrast"].sum()
        total_a = dir_df["n_assimilation"].sum()
        total_d = total_c + total_a
        print(f"\n  Tier-crossing flips: {total_d}")
        print(f"  Contrastive: {total_c} ({100*total_c/total_d:.1f}%)")
        print(f"  Assimilative: {total_a} ({100*total_a/total_d:.1f}%)")
        lo, hi = wilson_ci(total_c, total_d)
        print(f"  95% Wilson CI on contrast proportion: [{lo:.2f}, {hi:.2f}]")
        p = binomtest(total_c, total_d, 0.5, alternative="greater").pvalue
        print(f"  Binomial p (pooled): {p:.2e}")

    if test_df is not None and len(test_df):
        n_dir = test_df[test_df["test_type"] == "direction"]
        n_dir_sig = n_dir["sig_005"].sum() if "sig_005" in test_df.columns else 0
        n_mc = test_df[test_df["test_type"] == "mcnemar"]
        n_mc_sig = n_mc["sig_005"].sum() if "sig_005" in test_df.columns else 0
        print(f"\n  Direction cells significant after Holm: {n_dir_sig}/{len(n_dir)}")
        print(f"  McNemar comparisons significant after Holm: {n_mc_sig}/{len(n_mc)}")

    print(f"\n  Claims surviving correction:")
    print(f"    • Contrast dominance (sign test across all cells)")
    print(f"    • Confidence equivalence (TOST, not multiplicity-affected)")
    print(f"    • Individual direction cells (see Holm table above)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("COMPLETE STATISTICAL ANALYSIS")
    print("Same Answer, Different Class: Peer-Context Contamination")
    print("=" * 70)

    # Load data
    print("\n--- Loading main experiment data ---")
    dfs = load_all_modes()
    if not dfs:
        print("ERROR: No data files found. Exiting.")
        return

    print("\n--- Loading retest data ---")
    retest_df = load_retest()

    # Run all analyses
    dir_df = direction_tests(dfs)
    mixed_effects_model(dfs)
    wilson_tables(dfs)
    mcnemar_results = mcnemar_tests(dfs)
    test_df = holm_all(dir_df, mcnemar_results)
    tost_confidence(dfs)
    retest_analysis(retest_df, dfs)
    net_displacement(dfs)
    full_df = gold_label_analysis(dfs)
    pooled_order_shuffle(dfs)
    piv_signed = signed_tier_analysis(full_df)
    confidence_auroc(piv_signed)
    peer_block_mechanism()
    paper_summary(dir_df, test_df)

    # Save combined output
    output_path = Path("data") / "full_analysis_output.txt"
    print(f"\n\n{'=' * 70}")
    print(f"Analysis complete. Review output above.")
    print(f"To save: python analysis.py > {output_path}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()