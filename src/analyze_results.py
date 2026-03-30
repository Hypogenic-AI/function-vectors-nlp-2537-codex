#!/usr/bin/env python3
"""Analyze experiment outputs with statistical tests and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_rel, wilcoxon


TARGET_METRIC = {
    "short": "summary_wc",
    "long": "summary_wc",
    "extractive": "extractive_trigram_overlap",
    "abstractive": "extractive_trigram_overlap",
}


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(diff.mean() / sd)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boots = []
    n = len(diff)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(float(np.mean(diff[idx])))
    lo = np.quantile(boots, alpha / 2)
    hi = np.quantile(boots, 1 - alpha / 2)
    return float(lo), float(hi)


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = np.array(pvals)[order]
    adjusted = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(prev, ranked[i] * m / rank)
        adjusted[i] = val
        prev = val
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results / "eval_outputs.csv")

    summary = (
        df.groupby(["dataset", "condition", "target"])[
            ["rouge1", "rouge2", "rougeL", "summary_wc", "extractive_trigram_overlap", "compliance"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
    summary.to_csv(results / "summary_stats.csv", index=False)

    # Paired tests prompt_only vs vector_steered for each target and metric.
    stats_rows = []
    pvals = []
    temp_rows = []

    for dataset in sorted(df["dataset"].unique()):
        ddf = df[(df["dataset"] == dataset) & (df["target"] != "none")]
        for target in ["short", "long", "extractive", "abstractive"]:
            metric = TARGET_METRIC[target]
            sub = ddf[ddf["target"] == target]
            po = sub[sub["condition"] == "prompt_only"].sort_values("example_id")
            vs = sub[sub["condition"] == "vector_steered"].sort_values("example_id")
            if len(po) == 0 or len(vs) == 0:
                continue

            a = vs[metric].to_numpy(dtype=float)
            b = po[metric].to_numpy(dtype=float)
            diff = a - b

            t_res = ttest_rel(a, b)
            try:
                w_res = wilcoxon(a, b, zero_method="wilcox")
                w_p = float(w_res.pvalue)
            except Exception:
                w_p = 1.0

            ci_lo, ci_hi = bootstrap_ci(diff)
            d = cohens_d_paired(a, b)

            row = {
                "dataset": dataset,
                "target": target,
                "metric": metric,
                "mean_diff_vector_minus_prompt": float(diff.mean()),
                "t_stat": float(t_res.statistic),
                "t_p": float(t_res.pvalue),
                "wilcoxon_p": w_p,
                "cohens_d": d,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
            }
            pvals.append(float(t_res.pvalue))
            temp_rows.append(row)

            # Compliance paired test.
            ac = vs["compliance"].to_numpy(dtype=float)
            bc = po["compliance"].to_numpy(dtype=float)
            cdiff = ac - bc
            t_comp = ttest_rel(ac, bc)
            ci_lo_c, ci_hi_c = bootstrap_ci(cdiff)
            row_c = {
                "dataset": dataset,
                "target": target,
                "metric": "compliance",
                "mean_diff_vector_minus_prompt": float(cdiff.mean()),
                "t_stat": float(t_comp.statistic),
                "t_p": float(t_comp.pvalue),
                "wilcoxon_p": float(wilcoxon(ac, bc, zero_method="zsplit").pvalue) if len(ac) > 0 else 1.0,
                "cohens_d": cohens_d_paired(ac, bc),
                "ci95_low": ci_lo_c,
                "ci95_high": ci_hi_c,
            }
            pvals.append(float(t_comp.pvalue))
            temp_rows.append(row_c)

    qvals = benjamini_hochberg(pvals) if pvals else []
    for row, q in zip(temp_rows, qvals):
        row["fdr_q"] = q
        row["significant_fdr_0_05"] = int(q < 0.05)
        stats_rows.append(row)

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(results / "stat_tests.csv", index=False)

    # Plots
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 6))
    p1 = df[df["target"] != "none"].copy()
    sns.barplot(data=p1, x="target", y="compliance", hue="condition", errorbar="sd")
    plt.title("Constraint Compliance by Condition")
    plt.ylabel("Compliance Rate")
    plt.xlabel("Target Constraint")
    plt.legend(title="Condition")
    plt.tight_layout()
    plt.savefig(plots / "compliance_by_condition.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    p2 = df[df["target"].isin(["short", "long"]) & (df["condition"] != "no_control")].copy()
    sns.boxplot(data=p2, x="target", y="summary_wc", hue="condition")
    plt.title("Length Control: Summary Word Counts")
    plt.ylabel("Summary Word Count")
    plt.xlabel("Length Target")
    plt.tight_layout()
    plt.savefig(plots / "length_control_boxplot.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    p3 = df[df["target"].isin(["extractive", "abstractive"]) & (df["condition"] != "no_control")].copy()
    sns.boxplot(data=p3, x="target", y="extractive_trigram_overlap", hue="condition")
    plt.title("Style Control: Extractive Trigram Overlap")
    plt.ylabel("Extractive Trigram Overlap")
    plt.xlabel("Style Target")
    plt.tight_layout()
    plt.savefig(plots / "style_control_boxplot.png", dpi=160)
    plt.close()

    defaults = pd.read_csv(results / "default_constraints.csv")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=defaults, x="dataset", y="summary_wc")
    plt.title("Default Summary Length by Dataset (No Control)")
    plt.ylabel("Mean Summary Word Count")
    plt.xlabel("Dataset")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(plots / "default_length_by_dataset.png", dpi=160)
    plt.close()

    with (results / "analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "summary_stats": "results/summary_stats.csv",
                "stat_tests": "results/stat_tests.csv",
                "plots": [
                    "results/plots/compliance_by_condition.png",
                    "results/plots/length_control_boxplot.png",
                    "results/plots/style_control_boxplot.png",
                    "results/plots/default_length_by_dataset.png",
                ],
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
