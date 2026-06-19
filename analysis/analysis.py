"""Analysis script for the Stack Overflow Annual Developer Survey toy paper.

Inspects data/results.csv, builds the analysis frame, runs the descriptive
statistics and OLS regression that paper/main.tex cites, saves the two
figures referenced there, and writes results_table.csv.

Run from anywhere; paths are resolved relative to this file.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "results.csv"
FIG_DIR = ROOT / "paper" / "figures"
RESULTS_TABLE_PATH = ROOT / "results_table.csv"

EXPECTED = {
    "AI-tool use": "AISelect",
    "job satisfaction": "JobSat",
    "years of professional coding experience": "YearsCodePro",
    "primary developer role": "DevType",
}

AI_USE_ORDER = [
    "No, and I don't plan to",
    "No, but I plan to soon",
    "Yes, I use AI tools monthly or infrequently",
    "Yes, I use AI tools weekly",
    "Yes, I use AI tools daily",
]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_raw():
    if not DATA_PATH.exists():
        sys.exit(f"STOP: expected data file not found at {DATA_PATH}.")
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig", low_memory=False)


def check_columns(raw):
    section("1. Shape and column check")
    print(f"Row count:    {raw.shape[0]}")
    print(f"Column count: {raw.shape[1]}")

    print("\nExpected-variable column check:")
    for label, col in EXPECTED.items():
        print(f"  {label:45s} -> '{col}': present={col in raw.columns}")

    core_required = ["AISelect", "JobSat", "DevType"]
    missing_core = [c for c in core_required if c not in raw.columns]
    if missing_core:
        sys.exit(
            f"STOP: required column(s) missing from the CSV: {missing_core}. "
            "Cannot proceed without fabricating data."
        )

    if "YearsCodePro" in raw.columns:
        years_pro_col = "YearsCodePro"
    else:
        years_pro_col = "WorkExp"
        print(
            "\nNOTE: 'YearsCodePro' is not present in this survey year's schema. "
            "Substituting 'WorkExp' (years of professional work experience) as the "
            "closest available proxy for 'years of professional coding experience'. "
            "'YearsCode' (total years coding, including non-professional/hobby time) "
            "also exists but measures a different quantity and is reported separately "
            "below for comparison, not used as the control variable."
        )
    return years_pro_col


def build_analysis_frame(raw, years_pro_col):
    section("2. Building the analysis frame")
    cols = ["ResponseId", "AISelect", "JobSat", years_pro_col, "DevType"]
    if years_pro_col != "YearsCode" and "YearsCode" in raw.columns:
        cols.append("YearsCode")
    df = raw[cols].copy()

    df["ai_use_bin"] = np.where(
        df["AISelect"].str.startswith("Yes", na=False),
        1.0,
        np.where(df["AISelect"].str.startswith("No", na=False), 0.0, np.nan),
    )

    required = ["AISelect", "JobSat", years_pro_col, "DevType", "ai_use_bin"]
    analysis = df.dropna(subset=required).copy()

    print(f"Raw rows (selected columns):        {df.shape[0]}")
    print(f"Analysis frame after dropna:         {analysis.shape[0]}")
    print(
        f"Rows dropped for missingness:        {df.shape[0] - analysis.shape[0]} "
        f"({(df.shape[0] - analysis.shape[0]) / df.shape[0] * 100:.1f}% of selected rows)"
    )
    return df, analysis


def satisfaction_by_ai_use(analysis):
    section("3. Mean / median JobSat by AI-use category")
    order = [c for c in AI_USE_ORDER if c in analysis["AISelect"].unique()]
    by_cat = analysis.groupby("AISelect")["JobSat"].agg(["mean", "median", "std", "count"])
    by_cat = by_cat.loc[order]
    print(by_cat)
    return by_cat, order


def run_ols(analysis, years_pro_col):
    section("4. OLS regression")
    formula = f"JobSat ~ ai_use_bin + {years_pro_col} + C(DevType)"
    print(f"Specification: {formula}")
    model = smf.ols(formula, data=analysis).fit()
    coef = model.params["ai_use_bin"]
    se = model.bse["ai_use_bin"]
    p = model.pvalues["ai_use_bin"]
    print(f"  coefficient on ai_use_bin = {coef:.4f}")
    print(f"  SE                        = {se:.4f}")
    print(f"  p-value                   = {p:.4g}")
    print(f"  N                         = {int(model.nobs)}")
    print(f"  R^2                       = {model.rsquared:.4f}")
    return model, coef, se, p


def other_descriptives(raw, df, analysis, years_pro_col):
    section("5. Other descriptive statistics worth knowing before writing")

    print("\n(a) Missingness in raw data for the four key variables:")
    for col in ["AISelect", "JobSat", years_pro_col, "DevType"]:
        print(f"  {col:15s} missing = {raw[col].isna().mean() * 100:.1f}%")

    print("\n(b) AISelect category shares in raw data (incl. missing):")
    print(df["AISelect"].value_counts(normalize=True, dropna=False).mul(100).round(1))

    print("\n(c) DevType: top 10 of "
          f"{raw['DevType'].nunique()} categories in analysis frame:")
    print(analysis["DevType"].value_counts().head(10))
    print(
        "  Note: DevType is multi-select free text in this survey -- respondents "
        "can list several roles separated by ';', so category counts are not a "
        "clean partition."
    )

    print(f"\n(d) {years_pro_col} summary (used as the experience control):")
    print(analysis[years_pro_col].describe())

    if "YearsCode" in analysis.columns and years_pro_col != "YearsCode":
        print("\n(e) YearsCode (total years coding, incl. hobby time) for comparison:")
        print(analysis["YearsCode"].describe())

    print("\n(f) JobSat overall distribution in the analysis frame:")
    print(analysis["JobSat"].describe())

    print("\n(g) Selection signal: does experience predict AI-tool adoption?")
    corr = analysis[["ai_use_bin", years_pro_col]].corr().iloc[0, 1]
    print(
        f"  corr(ai_use_bin, {years_pro_col}) = {corr:.4f} -- "
        "a nonzero correlation here means AI-use and experience are entangled, "
        "which is exactly why the OLS control matters and why this is not a "
        "causal estimate."
    )

    print("\n(h) Mean JobSat for the five most common DevType categories:")
    top_roles = analysis["DevType"].value_counts().head(5).index
    print(
        analysis[analysis["DevType"].isin(top_roles)]
        .groupby("DevType")["JobSat"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )

    if "Country" in raw.columns:
        print("\n(i) Top 5 countries by respondent count (raw data, context on sample composition):")
        print(raw["Country"].value_counts().head(5))


def save_results_table(raw, analysis, coef, se, p, model):
    RESULTS_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "stat": [
                "n_raw",
                "n_analysis",
                "ols_coef_ai_use",
                "ols_se_ai_use",
                "ols_p_ai_use",
                "ols_r2",
                "ols_n",
            ],
            "value": [
                raw.shape[0],
                analysis.shape[0],
                coef,
                se,
                p,
                model.rsquared,
                int(model.nobs),
            ],
        }
    ).to_csv(RESULTS_TABLE_PATH, index=False)
    print(f"\nSaved summary table to {RESULTS_TABLE_PATH}")


def make_figures(analysis, order, years_pro_col):
    section("6. Figures")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    data_by_cat = [analysis.loc[analysis["AISelect"] == cat, "JobSat"] for cat in order]
    ax.boxplot(data_by_cat, tick_labels=order)
    ax.set_ylabel("Job satisfaction (0-10)")
    ax.set_xlabel("Reported AI-tool use")
    ax.set_title("Job satisfaction by reported AI-tool use")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    out1 = FIG_DIR / "fig1_satisfaction_by_ai_use.pdf"
    fig.savefig(out1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(analysis[years_pro_col], bins=30)
    ax.set_xlabel(f"Years of professional experience ({years_pro_col})")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of years of professional experience\n(analysis sample)")
    fig.tight_layout()
    out2 = FIG_DIR / "fig2_years_experience.pdf"
    fig.savefig(out2)
    plt.close(fig)

    for path in (out1, out2):
        print(f"  Saved {path} (exists={path.exists()})")


def main():
    raw = load_raw()
    years_pro_col = check_columns(raw)
    df, analysis = build_analysis_frame(raw, years_pro_col)
    by_cat, order = satisfaction_by_ai_use(analysis)
    model, coef, se, p = run_ols(analysis, years_pro_col)
    other_descriptives(raw, df, analysis, years_pro_col)
    save_results_table(raw, analysis, coef, se, p, model)
    make_figures(analysis, order, years_pro_col)
    section("Done")


if __name__ == "__main__":
    main()
