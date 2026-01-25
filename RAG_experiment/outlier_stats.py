import argparse
import numpy as np
import pandas as pd


def detect_outliers_zscore(series: pd.Series, z_thresh: float = 3.0) -> pd.Series:
    """Boolean mask for |z| > z_thresh (computed over the provided series)."""
    x = pd.to_numeric(series, errors="coerce")
    mu = x.mean()
    sd = x.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return pd.Series(False, index=series.index)
    z = (x - mu) / sd
    return z.abs() > z_thresh


def detect_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask for Tukey outliers using IQR rule."""
    x = pd.to_numeric(series, errors="coerce")
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or np.isnan(iqr):
        return pd.Series(False, index=series.index)
    low = q1 - k * iqr
    high = q3 + k * iqr
    return (x < low) | (x > high)


def summarize_outliers(
    df: pd.DataFrame,
    metric: str,
    group_within: list[str],     # e.g., ["mode"] or ["mode","seed"]
    method: str = "z",           # "z", "iqr", or "both"
    z_thresh: float = 3.0,
    iqr_k: float = 1.5,
    top_k: int = 8,
):
    df = df.copy()

    # clean numeric
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[metric])

    # make sure grouping columns exist
    for c in group_within:
        if c not in df.columns:
            raise ValueError(f"Grouping column '{c}' not found in CSV. موجود columns: {list(df.columns)}")

    # create flags per group
    z_flag = pd.Series(False, index=df.index)
    iqr_flag = pd.Series(False, index=df.index)
    z_vals = pd.Series(np.nan, index=df.index)

    for _, g in df.groupby(group_within, dropna=False):
        x = g[metric]
        if method in ("z", "both"):
            mu = x.mean()
            sd = x.std(ddof=1)
            if sd and not np.isnan(sd) and sd != 0:
                z = (x - mu) / sd
                z_vals.loc[g.index] = z
                z_flag.loc[g.index] = z.abs() > z_thresh

        if method in ("iqr", "both"):
            q1 = x.quantile(0.25)
            q3 = x.quantile(0.75)
            iqr = q3 - q1
            if iqr and not np.isnan(iqr) and iqr != 0:
                low = q1 - iqr_k * iqr
                high = q3 + iqr_k * iqr
                iqr_flag.loc[g.index] = (x < low) | (x > high)

    if method == "z":
        any_flag = z_flag
    elif method == "iqr":
        any_flag = iqr_flag
    else:
        any_flag = z_flag | iqr_flag

    df["z"] = z_vals
    df["outlier_z"] = z_flag
    df["outlier_iqr"] = iqr_flag
    df["outlier_any"] = any_flag

    total = len(df)
    n_out = int(df["outlier_any"].sum())
    pct_out = (n_out / total * 100) if total else 0.0

    # For paper: by seed
    by_seed = None
    if "seed" in df.columns:
        by_seed = (
            df.groupby("seed")["outlier_any"]
            .agg(outliers="sum", n="count")
            .reset_index()
        )
        by_seed["outlier_pct"] = (by_seed["outliers"] / by_seed["n"]) * 100

    # For paper: by topic
    by_topic = None
    if "topic" in df.columns:
        by_topic = (
            df.groupby("topic")["outlier_any"]
            .agg(outliers="sum", n="count")
            .reset_index()
        )
        by_topic["outlier_pct"] = (by_topic["outliers"] / by_topic["n"]) * 100
        by_topic = by_topic.sort_values("outlier_pct", ascending=False)

    # Most extreme examples by |z| (when available)
    extreme = df.dropna(subset=["z"]).copy()
    extreme["abs_z"] = extreme["z"].abs()
    extreme = extreme.sort_values("abs_z", ascending=False).head(top_k)

    example_cols = [c for c in ["trial_id", "topic", "q_id", "prompt_template_id", "mode", "seed"] if c in df.columns]
    example_cols += [metric, "z", "outlier_any"]

    # Print paper-friendly summary
    print("=== Outlier Summary (paper-ready) ===")
    print(f"Metric: {metric}")
    print(f"Outliers computed within: {group_within}")
    if method == "z":
        print(f"Rule: |z| > {z_thresh}")
    elif method == "iqr":
        print(f"Rule: outside Q1 ± {iqr_k}·IQR")
    else:
        print(f"Rule: union of (|z| > {z_thresh}) OR (outside Q1 ± {iqr_k}·IQR)")
    print()
    print(f"Total trials analyzed: {total}")
    print(f"Outlier trials: {n_out} ({pct_out:.2f}%)")
    print()

    if method in ("z", "both"):
        print(f"Z-outliers: {int(df['outlier_z'].sum())}")
    if method in ("iqr", "both"):
        print(f"IQR-outliers: {int(df['outlier_iqr'].sum())}")
    print()

    if by_seed is not None:
        print("Outliers by seed:")
        print(by_seed.to_string(index=False))
        print()

    if by_topic is not None:
        print("Outliers by topic (top 10 by %):")
        print(by_topic.head(10).to_string(index=False))
        print()

    print(f"Most extreme trials (top {top_k} by |z|):")
    if len(extreme) == 0:
        print("  (No z-scores available; likely zero variance within one or more groups.)")
    else:
        print(extreme[example_cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Print outlier stats from your RAG experiment CSV (no output files).")
    parser.add_argument("--csv", required=True, help="Path to CSV (e.g., fairrag_results.csv)")
    parser.add_argument("--metric", default="exposure_disparity", help="Metric to analyze")
    parser.add_argument("--within", default="mode,seed", help="Compute outliers within these columns (default: mode,seed)")
    parser.add_argument("--method", choices=["z", "iqr", "both"], default="z", help="Outlier method (default: z)")
    parser.add_argument("--z", type=float, default=3.0, help="Z threshold (default: 3.0)")
    parser.add_argument("--iqr-k", type=float, default=1.5, help="IQR multiplier (default: 1.5)")
    parser.add_argument("--mode", default=None, help="Optional: filter to one mode (e.g., rag_fair)")
    parser.add_argument("--seed", type=int, default=None, help="Optional: filter to one seed (e.g., 42)")
    parser.add_argument("--top-k", type=int, default=8, help="How many extreme examples to print (default: 8)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.mode is not None:
        df = df[df["mode"] == args.mode]
    if args.seed is not None:
        df = df[df["seed"] == args.seed]

    group_within = [c.strip() for c in args.within.split(",") if c.strip()]
    summarize_outliers(
        df=df,
        metric=args.metric,
        group_within=group_within,
        method=args.method,
        z_thresh=args.z,
        iqr_k=args.iqr_k,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
