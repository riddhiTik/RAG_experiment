import argparse
import sys
import numpy as np
import pandas as pd
from scipy import stats


def load_metric_values(csv_path: str, metric: str, mode: str | None = None, seed: int | None = None) -> np.ndarray:
    """
    Load a metric column from a CSV and optionally filter by mode and/or seed.
    Returns a 1D numpy array of floats with NaNs removed.
    """
    df = pd.read_csv(csv_path)

    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in {csv_path}. Available columns: {list(df.columns)}")

    if mode is not None:
        if "mode" not in df.columns:
            raise ValueError(f"'mode' column not found in {csv_path}, but you passed --mode.")
        df = df[df["mode"] == mode]

    if seed is not None:
        if "seed" not in df.columns:
            raise ValueError(f"'seed' column not found in {csv_path}, but you passed --seed.")
        df = df[df["seed"] == seed]

    vals = pd.to_numeric(df[metric], errors="coerce").dropna().to_numpy(dtype=float)
    return vals


def two_sample_ttest_pvalue(group_a: np.ndarray, group_b: np.ndarray, equal_var: bool = True) -> dict:
    """
    Two-sample independent t-test (two-tailed) returning t, p, df and basic stats.
    If equal_var=False, uses Welch's t-test.
    """
    if group_a.size < 2 or group_b.size < 2:
        raise ValueError("Each group must have at least 2 numeric values.")

    # SciPy computes two-sided p-value by default
    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=equal_var)

    # Degrees of freedom:
    if equal_var:
        df = group_a.size + group_b.size - 2
    else:
        # Welch-Satterthwaite approximation
        s1 = np.var(group_a, ddof=1)
        s2 = np.var(group_b, ddof=1)
        n1 = group_a.size
        n2 = group_b.size
        num = (s1 / n1 + s2 / n2) ** 2
        den = (s1**2) / (n1**2 * (n1 - 1)) + (s2**2) / (n2**2 * (n2 - 1))
        df = num / den

    return {
        "n_A": int(group_a.size),
        "n_B": int(group_b.size),
        "mean_A": float(np.mean(group_a)),
        "mean_B": float(np.mean(group_b)),
        "std_A": float(np.std(group_a, ddof=1)),
        "std_B": float(np.std(group_b, ddof=1)),
        "t_stat": float(t_stat),
        "df": float(df),
        "p_value": float(p_value),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Two-sample t-test (p-value) from two CSVs for a chosen metric column."
    )
    parser.add_argument("--csv_a", required=True, help="Path to CSV for group A")
    parser.add_argument("--csv_b", required=True, help="Path to CSV for group B")
    parser.add_argument(
        "--metric",
        default="exposure_disparity",
        help="Which column to test (default: exposure_disparity)",
    )
    parser.add_argument("--mode_a", default=None, help="Filter group A by mode (optional)")
    parser.add_argument("--mode_b", default=None, help="Filter group B by mode (optional)")
    parser.add_argument("--seed", type=int, default=None, help="Filter BOTH groups by seed (optional)")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Significance level for decision text (default: 0.01)",
    )
    parser.add_argument(
        "--welch",
        action="store_true",
        help="Use Welch's t-test (unequal variances). Default is pooled/equal variances.",
    )

    args = parser.parse_args()

    try:
        A = load_metric_values(args.csv_a, args.metric, mode=args.mode_a, seed=args.seed)
        B = load_metric_values(args.csv_b, args.metric, mode=args.mode_b, seed=args.seed)

        results = two_sample_ttest_pvalue(A, B, equal_var=(not args.welch))

        significant = results["p_value"] <= args.alpha

        print("=== Two-sample t-test (two-tailed) ===")
        print(f"metric: {args.metric}")
        print(f"group A csv: {args.csv_a}")
        print(f"group B csv: {args.csv_b}")
        if args.mode_a is not None:
            print(f"mode A filter: {args.mode_a}")
        if args.mode_b is not None:
            print(f"mode B filter: {args.mode_b}")
        if args.seed is not None:
            print(f"seed filter: {args.seed}")
        print(f"test type: {'Welch (unequal variances)' if args.welch else 'Pooled (equal variances)'}")
        print()
        print(f"n_A={results['n_A']}  mean_A={results['mean_A']:.6f}  std_A={results['std_A']:.6f}")
        print(f"n_B={results['n_B']}  mean_B={results['mean_B']:.6f}  std_B={results['std_B']:.6f}")
        print()
        print(f"t = {results['t_stat']:.6f}")
        print(f"df = {results['df']:.3f}")
        print(f"p = {results['p_value']:.10f}")
        print()
        print(f"alpha = {args.alpha}")
        print("Decision: " + ("REJECT H0 (difference is statistically significant)"
                              if significant else "FAIL TO REJECT H0 (not statistically significant)"))

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
