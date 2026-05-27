from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("data/experiment_images/results")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_ALL = RESULTS_DIR / "metrics_all.csv"
TV_PARAM_CSV = RESULTS_DIR / "metrics_tv_param_study.csv"
NAFNET_PARAM_CSV = RESULTS_DIR / "metrics_nafnet_param_study.csv"


NOISE_ORDER = ["noise_0005", "noise_001", "noise_005", "noise_01"]
NOISE_LABELS = {
    "noise_0005": "0.005",
    "noise_001": "0.01",
    "noise_005": "0.05",
    "noise_01": "0.1",
}

METHOD_ORDER = ["degraded", "tv", "nafnet", "dps"]


def load_metrics_all():
    df = pd.read_csv(METRICS_ALL)

    df["noise_folder"] = pd.Categorical(
        df["noise_folder"],
        categories=NOISE_ORDER,
        ordered=True,
    )

    df["method"] = pd.Categorical(
        df["method"],
        categories=METHOD_ORDER,
        ordered=True,
    )

    return df


def save_summary_table(df):
    summary = (
        df.groupby(["noise_folder", "noise_level", "method"], observed=False)
        .agg(
            psnr_mean=("psnr", "mean"),
            psnr_std=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            ssim_std=("ssim", "std"),
            runtime_mean=("runtime_seconds", "mean"),
            runtime_std=("runtime_seconds", "std"),
            count=("filename", "count"),
        )
        .reset_index()
    )

    out_path = PLOTS_DIR / "summary_by_noise_and_method.csv"
    summary.to_csv(out_path, index=False)
    print(f"Saved summary table: {out_path}")

    return summary


def plot_metric_vs_noise(summary, metric_col, ylabel, title, output_name):
    plot_df = summary.pivot_table(
        index="noise_level",
        columns="method",
        values=metric_col,
        aggfunc="mean",
        observed=False,
    ).reset_index()

    plot_df = plot_df.sort_values("noise_level")

    plt.figure(figsize=(8, 5))

    for method in METHOD_ORDER:
        if method not in plot_df.columns:
            continue

        method_data = plot_df[["noise_level", method]].dropna()

        if method_data.empty:
            continue

        plt.plot(
            method_data["noise_level"],
            method_data[method],
            marker="o",
            linestyle="-",
            linewidth=2,
            markersize=6,
            label=method,
        )

    plt.title(title)
    plt.xlabel("Noise level")
    plt.ylabel(ylabel)

    plt.xticks(
        [0.005, 0.01, 0.05, 0.1],
        ["0.005", "0.01", "0.05", "0.1"],
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = PLOTS_DIR / output_name
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved plot: {out_path}")


def plot_runtime_by_method(summary):
    runtime_summary = (
        summary.groupby("method", observed=False)
        .agg(runtime_mean=("runtime_mean", "mean"))
        .reset_index()
    )

    runtime_summary = runtime_summary.dropna(subset=["runtime_mean"])

    plt.figure(figsize=(7, 5))
    plt.bar(runtime_summary["method"].astype(str), runtime_summary["runtime_mean"])

    plt.title("Average Runtime per Method")
    plt.xlabel("Method")
    plt.ylabel("Runtime per Image (seconds)")
    plt.tight_layout()

    out_path = PLOTS_DIR / "runtime_by_method.png"
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved plot: {out_path}")


def plot_psnr_ssim_scatter(df):
    plt.figure(figsize=(7, 5))

    for method in METHOD_ORDER:
        method_df = df[df["method"] == method]

        if method_df.empty:
            continue

        plt.scatter(
            method_df["psnr"],
            method_df["ssim"],
            label=method,
            alpha=0.75,
        )

    plt.title("PSNR vs SSIM")
    plt.xlabel("PSNR")
    plt.ylabel("SSIM")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = PLOTS_DIR / "psnr_vs_ssim_scatter.png"
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved plot: {out_path}")


def plot_tv_parameter_study():
    if not TV_PARAM_CSV.exists():
        print(f"Skipping TV parameter plots, missing: {TV_PARAM_CSV}")
        return

    df = pd.read_csv(TV_PARAM_CSV)

    summary = (
        df.groupby(["tv_weight", "num_iterations"])
        .agg(
            psnr_mean=("psnr", "mean"),
            ssim_mean=("ssim", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
    )

    summary["config"] = summary.apply(
        lambda row: f"w={row['tv_weight']}, it={int(row['num_iterations'])}",
        axis=1,
    )

    summary = summary.sort_values(["tv_weight", "num_iterations"])
    summary.to_csv(PLOTS_DIR / "tv_parameter_summary.csv", index=False)

    for metric, ylabel, filename in [
        ("psnr_mean", "Average PSNR", "tv_parameter_psnr.png"),
        ("ssim_mean", "Average SSIM", "tv_parameter_ssim.png"),
        ("runtime_mean", "Runtime per Image (seconds)", "tv_parameter_runtime.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.bar(summary["config"], summary[metric])
        plt.title(f"TV Parameter Study: {ylabel}")
        plt.xlabel("TV configuration")
        plt.ylabel(ylabel)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        out_path = PLOTS_DIR / filename
        plt.savefig(out_path, dpi=200)
        plt.close()

        print(f"Saved plot: {out_path}")

    best_psnr = summary.loc[summary["psnr_mean"].idxmax()]
    best_ssim = summary.loc[summary["ssim_mean"].idxmax()]

    print("\nBest TV config by PSNR:")
    print(best_psnr)

    print("\nBest TV config by SSIM:")
    print(best_ssim)


def plot_nafnet_parameter_study():
    if not NAFNET_PARAM_CSV.exists():
        print(f"Skipping NAFNet parameter plots, missing: {NAFNET_PARAM_CSV}")
        return

    df = pd.read_csv(NAFNET_PARAM_CSV)

    summary = (
        df.groupby(["checkpoint_name", "epochs"])
        .agg(
            psnr_mean=("psnr", "mean"),
            ssim_mean=("ssim", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values("epochs")
    )

    summary.to_csv(PLOTS_DIR / "nafnet_parameter_summary.csv", index=False)

    for metric, ylabel, filename in [
        ("psnr_mean", "Average PSNR", "nafnet_epochs_psnr.png"),
        ("ssim_mean", "Average SSIM", "nafnet_epochs_ssim.png"),
        ("runtime_mean", "Runtime per Image (seconds)", "nafnet_epochs_runtime.png"),
    ]:
        plt.figure(figsize=(7, 5))
        plt.plot(summary["epochs"], summary[metric], marker="o")
        plt.title(f"NAFNet Epoch Study: {ylabel}")
        plt.xlabel("Training epochs")
        plt.ylabel(ylabel)
        plt.xticks(summary["epochs"])
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        out_path = PLOTS_DIR / filename
        plt.savefig(out_path, dpi=200)
        plt.close()

        print(f"Saved plot: {out_path}")

    best_psnr = summary.loc[summary["psnr_mean"].idxmax()]
    best_ssim = summary.loc[summary["ssim_mean"].idxmax()]

    print("\nBest NAFNet checkpoint by PSNR:")
    print(best_psnr)

    print("\nBest NAFNet checkpoint by SSIM:")
    print(best_ssim)


def main():
    if not METRICS_ALL.exists():
        raise FileNotFoundError(f"Missing file: {METRICS_ALL}")

    df = load_metrics_all()
    summary = save_summary_table(df)

    # Main final result plots
    plot_metric_vs_noise(
        summary,
        metric_col="psnr_mean",
        ylabel="Average PSNR",
        title="PSNR vs Noise Level",
        output_name="final_psnr_vs_noise.png",
    )

    plot_metric_vs_noise(
        summary,
        metric_col="ssim_mean",
        ylabel="Average SSIM",
        title="SSIM vs Noise Level",
        output_name="final_ssim_vs_noise.png",
    )

    plot_runtime_by_method(summary)
    plot_psnr_ssim_scatter(df)

    # Parameter study plots
    plot_tv_parameter_study()
    plot_nafnet_parameter_study()

    print()
    print(f"All plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()