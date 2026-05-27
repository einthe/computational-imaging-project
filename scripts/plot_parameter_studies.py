from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("data/experiment_images/results")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TV_CSV = RESULTS_DIR / "metrics_tv_param_study.csv"
NAFNET_CSV = RESULTS_DIR / "metrics_nafnet_param_study.csv"


def save_bar_plot(df, x_col, y_col, title, xlabel, ylabel, output_path):
    plt.figure(figsize=(8, 5))

    plt.bar(df[x_col].astype(str), df[y_col])

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_tv_parameter_study():
    if not TV_CSV.exists():
        print(f"Missing TV CSV: {TV_CSV}")
        return

    df = pd.read_csv(TV_CSV)

    # Average across images for each TV configuration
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

    summary.to_csv(PLOTS_DIR / "tv_param_summary.csv", index=False)

    save_bar_plot(
        summary,
        x_col="config",
        y_col="psnr_mean",
        title="TV Parameter Study: Average PSNR",
        xlabel="TV Configuration",
        ylabel="Average PSNR",
        output_path=PLOTS_DIR / "tv_param_psnr.png",
    )

    save_bar_plot(
        summary,
        x_col="config",
        y_col="ssim_mean",
        title="TV Parameter Study: Average SSIM",
        xlabel="TV Configuration",
        ylabel="Average SSIM",
        output_path=PLOTS_DIR / "tv_param_ssim.png",
    )

    save_bar_plot(
        summary,
        x_col="config",
        y_col="runtime_mean",
        title="TV Parameter Study: Average Runtime",
        xlabel="TV Configuration",
        ylabel="Runtime per Image (seconds)",
        output_path=PLOTS_DIR / "tv_param_runtime.png",
    )

    best_psnr = summary.loc[summary["psnr_mean"].idxmax()]
    best_ssim = summary.loc[summary["ssim_mean"].idxmax()]

    print("TV parameter study complete.")
    print("Best TV by PSNR:")
    print(best_psnr)
    print()
    print("Best TV by SSIM:")
    print(best_ssim)


def plot_nafnet_parameter_study():
    if not NAFNET_CSV.exists():
        print(f"Missing NAFNet CSV: {NAFNET_CSV}")
        return

    df = pd.read_csv(NAFNET_CSV)

    # Average across images for each checkpoint / epoch count
    summary = (
        df.groupby(["checkpoint_name", "epochs"])
        .agg(
            psnr_mean=("psnr", "mean"),
            ssim_mean=("ssim", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
    )

    summary = summary.sort_values("epochs")
    summary.to_csv(PLOTS_DIR / "nafnet_param_summary.csv", index=False)

    # PSNR vs epochs
    plt.figure(figsize=(7, 5))
    plt.plot(summary["epochs"], summary["psnr_mean"], marker="o")
    plt.title("NAFNet Epoch Study: Average PSNR")
    plt.xlabel("Training Epochs")
    plt.ylabel("Average PSNR")
    plt.xticks(summary["epochs"])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "nafnet_epochs_psnr.png", dpi=200)
    plt.close()

    # SSIM vs epochs
    plt.figure(figsize=(7, 5))
    plt.plot(summary["epochs"], summary["ssim_mean"], marker="o")
    plt.title("NAFNet Epoch Study: Average SSIM")
    plt.xlabel("Training Epochs")
    plt.ylabel("Average SSIM")
    plt.xticks(summary["epochs"])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "nafnet_epochs_ssim.png", dpi=200)
    plt.close()

    # Runtime vs epochs
    plt.figure(figsize=(7, 5))
    plt.plot(summary["epochs"], summary["runtime_mean"], marker="o")
    plt.title("NAFNet Epoch Study: Average Runtime")
    plt.xlabel("Training Epochs")
    plt.ylabel("Runtime per Image (seconds)")
    plt.xticks(summary["epochs"])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "nafnet_epochs_runtime.png", dpi=200)
    plt.close()

    best_psnr = summary.loc[summary["psnr_mean"].idxmax()]
    best_ssim = summary.loc[summary["ssim_mean"].idxmax()]

    print("NAFNet parameter study complete.")
    print("Best NAFNet by PSNR:")
    print(best_psnr)
    print()
    print("Best NAFNet by SSIM:")
    print(best_ssim)


def main():
    plot_tv_parameter_study()
    print("-" * 60)
    plot_nafnet_parameter_study()

    print()
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()