from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("data/experiment_images/results")

TV_NAFNET_CSV = RESULTS_DIR / "metrics_tv_nafnet.csv"
DPS_CSV = RESULTS_DIR / "metrics_dps.csv"

OUT_CSV = RESULTS_DIR / "metrics_all.csv"


def main():
    df_tv_nafnet = pd.read_csv(TV_NAFNET_CSV)
    df_dps = pd.read_csv(DPS_CSV)

    # Drop dps_filename before combining, because the other CSV does not have it.
    if "dps_filename" in df_dps.columns:
        df_dps = df_dps.drop(columns=["dps_filename"])

    combined = pd.concat([df_tv_nafnet, df_dps], ignore_index=True)

    combined.to_csv(OUT_CSV, index=False)

    print(f"Saved combined metrics to {OUT_CSV}")
    print()
    print(combined.groupby(["noise_folder", "method"])[["psnr", "ssim", "runtime_seconds"]].mean())


if __name__ == "__main__":
    main()