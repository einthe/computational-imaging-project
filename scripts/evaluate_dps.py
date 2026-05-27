from pathlib import Path
import csv
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.evaluation.metrics import psnr, ssim_score


BASE_DIR = Path("data/experiment_images")
ORIGINAL_DIR = BASE_DIR / "original"
DPS_DIR = BASE_DIR / "results" / "dps"
METRICS_PATH = BASE_DIR / "results" / "metrics_dps.csv"

NOISE_FOLDERS = {
    "noise_0005": 0.005,
    "noise_001": 0.01,
    "noise_005": 0.05,
    "noise_01": 0.1,
}


def load_image_np(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image).astype(np.float32) / 255.0


def np_to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float()


def evaluate_pair(pred_np: np.ndarray, clean_np: np.ndarray):
    pred_t = np_to_tensor(pred_np)
    clean_t = np_to_tensor(clean_np)
    return psnr(pred_t, clean_t), ssim_score(pred_t, clean_t)


def main():
    rows = []

    filenames = sorted([p.name for p in ORIGINAL_DIR.glob("*.png")])

    for noise_folder, noise_value in NOISE_FOLDERS.items():
        recon_dir = DPS_DIR / noise_folder

        for filename in tqdm(filenames, desc=f"Evaluating DPS {noise_folder}"):
            clean_path = ORIGINAL_DIR / filename
            dps_path = recon_dir / filename

            if not dps_path.exists():
                print(f"Missing DPS output: {dps_path}")
                continue

            clean_np = load_image_np(clean_path)
            dps_np = load_image_np(dps_path)

            dps_psnr, dps_ssim = evaluate_pair(dps_np, clean_np)

            rows.append({
                "filename": filename,
                "noise_folder": noise_folder,
                "noise_level": noise_value,
                "method": "dps",
                "psnr": dps_psnr,
                "ssim": dps_ssim,
                "runtime_seconds": "",
                "output_path": str(dps_path),
            })

    with open(METRICS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "noise_folder",
                "noise_level",
                "method",
                "psnr",
                "ssim",
                "runtime_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved DPS metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()