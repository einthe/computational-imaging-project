from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.evaluation.metrics import psnr, ssim_score


BASE_DIR = Path("data/experiment_images")
ORIGINAL_DIR = BASE_DIR / "original"
DPS_DIR = BASE_DIR / "results" / "dps"
RESULTS_DIR = BASE_DIR / "results"

METRICS_PATH = RESULTS_DIR / "metrics_dps.csv"


NOISE_FOLDERS = {
    "noise_0005": 0.005,
    "noise_001": 0.01,
    "noise_005": 0.05,
    "noise_01": 0.1,
}


# Runtime values in seconds.
# image index 0 = DPS output 00000.png
# image index 1 = DPS output 00001.png
# image index 2 = DPS output 00002.png
DPS_RUNTIMES = {
    "noise_0005": {
        0: 10 * 60 + 10,
        1: 10 * 60 + 10,
        2: 10 * 60 + 31,
    },
    "noise_001": {
        0: 12 * 60 + 49,
        1: 10 * 60 + 48,
        2: 11 * 60 + 31,
    },
    "noise_005": {
        0: 11 * 60 + 23,
        1: 11 * 60 + 13,
        2: 10 * 60 + 56,
    },
    "noise_01": {
        0: 12 * 60 + 4,
        1: 22 * 60 + 12,
        2: 15 * 60 + 22,
    },
}


FIELDNAMES = [
    "filename",
    "dps_filename",
    "noise_folder",
    "noise_level",
    "method",
    "psnr",
    "ssim",
    "runtime_seconds",
    "output_path",
]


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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    original_filenames = sorted([p.name for p in ORIGINAL_DIR.glob("*.png")])

    # DPS currently has only 00000.png, 00001.png, 00002.png.
    # These are assumed to correspond to the first 3 original images.
    original_filenames = original_filenames[:3]

    rows = []

    for noise_folder, noise_value in NOISE_FOLDERS.items():
        recon_dir = DPS_DIR / noise_folder

        for idx, original_filename in enumerate(
            tqdm(original_filenames, desc=f"Evaluating DPS {noise_folder}")
        ):
            dps_filename = f"{idx:05d}.png"

            clean_path = ORIGINAL_DIR / original_filename
            dps_path = recon_dir / dps_filename

            if not clean_path.exists():
                print(f"Missing clean image: {clean_path}")
                continue

            if not dps_path.exists():
                print(f"Missing DPS image: {dps_path}")
                continue

            clean_np = load_image_np(clean_path)
            dps_np = load_image_np(dps_path)

            value_psnr, value_ssim = evaluate_pair(dps_np, clean_np)

            runtime_seconds = DPS_RUNTIMES.get(noise_folder, {}).get(idx, "")

            rows.append({
                "filename": original_filename,
                "dps_filename": dps_filename,
                "noise_folder": noise_folder,
                "noise_level": noise_value,
                "method": "dps",
                "psnr": value_psnr,
                "ssim": value_ssim,
                "runtime_seconds": runtime_seconds,
                "output_path": str(dps_path),
            })

    with open(METRICS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved DPS metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()