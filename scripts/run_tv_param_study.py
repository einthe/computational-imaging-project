from pathlib import Path
import csv
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.methods.tv import deblur_tv
from src.evaluation.metrics import psnr, ssim_score


BASE_DIR = Path("data/experiment_images")
ORIGINAL_DIR = BASE_DIR / "original"
RESULTS_DIR = BASE_DIR / "results"

METRICS_PATH = RESULTS_DIR / "metrics_tv_param_study.csv"

# Tune on one representative noise level first
NOISE_FOLDERS = {
    "noise_001": 0.01,
    # If you want more later, uncomment:
    # "noise_0005": 0.005,
    # "noise_005": 0.05,
    # "noise_01": 0.1,
}

TV_WEIGHTS = [0.01, 0.05, 0.1]
TV_ITERATIONS = [5, 10, 20]

FIELDNAMES = [
    "filename",
    "noise_folder",
    "noise_level",
    "method",
    "tv_weight",
    "num_iterations",
    "psnr",
    "ssim",
    "runtime_seconds",
    "output_path",
]


def load_image_np(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image).astype(np.float32) / 255.0


def save_image_np(image: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(path)


def np_to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float()


def evaluate_pair(pred_np: np.ndarray, clean_np: np.ndarray):
    pred_t = np_to_tensor(pred_np)
    clean_t = np_to_tensor(clean_np)
    return psnr(pred_t, clean_t), ssim_score(pred_t, clean_t)


def load_completed_rows():
    completed = set()

    if not METRICS_PATH.exists():
        return completed

    with open(METRICS_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add((
                row["filename"],
                row["noise_folder"],
                row["tv_weight"],
                row["num_iterations"],
            ))

    return completed


def append_row(row: dict):
    file_exists = METRICS_PATH.exists()

    with open(METRICS_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)
        f.flush()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    completed = load_completed_rows()
    print(f"Already completed TV param rows: {len(completed)}")

    filenames = sorted([p.name for p in ORIGINAL_DIR.glob("*.png")])

    for noise_folder, noise_value in NOISE_FOLDERS.items():
        degraded_dir = BASE_DIR / noise_folder

        for tv_weight in TV_WEIGHTS:
            for num_iterations in TV_ITERATIONS:
                config_name = f"w_{str(tv_weight).replace('.', '_')}_it_{num_iterations}"

                for filename in tqdm(
                    filenames,
                    desc=f"{noise_folder} | weight={tv_weight} | it={num_iterations}"
                ):
                    key = (
                        filename,
                        noise_folder,
                        str(tv_weight),
                        str(num_iterations),
                    )

                    if key in completed:
                        continue

                    clean_path = ORIGINAL_DIR / filename
                    degraded_path = degraded_dir / filename

                    if not clean_path.exists() or not degraded_path.exists():
                        print(f"Missing image for {filename}")
                        continue

                    clean_np = load_image_np(clean_path)
                    degraded_np = load_image_np(degraded_path)

                    out_path = (
                        RESULTS_DIR
                        / "tv_param_study"
                        / config_name
                        / noise_folder
                        / filename
                    )

                    if out_path.exists():
                        restored_np = load_image_np(out_path)
                        runtime = ""
                    else:
                        start = time.perf_counter()
                        restored_np = deblur_tv(
                            degraded_np,
                            kernel_size=9,
                            tv_weight=tv_weight,
                            num_iterations=num_iterations,
                        )
                        runtime = time.perf_counter() - start
                        save_image_np(restored_np, out_path)

                    value_psnr, value_ssim = evaluate_pair(restored_np, clean_np)

                    row = {
                        "filename": filename,
                        "noise_folder": noise_folder,
                        "noise_level": noise_value,
                        "method": "tv",
                        "tv_weight": tv_weight,
                        "num_iterations": num_iterations,
                        "psnr": value_psnr,
                        "ssim": value_ssim,
                        "runtime_seconds": runtime,
                        "output_path": str(out_path),
                    }

                    append_row(row)
                    completed.add(key)

    print(f"Done. Saved TV parameter study to {METRICS_PATH}")


if __name__ == "__main__":
    main()