from pathlib import Path
import csv
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.methods.tv import deblur_tv
from src.models.nafnet import NAFNetSmall
from src.evaluation.metrics import psnr, ssim_score


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BASE_DIR = Path("data/experiment_images")
ORIGINAL_DIR = BASE_DIR / "original"
RESULTS_DIR = BASE_DIR / "results"

METRICS_PATH = RESULTS_DIR / "metrics_tv_nafnet.csv"

NAFNET_CHECKPOINT = Path("checkpoints/models/best_nafnet.pth")

NOISE_FOLDERS = {
    "noise_0005": 0.005,
    "noise_001": 0.01,
    "noise_005": 0.05,
    "noise_01": 0.1,
}

TV_WEIGHT = 0.05
TV_ITERATIONS = 10

FIELDNAMES = [
    "filename",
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


def save_image_np(image: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(path)


def np_to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float()


def tensor_to_np(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def evaluate_pair(pred_np: np.ndarray, clean_np: np.ndarray):
    pred_t = np_to_tensor(pred_np)
    clean_t = np_to_tensor(clean_np)
    return psnr(pred_t, clean_t), ssim_score(pred_t, clean_t)


def load_nafnet():
    model = NAFNetSmall().to(DEVICE)
    model.load_state_dict(torch.load(NAFNET_CHECKPOINT, map_location=DEVICE))
    model.eval()
    return model


def run_nafnet(model, degraded_np: np.ndarray) -> np.ndarray:
    degraded_t = np_to_tensor(degraded_np).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(degraded_t)[0]

    return tensor_to_np(pred)


def load_completed_rows() -> set[tuple[str, str, str]]:
    """
    Returns keys of already completed rows:
    (filename, noise_folder, method)
    """
    completed = set()

    if not METRICS_PATH.exists():
        return completed

    with open(METRICS_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add(
                (
                    row["filename"],
                    row["noise_folder"],
                    row["method"],
                )
            )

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

    print(f"Using device: {DEVICE}")
    print(f"Already completed rows: {len(completed)}")

    model = load_nafnet()

    filenames = sorted([p.name for p in ORIGINAL_DIR.glob("*.png")])

    for noise_folder, noise_value in NOISE_FOLDERS.items():
        degraded_dir = BASE_DIR / noise_folder

        for filename in tqdm(filenames, desc=f"Evaluating {noise_folder}"):
            clean_path = ORIGINAL_DIR / filename
            degraded_path = degraded_dir / filename

            if not clean_path.exists():
                print(f"Missing clean image: {clean_path}")
                continue

            if not degraded_path.exists():
                print(f"Missing degraded image: {degraded_path}")
                continue

            clean_np = load_image_np(clean_path)
            degraded_np = load_image_np(degraded_path)

            # ------------------------------------------------------------
            # 1. Degraded baseline
            # ------------------------------------------------------------
            key = (filename, noise_folder, "degraded")

            if key not in completed:
                degraded_psnr, degraded_ssim = evaluate_pair(degraded_np, clean_np)

                row = {
                    "filename": filename,
                    "noise_folder": noise_folder,
                    "noise_level": noise_value,
                    "method": "degraded",
                    "psnr": degraded_psnr,
                    "ssim": degraded_ssim,
                    "runtime_seconds": 0.0,
                    "output_path": str(degraded_path),
                }

                append_row(row)
                completed.add(key)

            # ------------------------------------------------------------
            # 2. TV
            # ------------------------------------------------------------
            key = (filename, noise_folder, "tv")
            tv_out_path = RESULTS_DIR / "tv" / noise_folder / filename

            if key not in completed:
                if tv_out_path.exists():
                    tv_np = load_image_np(tv_out_path)
                    runtime = ""
                else:
                    start = time.perf_counter()

                    tv_np = deblur_tv(
                        degraded_np,
                        kernel_size=9,
                        tv_weight=TV_WEIGHT,
                        num_iterations=TV_ITERATIONS,
                    )

                    runtime = time.perf_counter() - start
                    save_image_np(tv_np, tv_out_path)

                tv_psnr, tv_ssim = evaluate_pair(tv_np, clean_np)

                row = {
                    "filename": filename,
                    "noise_folder": noise_folder,
                    "noise_level": noise_value,
                    "method": "tv",
                    "psnr": tv_psnr,
                    "ssim": tv_ssim,
                    "runtime_seconds": runtime,
                    "output_path": str(tv_out_path),
                }

                append_row(row)
                completed.add(key)

            # ------------------------------------------------------------
            # 3. NAFNet
            # ------------------------------------------------------------
            key = (filename, noise_folder, "nafnet")
            nafnet_out_path = RESULTS_DIR / "nafnet" / noise_folder / filename

            if key not in completed:
                if nafnet_out_path.exists():
                    nafnet_np = load_image_np(nafnet_out_path)
                    runtime = ""
                else:
                    start = time.perf_counter()

                    nafnet_np = run_nafnet(model, degraded_np)

                    runtime = time.perf_counter() - start
                    save_image_np(nafnet_np, nafnet_out_path)

                nafnet_psnr, nafnet_ssim = evaluate_pair(nafnet_np, clean_np)

                row = {
                    "filename": filename,
                    "noise_folder": noise_folder,
                    "noise_level": noise_value,
                    "method": "nafnet",
                    "psnr": nafnet_psnr,
                    "ssim": nafnet_ssim,
                    "runtime_seconds": runtime,
                    "output_path": str(nafnet_out_path),
                }

                append_row(row)
                completed.add(key)

    print(f"Done. Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()