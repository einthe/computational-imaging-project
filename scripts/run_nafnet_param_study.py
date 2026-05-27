from pathlib import Path
import csv
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.models.nafnet import NAFNetSmall
from src.evaluation.metrics import psnr, ssim_score


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BASE_DIR = Path("data/experiment_images")
ORIGINAL_DIR = BASE_DIR / "original"
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINT_DIR = Path("checkpoints/models")

METRICS_PATH = RESULTS_DIR / "metrics_nafnet_param_study.csv"

# Tune on one representative noise level first
NOISE_FOLDERS = {
    "noise_001": 0.01,
    # Uncomment later if desired:
    # "noise_0005": 0.005,
    # "noise_005": 0.05,
    # "noise_01": 0.1,
}

# Update these names to match your actual saved checkpoints
CHECKPOINTS = {
    "nafnet_epochs_03": {
        "epochs": 3,
        "path": CHECKPOINT_DIR / "nafnet_epochs_03.pth",
    },
    "nafnet_epochs_06": {
        "epochs": 6,
        "path": CHECKPOINT_DIR / "nafnet_epochs_06.pth",
    },
    "nafnet_epochs_10": {
        "epochs": 10,
        "path": CHECKPOINT_DIR / "nafnet_epochs_10.pth",
    },
}

FIELDNAMES = [
    "filename",
    "noise_folder",
    "noise_level",
    "method",
    "checkpoint_name",
    "epochs",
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


def load_model(checkpoint_path: Path):
    model = NAFNetSmall().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()
    return model


def run_nafnet(model, degraded_np: np.ndarray) -> np.ndarray:
    degraded_t = np_to_tensor(degraded_np).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(degraded_t)[0]

    return tensor_to_np(pred)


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
                row["checkpoint_name"],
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
    print(f"Using device: {DEVICE}")
    print(f"Already completed NAFNet param rows: {len(completed)}")

    filenames = sorted([p.name for p in ORIGINAL_DIR.glob("*.png")])

    for checkpoint_name, checkpoint_info in CHECKPOINTS.items():
        checkpoint_path = checkpoint_info["path"]
        epochs = checkpoint_info["epochs"]

        if not checkpoint_path.exists():
            print(f"Missing checkpoint: {checkpoint_path}")
            continue

        print(f"Loading {checkpoint_name} from {checkpoint_path}")
        model = load_model(checkpoint_path)

        for noise_folder, noise_value in NOISE_FOLDERS.items():
            degraded_dir = BASE_DIR / noise_folder

            for filename in tqdm(
                filenames,
                desc=f"{checkpoint_name} | {noise_folder}"
            ):
                key = (filename, noise_folder, checkpoint_name)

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
                    / "nafnet_param_study"
                    / checkpoint_name
                    / noise_folder
                    / filename
                )

                if out_path.exists():
                    restored_np = load_image_np(out_path)
                    runtime = ""
                else:
                    start = time.perf_counter()
                    restored_np = run_nafnet(model, degraded_np)
                    runtime = time.perf_counter() - start
                    save_image_np(restored_np, out_path)

                value_psnr, value_ssim = evaluate_pair(restored_np, clean_np)

                row = {
                    "filename": filename,
                    "noise_folder": noise_folder,
                    "noise_level": noise_value,
                    "method": "nafnet",
                    "checkpoint_name": checkpoint_name,
                    "epochs": epochs,
                    "psnr": value_psnr,
                    "ssim": value_ssim,
                    "runtime_seconds": runtime,
                    "output_path": str(out_path),
                }

                append_row(row)
                completed.add(key)

    print(f"Done. Saved NAFNet parameter study to {METRICS_PATH}")


if __name__ == "__main__":
    main()