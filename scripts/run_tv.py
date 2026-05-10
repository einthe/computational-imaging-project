from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.methods.tv import deblur_tv
from src.evaluation.metrics import psnr, ssim_score

import torch


INPUT_DIR = Path("data/degraded/test/noise_001")
TARGET_DIR = Path("data/processed/test")
OUTPUT_DIR = Path("results/images/tv")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path):
    image = Image.open(path).convert("RGB")
    image = np.asarray(image).astype(np.float32) / 255.0
    return image


def save_image(image, path):
    image = (image * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def main():

    psnr_scores = []
    ssim_scores = []

    image_paths = sorted(INPUT_DIR.glob("*"))

    for path in tqdm(image_paths):

        degraded = load_image(path)
        clean = load_image(TARGET_DIR / path.name)

        restored = deblur_tv(
            degraded,
            kernel_size=9,
            tv_weight=0.05,
            num_iterations=10,
        )

        save_image(restored, OUTPUT_DIR / path.name)

        restored_t = torch.tensor(restored).permute(2, 0, 1)
        clean_t = torch.tensor(clean).permute(2, 0, 1)

        psnr_scores.append(psnr(restored_t, clean_t))
        ssim_scores.append(ssim_score(restored_t, clean_t))

    print(f"Average PSNR: {sum(psnr_scores)/len(psnr_scores):.2f}")
    print(f"Average SSIM: {sum(ssim_scores)/len(ssim_scores):.4f}")


if __name__ == "__main__":
    main()