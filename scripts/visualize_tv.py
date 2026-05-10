from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


CLEAN_DIR = Path("data/processed/test")
DEGRADED_DIR = Path("data/degraded/test/noise_001")
TV_DIR = Path("results/images/tv")
OUT_DIR = Path("results/plots/tv")

OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path):
    return Image.open(path).convert("RGB")


def main():
    filenames = sorted([p.name for p in TV_DIR.glob("*")])[:5]

    for filename in filenames:
        clean = load_image(CLEAN_DIR / filename)
        degraded = load_image(DEGRADED_DIR / filename)
        tv = load_image(TV_DIR / filename)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(clean)
        axes[0].set_title("Clean")

        axes[1].imshow(degraded)
        axes[1].set_title("Degraded")

        axes[2].imshow(tv)
        axes[2].set_title("TV Reconstruction")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(OUT_DIR / f"tv_comparison_{filename}.png", dpi=200)
        plt.close()

    print(f"Saved comparisons to {OUT_DIR}")


if __name__ == "__main__":
    main()