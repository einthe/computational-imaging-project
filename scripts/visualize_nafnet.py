from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

from src.models.nafnet import NAFNetSmall


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

MODEL_PATH = "checkpoints/models/best_nafnet.pth"

CLEAN_DIR = Path("data/processed/test")
DEGRADED_DIR = Path("data/degraded/test/noise_001")

OUT_DIR = Path("results/plots/nafnet")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path):
    image = Image.open(path).convert("RGB")
    return transforms.ToTensor()(image)


def tensor_to_image(tensor):
    image = tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = image.clip(0, 1)
    return image


def main():

    model = NAFNetSmall().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    filenames = sorted([p.name for p in DEGRADED_DIR.glob("*")])[:5]

    for filename in filenames:

        clean = load_image(CLEAN_DIR / filename)
        degraded = load_image(DEGRADED_DIR / filename)

        with torch.no_grad():
            pred = model(degraded.unsqueeze(0).to(DEVICE))[0]

        clean_img = tensor_to_image(clean)
        degraded_img = tensor_to_image(degraded)
        pred_img = tensor_to_image(pred)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(clean_img)
        axes[0].set_title("Clean")

        axes[1].imshow(degraded_img)
        axes[1].set_title("Degraded")

        axes[2].imshow(pred_img)
        axes[2].set_title("NAFNet Reconstruction")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()

        plt.savefig(
            OUT_DIR / f"nafnet_comparison_{filename}.png",
            dpi=200,
        )

        plt.close()

    print(f"Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()