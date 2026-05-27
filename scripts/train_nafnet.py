from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import RestorationDataset
from src.models.nafnet import NAFNetSmall
from src.evaluation.metrics import psnr, ssim_score


if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

RUN_NAME = "nafnet_epochs_06"
BATCH_SIZE = 2
EPOCHS = 6
LR = 1e-4

CHECKPOINT_DIR = Path("checkpoints/models")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def validate(model, loader):
    model.eval()

    psnr_scores = []
    ssim_scores = []

    with torch.no_grad():
        for batch in loader:
            degraded = batch["degraded"].to(DEVICE)
            clean = batch["clean"].to(DEVICE)

            pred = model(degraded)

            for i in range(pred.shape[0]):
                psnr_scores.append(psnr(pred[i].cpu(), clean[i].cpu()))
                ssim_scores.append(ssim_score(pred[i].cpu(), clean[i].cpu()))

    return sum(psnr_scores) / len(psnr_scores), sum(ssim_scores) / len(ssim_scores)


def main():
    train_dataset = RestorationDataset(
        clean_dir="data/processed/train",
        train=True,
    )

    val_dataset = RestorationDataset(
        clean_dir="data/processed/val",
        degraded_dir="data/degraded/val/noise_001",
        train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
    )

    model = NAFNetSmall().to(DEVICE)

    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_psnr = 0.0

    print(f"Using device: {DEVICE}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            degraded = batch["degraded"].to(DEVICE)
            clean = batch["clean"].to(DEVICE)

            pred = model(degraded)
            loss = loss_fn(pred, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        val_psnr, val_ssim = validate(model, val_loader)

        print(
            f"Epoch {epoch}: "
            f"loss={avg_loss:.4f}, "
            f"val_psnr={val_psnr:.2f}, "
            f"val_ssim={val_ssim:.4f}"
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), CHECKPOINT_DIR / f"{RUN_NAME}.pth")
            print("Saved best model.")

    print("Training finished.")


if __name__ == "__main__":
    main()