from torch.utils.data import DataLoader

from src.data.dataset import RestorationDataset
from src.evaluation.metrics import psnr, ssim_score


def main():
    dataset = RestorationDataset(
        clean_dir="data/processed/test",
        degraded_dir="data/degraded/test/noise_001",
        train=False,
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    batch = next(iter(loader))

    clean = batch["clean"][0]
    degraded = batch["degraded"][0]

    print("Clean shape:", clean.shape)
    print("Degraded shape:", degraded.shape)
    print("Filename:", batch["filename"][0])
    print("PSNR degraded vs clean:", psnr(degraded, clean))
    print("SSIM degraded vs clean:", ssim_score(degraded, clean))


if __name__ == "__main__":
    main()