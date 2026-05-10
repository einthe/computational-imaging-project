from pathlib import Path
import random

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from src.data.degradation import degrade_image


class RestorationDataset(Dataset):
    def __init__(
        self,
        clean_dir,
        degraded_dir=None,
        train=False,
        noise_levels=(0.005, 0.01, 0.05, 0.1),
        kernel_size=9,
        motion_angle=0.0,
    ):
        self.clean_dir = Path(clean_dir)
        self.degraded_dir = Path(degraded_dir) if degraded_dir is not None else None
        self.train = train
        self.noise_levels = noise_levels
        self.kernel_size = kernel_size
        self.motion_angle = motion_angle

        self.clean_paths = sorted([
            p for p in self.clean_dir.glob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
        ])

        self.clean_paths = self.clean_paths[:2000]

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.clean_paths)

    def __getitem__(self, idx):
        clean_path = self.clean_paths[idx]
        clean_pil = Image.open(clean_path).convert("RGB")
        clean = self.to_tensor(clean_pil)

        if self.train:
            clean_np = clean.permute(1, 2, 0).numpy()
            noise_level = random.choice(self.noise_levels)

            degraded_np = degrade_image(
                clean_np,
                kernel_size=self.kernel_size,
                angle=self.motion_angle,
                noise_level=noise_level,
            )

            degraded = torch.from_numpy(degraded_np).permute(2, 0, 1).float()

        else:
            degraded_path = self.degraded_dir / clean_path.name
            degraded_pil = Image.open(degraded_path).convert("RGB")
            degraded = self.to_tensor(degraded_pil)

        return {
            "clean": clean,
            "degraded": degraded,
            "filename": clean_path.name,
        }