from pathlib import Path
from tqdm import tqdm

from src.data.degradation import load_image, save_image, degrade_image


PROCESSED_DIR = Path("data/processed")
DEGRADED_DIR = Path("data/degraded")

SPLITS = ["val", "test"]
NOISE_LEVELS = [0.005, 0.01, 0.05, 0.1]

KERNEL_SIZE = 9
MOTION_ANGLE = 0.0
SEED = 42


def noise_folder_name(noise_level: float) -> str:
    if noise_level == 0.005:
        return "noise_0005"
    if noise_level == 0.01:
        return "noise_001"
    if noise_level == 0.05:
        return "noise_005"
    if noise_level == 0.1:
        return "noise_01"
    return f"noise_{str(noise_level).replace('.', '')}"


def main():
    for split in SPLITS:
        clean_dir = PROCESSED_DIR / split
        image_paths = sorted(clean_dir.glob("*"))

        for noise_level in NOISE_LEVELS:
            out_dir = DEGRADED_DIR / split / noise_folder_name(noise_level)

            for idx, image_path in enumerate(tqdm(image_paths, desc=f"{split} {noise_level}")):
                image = load_image(image_path)

                degraded = degrade_image(
                    image,
                    kernel_size=KERNEL_SIZE,
                    angle=MOTION_ANGLE,
                    noise_level=noise_level,
                    seed=SEED + idx,
                )

                save_image(degraded, out_dir / image_path.name)

    print("Done generating degraded validation/test sets.")


if __name__ == "__main__":
    main()