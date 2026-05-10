from pathlib import Path
import random
import shutil
from PIL import Image
from tqdm import tqdm

RAW_DIR = Path("data/raw/ffhq256")
OUT_DIR = Path("data/processed")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

IMAGE_SIZE = (256, 256)
SEED = 42


def is_image(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]


def prepare_split_dirs():
    for split in ["train", "val", "test"]:
        split_dir = OUT_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)


def process_and_save(src_path: Path, dst_path: Path):
    image = Image.open(src_path).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.BICUBIC)
    image.save(dst_path)


def main():
    random.seed(SEED)
    prepare_split_dirs()

    image_paths = [p for p in RAW_DIR.rglob("*") if is_image(p)]
    random.shuffle(image_paths)

    n_total = len(image_paths)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    splits = {
        "train": image_paths[:n_train],
        "val": image_paths[n_train:n_train + n_val],
        "test": image_paths[n_train + n_val:],
    }

    for split, paths in splits.items():
        split_dir = OUT_DIR / split

        for src_path in tqdm(paths, desc=f"Processing {split}"):
            dst_path = split_dir / src_path.name
            process_and_save(src_path, dst_path)

    print("Done.")
    print(f"Total images: {n_total}")
    print(f"Train: {len(splits['train'])}")
    print(f"Val: {len(splits['val'])}")
    print(f"Test: {len(splits['test'])}")


if __name__ == "__main__":
    main()