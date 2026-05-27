from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math


BASE_DIR = Path("data/experiment_images")
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "figure_grids"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_DIR = BASE_DIR / "original"

NOISE_FOLDERS = ["noise_0005", "noise_001", "noise_005", "noise_01"]

TV_WEIGHTS = [0.01, 0.05, 0.1]
TV_ITERATIONS = [5, 10, 20]

NAFNET_CHECKPOINT_NAMES = [
    "nafnet_epochs_03",
    "nafnet_epochs_06",
    "nafnet_epochs_10",
]

# IMPORTANT:
# DPS outputs use 00000.png, 00001.png, 00002.png ...
# Map them to your actual original filenames here.
DPS_NAME_MAP = {
    "00022.png": "00000.png",
    "00023.png": "00001.png",
    "00028.png": "00002.png",
    # add more if needed
}

# Use your experiment images here
EXPERIMENT_FILENAMES = [
    "00022.png",
    "00023.png",
    "00028.png",
    "00039.png",
    "00079.png",
    "00100.png",
    "00207.png",
]

CELL_IMAGE_SIZE = (220, 220)
LABEL_HEIGHT = 36
HEADER_BG = (240, 240, 240)
BG_COLOR = (255, 255, 255)
TEXT_COLOR = (0, 0, 0)
GRID_LINE = (180, 180, 180)
PADDING = 8


def get_font():
    try:
        return ImageFont.truetype("Arial.ttf", 18)
    except Exception:
        return ImageFont.load_default()


FONT = get_font()


def load_and_resize(path: Path, size=CELL_IMAGE_SIZE):
    img = Image.open(path).convert("RGB")
    return img.resize(size)


def create_labeled_cell(img: Image.Image, label: str, size=CELL_IMAGE_SIZE):
    cell_w, cell_h = size
    total_h = cell_h + LABEL_HEIGHT

    canvas = Image.new("RGB", (cell_w, total_h), BG_COLOR)
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    text_bbox = draw.textbbox((0, 0), label, font=FONT)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    text_x = (cell_w - text_w) // 2
    text_y = cell_h + (LABEL_HEIGHT - text_h) // 2
    draw.text((text_x, text_y), label, fill=TEXT_COLOR, font=FONT)

    return canvas


def create_text_header(text: str, width: int, height: int = LABEL_HEIGHT):
    img = Image.new("RGB", (width, height), HEADER_BG)
    draw = ImageDraw.Draw(img)
    text_bbox = draw.textbbox((0, 0), text, font=FONT)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    text_x = (width - text_w) // 2
    text_y = (height - text_h) // 2
    draw.text((text_x, text_y), text, fill=TEXT_COLOR, font=FONT)
    return img


def paste_grid(canvas, img, x, y):
    canvas.paste(img, (x, y))


def save_canvas(canvas: Image.Image, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved: {out_path}")


# ============================================================
# 1. TV parameter study grid
# rows = tv_weight
# cols = num_iterations
# ============================================================

def create_tv_param_grid(filename: str, noise_folder: str):
    """
    Creates one matrix per image:
        rows = tv_weight
        cols = num_iterations
    Also includes clean + degraded reference at the top.
    """
    clean_path = ORIGINAL_DIR / filename
    degraded_path = BASE_DIR / noise_folder / filename

    clean_img = create_labeled_cell(load_and_resize(clean_path), "Clean")
    degraded_img = create_labeled_cell(load_and_resize(degraded_path), f"Degraded\n{noise_folder}")

    cell_w, cell_h = clean_img.size

    header_w = cell_w
    header_h = LABEL_HEIGHT

    n_rows = len(TV_WEIGHTS)
    n_cols = len(TV_ITERATIONS)

    left_label_w = 100
    top_header_h = header_h

    grid_w = left_label_w + n_cols * cell_w
    grid_h = top_header_h + n_rows * cell_h

    ref_strip_h = cell_h + PADDING
    total_w = max(grid_w, 2 * cell_w + PADDING)
    total_h = ref_strip_h + grid_h + PADDING

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)

    # Reference strip
    paste_grid(canvas, clean_img, 0, 0)
    paste_grid(canvas, degraded_img, cell_w + PADDING, 0)

    y_offset = ref_strip_h

    # Top-left blank header
    blank_header = create_text_header("", left_label_w, top_header_h)
    paste_grid(canvas, blank_header, 0, y_offset)

    # Column headers
    for j, num_iterations in enumerate(TV_ITERATIONS):
        header = create_text_header(f"iter={num_iterations}", cell_w, top_header_h)
        x = left_label_w + j * cell_w
        paste_grid(canvas, header, x, y_offset)

    # Row headers + images
    for i, tv_weight in enumerate(TV_WEIGHTS):
        row_header = create_text_header(f"w={tv_weight}", left_label_w, cell_h)
        x = 0
        y = y_offset + top_header_h + i * cell_h
        paste_grid(canvas, row_header, x, y)

        for j, num_iterations in enumerate(TV_ITERATIONS):
            config_name = f"w_{str(tv_weight).replace('.', '_')}_it_{num_iterations}"
            img_path = (
                RESULTS_DIR
                / "tv_param_study"
                / config_name
                / noise_folder
                / filename
            )

            if img_path.exists():
                img = create_labeled_cell(
                    load_and_resize(img_path),
                    f"w={tv_weight}, it={num_iterations}"
                )
            else:
                placeholder = Image.new("RGB", CELL_IMAGE_SIZE, (220, 220, 220))
                img = create_labeled_cell(placeholder, "Missing")

            x = left_label_w + j * cell_w
            y = y_offset + top_header_h + i * cell_h
            paste_grid(canvas, img, x, y)

    out_path = OUTPUT_DIR / "tv_param_grids" / f"{filename[:-4]}_{noise_folder}_tv_param_grid.png"
    save_canvas(canvas, out_path)


# ============================================================
# 2. NAFNet epoch comparison
# rows = images
# cols = clean, degraded, checkpoints
# ============================================================

def create_nafnet_epoch_grid(noise_folder: str, filenames=None):
    """
    Creates one large image:
        rows = filenames
        cols = Clean | Degraded | epoch3 | epoch6 | epoch10
    """
    if filenames is None:
        filenames = EXPERIMENT_FILENAMES

    column_labels = ["Clean", "Degraded"] + NAFNET_CHECKPOINT_NAMES
    n_cols = len(column_labels)
    n_rows = len(filenames)

    sample_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (255, 255, 255)), "Sample")
    cell_w, cell_h = sample_img.size

    left_label_w = 110
    top_header_h = LABEL_HEIGHT

    total_w = left_label_w + n_cols * cell_w
    total_h = top_header_h + n_rows * cell_h

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)

    # top-left blank
    paste_grid(canvas, create_text_header("", left_label_w, top_header_h), 0, 0)

    # column headers
    for j, label in enumerate(column_labels):
        header = create_text_header(label, cell_w, top_header_h)
        paste_grid(canvas, header, left_label_w + j * cell_w, 0)

    for i, filename in enumerate(filenames):
        row_header = create_text_header(filename, left_label_w, cell_h)
        paste_grid(canvas, row_header, 0, top_header_h + i * cell_h)

        # Clean
        clean_path = ORIGINAL_DIR / filename
        clean_img = create_labeled_cell(load_and_resize(clean_path), "Clean")
        paste_grid(canvas, clean_img, left_label_w + 0 * cell_w, top_header_h + i * cell_h)

        # Degraded
        degraded_path = BASE_DIR / noise_folder / filename
        degraded_img = create_labeled_cell(load_and_resize(degraded_path), noise_folder)
        paste_grid(canvas, degraded_img, left_label_w + 1 * cell_w, top_header_h + i * cell_h)

        # Checkpoints
        for j, checkpoint_name in enumerate(NAFNET_CHECKPOINT_NAMES, start=2):
            img_path = (
                RESULTS_DIR
                / "nafnet_param_study"
                / checkpoint_name
                / noise_folder
                / filename
            )

            if img_path.exists():
                img = create_labeled_cell(load_and_resize(img_path), checkpoint_name)
            else:
                placeholder = Image.new("RGB", CELL_IMAGE_SIZE, (220, 220, 220))
                img = create_labeled_cell(placeholder, "Missing")

            paste_grid(canvas, img, left_label_w + j * cell_w, top_header_h + i * cell_h)

    out_path = OUTPUT_DIR / f"nafnet_epoch_grid_{noise_folder}.png"
    save_canvas(canvas, out_path)


# ============================================================
# 3. Method vs noise comparison
# rows = noise levels
# cols = Clean | Degraded | TV | NAFNet | DPS
# ============================================================

def create_method_noise_grid(filename: str):
    """
    Creates one large image for one filename:
        rows = noise levels
        cols = Clean | Degraded | TV | NAFNet | DPS
    """
    column_labels = ["Clean", "Degraded", "TV", "NAFNet", "DPS"]
    n_cols = len(column_labels)
    n_rows = len(NOISE_FOLDERS)

    sample_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (255, 255, 255)), "Sample")
    cell_w, cell_h = sample_img.size

    left_label_w = 110
    top_header_h = LABEL_HEIGHT

    total_w = left_label_w + n_cols * cell_w
    total_h = top_header_h + n_rows * cell_h

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)

    # top-left blank
    paste_grid(canvas, create_text_header("", left_label_w, top_header_h), 0, 0)

    # column headers
    for j, label in enumerate(column_labels):
        header = create_text_header(label, cell_w, top_header_h)
        paste_grid(canvas, header, left_label_w + j * cell_w, 0)

    dps_available = filename in DPS_NAME_MAP
    dps_filename = DPS_NAME_MAP.get(filename, None)

    for i, noise_folder in enumerate(NOISE_FOLDERS):
        row_header = create_text_header(noise_folder, left_label_w, cell_h)
        y = top_header_h + i * cell_h
        paste_grid(canvas, row_header, 0, y)

        # Clean
        clean_path = ORIGINAL_DIR / filename
        clean_img = create_labeled_cell(load_and_resize(clean_path), "Clean")
        paste_grid(canvas, clean_img, left_label_w + 0 * cell_w, y)

        # Degraded
        degraded_path = BASE_DIR / noise_folder / filename
        degraded_img = create_labeled_cell(load_and_resize(degraded_path), "Degraded")
        paste_grid(canvas, degraded_img, left_label_w + 1 * cell_w, y)

        # TV
        tv_path = RESULTS_DIR / "tv" / noise_folder / filename
        if tv_path.exists():
            tv_img = create_labeled_cell(load_and_resize(tv_path), "TV")
        else:
            tv_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (220, 220, 220)), "Missing")
        paste_grid(canvas, tv_img, left_label_w + 2 * cell_w, y)

        # NAFNet
        nafnet_path = RESULTS_DIR / "nafnet" / noise_folder / filename
        if nafnet_path.exists():
            nafnet_img = create_labeled_cell(load_and_resize(nafnet_path), "NAFNet")
        else:
            nafnet_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (220, 220, 220)), "Missing")
        paste_grid(canvas, nafnet_img, left_label_w + 3 * cell_w, y)

        # DPS
        if dps_available:
            dps_path = RESULTS_DIR / "dps" / noise_folder / dps_filename
            if dps_path.exists():
                dps_img = create_labeled_cell(load_and_resize(dps_path), "DPS")
            else:
                dps_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (220, 220, 220)), "Missing")
        else:
            dps_img = create_labeled_cell(Image.new("RGB", CELL_IMAGE_SIZE, (230, 230, 230)), "No DPS mapping")

        paste_grid(canvas, dps_img, left_label_w + 4 * cell_w, y)

    out_path = OUTPUT_DIR / "method_noise_grids" / f"{filename[:-4]}_method_noise_grid.png"
    save_canvas(canvas, out_path)


# ============================================================
# Convenience runners
# ============================================================

def create_all_tv_grids(noise_folder="noise_001", filenames=None):
    if filenames is None:
        filenames = EXPERIMENT_FILENAMES
    for filename in filenames:
        create_tv_param_grid(filename, noise_folder)


def create_all_method_noise_grids(filenames=None):
    if filenames is None:
        filenames = EXPERIMENT_FILENAMES
    for filename in filenames:
        create_method_noise_grid(filename)


def main():
    # --------------------------------------------------------
    # Choose what to create by uncommenting what you want
    # --------------------------------------------------------

    # 1) TV parameter study grids (one file per image)
    create_all_tv_grids(noise_folder="noise_001")

    # 2) One big NAFNet epoch grid for one noise level
    create_nafnet_epoch_grid(noise_folder="noise_001")

    # 3) Method vs noise comparison grids (one file per image)
    create_all_method_noise_grids()


if __name__ == "__main__":
    main()