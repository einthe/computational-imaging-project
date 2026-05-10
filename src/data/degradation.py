from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def motion_blur_kernel(kernel_size: int = 9, angle: float = 0.0) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    kernel /= kernel_size

    center = (kernel_size // 2, kernel_size // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation_matrix, (kernel_size, kernel_size))

    kernel /= kernel.sum()
    return kernel


def apply_motion_blur(image: np.ndarray, kernel_size: int = 9, angle: float = 0.0) -> np.ndarray:
    kernel = motion_blur_kernel(kernel_size, angle)
    return cv2.filter2D(image, -1, kernel)


def add_gaussian_noise(image: np.ndarray, noise_level: float, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_level, image.shape).astype(np.float32)
    noisy = image + noise
    return np.clip(noisy, 0.0, 1.0)


def degrade_image(
    image: np.ndarray,
    kernel_size: int = 9,
    angle: float = 0.0,
    noise_level: float = 0.01,
    seed: int | None = None,
) -> np.ndarray:
    blurred = apply_motion_blur(image, kernel_size, angle)
    degraded = add_gaussian_noise(blurred, noise_level, seed)
    return degraded


def load_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    image = np.asarray(image).astype(np.float32) / 255.0
    return image


def save_image(image: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(path)