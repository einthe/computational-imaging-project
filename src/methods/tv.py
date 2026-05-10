import numpy as np
from skimage.restoration import denoise_tv_chambolle
from scipy.signal import convolve2d


def motion_blur_kernel(kernel_size=9):
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    kernel /= kernel_size
    return kernel


def deblur_tv(
    degraded,
    kernel_size=9,
    tv_weight=0.05,
    num_iterations=10,
):
    kernel = motion_blur_kernel(kernel_size)

    restored = degraded.copy()

    for _ in range(num_iterations):

        for c in range(3):
            blurred = convolve2d(
                restored[:, :, c],
                kernel,
                mode="same",
                boundary="symm",
            )

            residual = degraded[:, :, c] - blurred

            restored[:, :, c] += residual

        restored = denoise_tv_chambolle(
            restored,
            weight=tv_weight,
            channel_axis=2,
        )

        restored = np.clip(restored, 0.0, 1.0)

    return restored