import torch
from skimage.metrics import structural_similarity as ssim


def psnr(pred, target, max_value=1.0):
    mse = torch.mean((pred - target) ** 2)

    if mse == 0:
        return float("inf")

    return 20 * torch.log10(torch.tensor(max_value) / torch.sqrt(mse)).item()


def ssim_score(pred, target):
    pred_np = pred.detach().cpu().permute(1, 2, 0).numpy()
    target_np = target.detach().cpu().permute(1, 2, 0).numpy()

    return ssim(
        target_np,
        pred_np,
        data_range=1.0,
        channel_axis=2,
    )