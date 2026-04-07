"""Comparison metrics for reconstruction quality."""

import numpy as np
from skimage.metrics import structural_similarity as ssim


def relative_l2_error(gamma_rec, gamma_true, mask):
    """Relative L2 error: ||rec - true||_2 / ||true - 1||_2.

    Parameters
    ----------
    gamma_rec, gamma_true : 2D arrays (NaN outside disk)
    mask : boolean 2D array (True inside disk)
    """
    rec = gamma_rec[mask]
    true = gamma_true[mask]
    return np.linalg.norm(rec - true) / (np.linalg.norm(true - 1.0) + 1e-15)


def compute_ssim(gamma_rec, gamma_true, mask):
    """SSIM between reconstruction and ground truth.

    Computes over the bounding box of the mask, filling NaN with 1.
    """
    rec = gamma_rec.copy()
    true = gamma_true.copy()
    rec[~mask] = 1.0
    true[~mask] = 1.0

    data_range = max(true.max() - true.min(), 1e-10)
    return ssim(true, rec, data_range=data_range, win_size=11)


def contrast_recovery(gamma_rec, gamma_true, mask):
    """Contrast recovery ratio.

    (max_rec - min_rec) / (max_true - min_true)
    """
    rec = gamma_rec[mask]
    true = gamma_true[mask]
    true_range = true.max() - true.min()
    rec_range = rec.max() - rec.min()
    if true_range < 1e-10:
        return 1.0
    return rec_range / true_range


def inclusion_localization_error(gamma_rec, gamma_true, mask, xx, yy, threshold=0.5):
    """Distance between centroids of thresholded inclusions.

    Threshold at 50% of the contrast level.
    """
    rec = gamma_rec.copy()
    true = gamma_true.copy()
    rec[~mask] = 1.0
    true[~mask] = 1.0

    # Threshold: find regions where |gamma - 1| > threshold * max|gamma - 1|
    true_dev = np.abs(true - 1.0)
    rec_dev = np.abs(rec - 1.0)

    true_thresh = true_dev > threshold * true_dev.max()
    rec_thresh = rec_dev > threshold * rec_dev.max()

    if not np.any(true_thresh) or not np.any(rec_thresh):
        return np.nan

    cx_true = np.mean(xx[true_thresh])
    cy_true = np.mean(yy[true_thresh])
    cx_rec = np.mean(xx[rec_thresh])
    cy_rec = np.mean(yy[rec_thresh])

    return np.sqrt((cx_true - cx_rec) ** 2 + (cy_true - cy_rec) ** 2)


def edge_sharpness(gamma_rec, gamma_true, mask, xx, yy):
    """Average gradient magnitude of reconstruction along true inclusion boundary.

    Uses the true inclusion boundary (|gamma_true - 1| transitions).
    """
    true = gamma_true.copy()
    true[~mask] = 1.0
    rec = gamma_rec.copy()
    rec[~mask] = 1.0

    # Compute gradient magnitude of reconstruction
    gy, gx = np.gradient(rec)
    grad_mag = np.sqrt(gx**2 + gy**2)

    # Find boundary of true inclusion (gradient of true > threshold)
    ty, tx = np.gradient(true)
    true_grad = np.sqrt(tx**2 + ty**2)
    boundary = true_grad > 0.1 * true_grad.max()

    if not np.any(boundary):
        return 0.0

    return np.mean(grad_mag[boundary])


def compute_all_metrics(gamma_rec, gamma_true, mask, xx, yy):
    """Compute all metrics for a reconstruction.

    Returns
    -------
    dict with metric names and values
    """
    return {
        "relative_l2": relative_l2_error(gamma_rec, gamma_true, mask),
        "ssim": compute_ssim(gamma_rec, gamma_true, mask),
        "contrast_recovery": contrast_recovery(gamma_rec, gamma_true, mask),
        "localization_error": inclusion_localization_error(
            gamma_rec, gamma_true, mask, xx, yy
        ),
        "edge_sharpness": edge_sharpness(gamma_rec, gamma_true, mask, xx, yy),
    }
