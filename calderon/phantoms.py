"""Ground-truth conductivity phantoms for testing."""

import numpy as np


def single_inclusion(x, y, x0=0.0, y0=0.0, r=0.3, contrast=0.5):
    """Single circular inclusion: gamma = 1 + c * 1_{|x-x0| < r}."""
    return 1.0 + contrast * ((x - x0) ** 2 + (y - y0) ** 2 < r**2).astype(float)


def two_inclusions(x, y):
    """Two inclusions: one conductive, one resistive, non-symmetric."""
    gamma = np.ones_like(x, dtype=float)
    # Conductive blob (upper left)
    mask1 = (x + 0.35) ** 2 + (y - 0.3) ** 2 < 0.2**2
    gamma[mask1] = 2.0
    # Resistive blob (lower right)
    mask2 = (x - 0.4) ** 2 + (y + 0.25) ** 2 < 0.18**2
    gamma[mask2] = 0.5
    return gamma


def shepp_logan(x, y):
    """Shepp-Logan-style phantom with multiple elliptical inclusions."""
    gamma = np.ones_like(x, dtype=float)

    # Define ellipses: (cx, cy, a, b, angle_deg, value)
    ellipses = [
        (0.0, 0.0, 0.6, 0.4, 0, 1.5),       # large central ellipse
        (-0.2, 0.0, 0.15, 0.1, 30, 2.0),      # small left
        (0.25, 0.15, 0.1, 0.15, -20, 0.5),    # small upper right
        (0.1, -0.3, 0.12, 0.08, 45, 2.5),     # small lower
        (-0.3, 0.3, 0.08, 0.08, 0, 0.3),      # tiny upper left
    ]

    for cx, cy, a, b, angle_deg, val in ellipses:
        theta = np.radians(angle_deg)
        xr = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
        yr = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)
        mask = (xr / a) ** 2 + (yr / b) ** 2 < 1.0
        gamma[mask] = val

    return gamma


def smooth_gaussian(x, y, x0=0.2, y0=-0.1, sigma=0.25, amplitude=1.0):
    """Smooth Gaussian: gamma = 1 + A * exp(-|x-x0|^2 / sigma^2)."""
    return 1.0 + amplitude * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / sigma**2)


# Registry for easy access
PHANTOMS = {
    "single_inclusion": lambda x, y: single_inclusion(x, y, contrast=0.5),
    "single_inclusion_high": lambda x, y: single_inclusion(x, y, contrast=2.0),
    "two_inclusions": two_inclusions,
    "shepp_logan": shepp_logan,
    "smooth_gaussian": smooth_gaussian,
}

# The four main phantoms used in the comparison
PHANTOM_NAMES = [
    "single_inclusion",
    "two_inclusions",
    "shepp_logan",
    "smooth_gaussian",
]
