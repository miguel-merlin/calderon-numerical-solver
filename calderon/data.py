"""Synthetic data generation and noise model."""

import numpy as np

from .mesh import make_unit_disk_mesh, conductivity_on_elements
from .forward import build_dtn_matrix, build_dtn_matrix_direct


def generate_dtn_data(gamma_func, max_area=0.0002, boundary_points=128, n_modes=None,
                      use_fourier=True):
    """Generate the DtN matrix for a given conductivity on a fine mesh.

    Parameters
    ----------
    gamma_func : callable (x, y) -> conductivity
    max_area : float
        Fine mesh area (default 0.0002 for data generation).
    boundary_points : int
    n_modes : int or None
    use_fourier : bool
        If True, return DtN in Fourier basis; else nodal basis.

    Returns
    -------
    Lambda : DtN matrix
    mesh_info : dict with mesh data
    """
    mesh_info = make_unit_disk_mesh(max_area=max_area, boundary_points=boundary_points)
    gamma = conductivity_on_elements(
        gamma_func, mesh_info["nodes"], mesh_info["elements"]
    )

    if use_fourier:
        Lambda = build_dtn_matrix(
            mesh_info["nodes"], mesh_info["elements"], gamma,
            mesh_info["boundary_nodes"], n_modes=n_modes
        )
    else:
        Lambda = build_dtn_matrix_direct(
            mesh_info["nodes"], mesh_info["elements"], gamma,
            mesh_info["boundary_nodes"]
        )

    return Lambda, mesh_info


def add_noise(Lambda, noise_level, rng=None):
    """Add relative Gaussian noise to a DtN matrix.

    Lambda_meas = Lambda + delta * ||Lambda||_F * E / ||E||_F

    Parameters
    ----------
    Lambda : ndarray
    noise_level : float (e.g., 0.01 for 1%)
    rng : numpy random Generator or None

    Returns
    -------
    Lambda_noisy : ndarray
    """
    if rng is None:
        rng = np.random.default_rng(42)

    if np.iscomplexobj(Lambda):
        E = rng.standard_normal(Lambda.shape) + 1j * rng.standard_normal(Lambda.shape)
    else:
        E = rng.standard_normal(Lambda.shape)

    E_norm = np.linalg.norm(E, "fro")
    L_norm = np.linalg.norm(Lambda, "fro")

    return Lambda + noise_level * L_norm * E / E_norm


def generate_reference_dtn(boundary_points=128, n_modes=None, max_area=0.0002,
                           use_fourier=True):
    """Generate the DtN matrix for gamma = 1 (homogeneous).

    For the unit disk with gamma=1, the DtN in Fourier basis is diagonal
    with eigenvalue |n|.
    """
    if use_fourier and n_modes is not None:
        # Analytic: Lambda_1 in Fourier basis is diag(|n|)
        modes = np.arange(-n_modes, n_modes + 1)
        return np.diag(np.abs(modes).astype(float))

    # Otherwise compute numerically
    gamma_one = lambda x, y: np.ones_like(x)
    return generate_dtn_data(
        gamma_one, max_area=max_area, boundary_points=boundary_points,
        n_modes=n_modes, use_fourier=use_fourier
    )[0]
