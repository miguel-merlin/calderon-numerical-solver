"""Method A: Linearized (Born approximation) reconstruction."""

import numpy as np
from scipy.linalg import svd

from .mesh import pixel_grid


def harmonic_gradients(n, x, y):
    """Compute gradients of harmonic functions on the unit disk.

    For boundary mode e^{in*theta}, the harmonic extension is
    r^|n| * e^{in*theta} = r^|n| * (cos(n*theta) + i*sin(n*theta)).

    In Cartesian coordinates with z = x + iy:
    u_n(x,y) = Re[(x + iy)^n] for n >= 0 (up to normalization)

    The gradient is:
    grad u_n = |n| * r^{|n|-2} * (x*cos(|n|*theta) + y*sin(|n|*theta),
                                    -x*sin(|n|*theta) + y*cos(|n|*theta))
    ... but it's easier to use the complex derivative.

    For mode n: f_n = r^|n| e^{in*theta}
    grad f_n (as complex) = d/dz and d/dz_bar...

    Actually let's just compute directly:
    f_n(r, theta) = r^|n| * e^{i*n*theta}
    df/dr = |n| * r^{|n|-1} * e^{i*n*theta}
    df/dtheta = i*n * r^|n| * e^{i*n*theta}

    grad in Cartesian:
    df/dx = cos(theta) * df/dr - sin(theta)/r * df/dtheta
    df/dy = sin(theta) * df/dr + cos(theta)/r * df/dtheta

    Returns
    -------
    grad_x, grad_y : complex arrays, shape of x
    """
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    abs_n = abs(n)
    if abs_n == 0:
        return np.zeros_like(x), np.zeros_like(x)

    # Avoid r=0 issues
    r_safe = np.maximum(r, 1e-15)

    eint = np.exp(1j * n * theta)
    r_pow = r_safe ** (abs_n - 1)  # r^{|n|-1}

    dfdr = abs_n * r_pow * eint
    # (1/r) * df/dtheta = i*n * r^{|n|-1} * e^{i*n*theta}  (note: already 1/r factored)
    dfdtheta_over_r = 1j * n * r_pow * eint

    grad_x = np.cos(theta) * dfdr - np.sin(theta) * dfdtheta_over_r
    grad_y = np.sin(theta) * dfdr + np.cos(theta) * dfdtheta_over_r

    return grad_x, grad_y


def build_sensitivity_matrix(M, n_pixels=64):
    """Build the sensitivity (Jacobian) matrix for the linearized problem.

    J[(m,n), p] = -integral over pixel p of (grad u_m^0 . grad u_n^0) dx

    where u_m^0 is the harmonic function with boundary data e^{im*theta}.

    Parameters
    ----------
    M : int
        Use Fourier modes -M..M.
    n_pixels : int
        Pixel grid size.

    Returns
    -------
    J : (n_pairs, n_inside) complex array
    modes : array of mode indices
    pixel_info : tuple (xx, yy, mask, xf, yf)
    """
    xx, yy, mask, xf, yf = pixel_grid(n_pixels)
    n_inside = len(xf)
    pixel_area = (2.0 / n_pixels) ** 2  # area of each pixel

    modes = np.arange(-M, M + 1)
    n_modes = len(modes)

    # Pre-compute gradients at all interior pixel centers
    grad_cache = {}
    for n in modes:
        gx, gy = harmonic_gradients(n, xf, yf)
        grad_cache[n] = (gx, gy)

    # Build J: rows indexed by (m, n) pairs, cols by pixels
    # Using upper triangle + diagonal of mode pairs for efficiency
    # Actually, the full DtN perturbation matrix has entries for all (m,n)
    n_pairs = n_modes * n_modes
    J = np.zeros((n_pairs, n_inside), dtype=complex)

    for im, m in enumerate(modes):
        gx_m, gy_m = grad_cache[m]
        for jn, n in enumerate(modes):
            gx_n, gy_n = grad_cache[n]
            row = im * n_modes + jn
            # Kernel: -grad u_m . grad u_n (conjugate for complex)
            kernel = -(gx_m * np.conj(gx_n) + gy_m * np.conj(gy_n))
            J[row, :] = kernel * pixel_area

    return J, modes, (xx, yy, mask, xf, yf)


def reconstruct_linearized(Lambda_meas, M=10, n_pixels=64, method="tsvd",
                           alpha=1e-3, tsvd_threshold=None):
    """Perform linearized (Born) reconstruction.

    Parameters
    ----------
    Lambda_meas : (2M+1, 2M+1) complex DtN matrix (in Fourier basis)
    M : int
        Fourier truncation.
    n_pixels : int
    method : "tsvd" or "tikhonov"
    alpha : float
        Tikhonov regularization parameter.
    tsvd_threshold : float or None
        Threshold for truncated SVD (relative to max singular value).

    Returns
    -------
    gamma_rec : (n_pixels, n_pixels) array with NaN outside disk
    pixel_info : tuple
    """
    # Reference DtN for gamma=1: diagonal with eigenvalue |n|
    modes_meas = np.arange(-(Lambda_meas.shape[0] // 2), Lambda_meas.shape[0] // 2 + 1)
    Lambda_1 = np.diag(np.abs(modes_meas).astype(float))

    # Truncate to M modes
    center = Lambda_meas.shape[0] // 2
    idx = slice(center - M, center + M + 1)
    L_diff = Lambda_meas[idx, idx] - Lambda_1[idx, idx] if Lambda_meas.shape[0] == Lambda_1.shape[0] else None

    if L_diff is None:
        # Recompute Lambda_1 for the right size
        modes = np.arange(-M, M + 1)
        Lambda_1 = np.diag(np.abs(modes).astype(float))
        L_diff = Lambda_meas - Lambda_1

    # Data vector
    d = L_diff.flatten()

    # Build sensitivity matrix
    J, modes, pixel_info = build_sensitivity_matrix(M, n_pixels)
    xx, yy, mask, xf, yf = pixel_info

    # Solve
    if method == "tsvd":
        U, s, Vh = svd(J, full_matrices=False)
        if tsvd_threshold is None:
            tsvd_threshold = 0.01
        cutoff = tsvd_threshold * s[0]
        keep = s > cutoff
        s_inv = np.zeros_like(s)
        s_inv[keep] = 1.0 / s[keep]
        delta_gamma = Vh.conj().T @ (s_inv * (U.conj().T @ d))
    else:  # tikhonov
        JhJ = J.conj().T @ J
        Jhd = J.conj().T @ d
        n = JhJ.shape[0]
        delta_gamma = np.linalg.solve(JhJ + alpha * np.eye(n), Jhd)

    # Take real part and form reconstruction
    delta_gamma = delta_gamma.real

    gamma_full = np.full(xx.shape, np.nan)
    gamma_full[mask] = 1.0 + delta_gamma

    # Clip to positivity
    gamma_full[mask] = np.maximum(gamma_full[mask], 0.01)

    return gamma_full, pixel_info
