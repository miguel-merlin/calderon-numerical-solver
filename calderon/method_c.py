"""Method C: D-bar reconstruction (Nachman's method)."""

import numpy as np
from scipy.linalg import solve as dense_solve
from scipy.special import hankel1


def faddeev_greens_function(z, k, tol=1e-10):
    """Evaluate the Faddeev Green's function g_k(z).

    g_k(z) = e^{ikz} G_k(z)

    where G_k is the Faddeev Green's function for the Laplacian.

    For the 2D case:
    g_k(z) = (1/(2*pi)) * integral e^{i*z*zeta} / (zeta*(zeta + k_bar)) d^2 zeta

    We use the representation:
    g_k(z) = -(1/(2*pi)) * integral_0^{2*pi} exp(i*|z|*(cos(t)*Re(k_perp) + sin(t)*Im(k_perp)))
              / (2*i*k_bar) * ... dt

    For numerical stability, we use the series/asymptotic approach.

    Parameters
    ----------
    z : complex, spatial point
    k : complex, spectral parameter

    Returns
    -------
    gk : complex
    """
    # Use the integral representation with trapezoidal rule
    # g_k(z) = 1/(4*pi^2) * PV integral e^{iz*xi} / (xi_1 + i*xi_2)(xi_1 + i*xi_2 + 2*k_bar) d^2 xi
    # where we identified xi = (xi_1, xi_2) with xi_1 + i*xi_2

    # For practical computation, use the formula:
    # g_k(z) = e^{ikz} * (1/(2*pi)) * integral_0^{2*pi}
    #          exp(-|z|*(Im(k)*cos(t) - Re(k)*sin(t) + |k|))
    #          / (exp(it) * 2*|k|) dt  ... (simplified)

    # Actually, the standard numerical approach uses:
    # G_k(z) = -1/(4*pi) * integral_0^{2*pi} exp(i*Re(z*k*(e^{it}-1)) - Im(z*k*(e^{it}-1)))
    #          * 1/(... ) dt

    # Let's use a more tractable form. The Faddeev Green's function satisfies:
    # (Delta + 4*pi*i*k*d/dz_bar) g_k = delta
    # and g_k(z) -> 0 as |z| -> infinity.

    # Practical formula (Siltanen-Mueller-Isaacson):
    # g_k(z) = exp(ikz) * h_k(z)
    # where h_k(z) = (1/(2*pi)) * integral_0^{2*pi}
    #                exp(i*|k|*|z|*cos(phi - arg(z)) * (exp(i*alpha) - 1)) / (4*pi*i*k_bar) ...

    # For the implementation, we'll compute g_k on a grid using FFT
    pass


def compute_gk_grid(k, N=128, R=5.0):
    """Compute the Faddeev Green's function on a spatial grid using FFT.

    Uses the Fourier representation:
    g_k(z) = F^{-1}[ 1 / ((xi_1 + i*xi_2)(xi_1 + i*xi_2 + 2*k_bar)) ](z) / (2*pi)

    but with the singularity at xi = 0 and xi = -2*k_bar removed.

    Parameters
    ----------
    k : complex, spectral parameter
    N : int, grid size
    R : float, spatial extent [-R, R]^2

    Returns
    -------
    gk : (N, N) complex array
    """
    # Set up frequency grid
    dk = 2 * np.pi / (2 * R)
    xi = np.fft.fftfreq(N, d=1.0 / N) * dk
    xi1, xi2 = np.meshgrid(xi, xi)
    zeta = xi1 + 1j * xi2

    kbar = np.conj(k)

    # Regularized kernel in Fourier space
    denom = zeta * (zeta + 2 * kbar)
    # Regularize near singularities
    eps = 1e-8 * (dk ** 2)
    denom_reg = np.where(np.abs(denom) > eps, denom, eps)

    kernel_hat = 1.0 / denom_reg
    # Zero out the singularities
    kernel_hat[np.abs(denom) < eps] = 0.0

    # Inverse FFT to get g_k in spatial domain
    gk = np.fft.ifft2(kernel_hat) * (dk ** 2) / (4 * np.pi ** 2)

    return gk


def boundary_single_layer(k, boundary_coords):
    """Compute the single-layer operator S_k on the boundary.

    S_k[phi](x) = integral_{partial Omega} G_k(x - y) * phi(y) ds(y)

    For simplicity, we approximate using the free-space Faddeev Green's function
    evaluated at pairwise boundary distances.

    Parameters
    ----------
    k : complex
    boundary_coords : (N_b, 2) array

    Returns
    -------
    S : (N_b, N_b) complex matrix
    """
    N_b = len(boundary_coords)
    z = boundary_coords[:, 0] + 1j * boundary_coords[:, 1]

    # Arc length element (for uniform boundary discretization on unit circle)
    ds = 2 * np.pi / N_b

    S = np.zeros((N_b, N_b), dtype=complex)

    for i in range(N_b):
        for j in range(N_b):
            if i == j:
                # Self-interaction: regularized
                S[i, j] = _gk_scalar(1e-10, k) * ds
            else:
                dz = z[i] - z[j]
                S[i, j] = _gk_scalar(dz, k) * ds

    return S


def _gk_scalar(z, k):
    """Evaluate g_k at a single point using numerical integration.

    g_k(z) = e^{ikz} / (4*pi) * integral_0^{2*pi}
             exp(i*|k|*|z|*cos(t - arg(z) - arg(k)) * (... ))  dt

    Uses the exponential form:
    g_k(z) = (1/(4*pi)) * integral_0^{2*pi}
             exp(i*(kz*e^{-it} + k_bar*z_bar*e^{it})/2) / (i*k_bar*e^{it}) dt

    Simplified using polar coordinates.
    """
    if isinstance(z, (int, float)):
        z = complex(z, 0)
    if abs(z) < 1e-12:
        # Return asymptotic value
        return -1.0 / (2 * np.pi) * (np.log(abs(k) + 1e-15) + 0.5)

    kbar = np.conj(k)
    zbar = np.conj(z)

    # Trapezoidal rule for the integral
    N_quad = 128
    t = np.linspace(0, 2 * np.pi, N_quad, endpoint=False)
    dt = 2 * np.pi / N_quad

    eit = np.exp(1j * t)
    integrand = np.exp(1j * (k * z * np.conj(eit) + kbar * zbar * eit) / 2)

    # Regularize: avoid division by zero
    denom = 1j * kbar * eit
    safe = np.abs(denom) > 1e-14
    result = np.zeros(N_quad, dtype=complex)
    result[safe] = integrand[safe] / denom[safe]

    return np.sum(result) * dt / (4 * np.pi)


def solve_cgo_boundary(k, Lambda_q, Lambda_0, boundary_coords):
    """Solve for CGO solution traces on the boundary.

    (I + S_k (Lambda_q - Lambda_0)) psi|_{dOmega} = e^{ikz}|_{dOmega}

    Parameters
    ----------
    k : complex, spectral parameter
    Lambda_q : (N_b, N_b) DtN matrix for potential q
    Lambda_0 : (N_b, N_b) DtN matrix for q = 0
    boundary_coords : (N_b, 2)

    Returns
    -------
    psi_bnd : (N_b,) complex, CGO solution on boundary
    """
    N_b = len(boundary_coords)
    z = boundary_coords[:, 0] + 1j * boundary_coords[:, 1]

    # Right-hand side: e^{ikz}
    rhs = np.exp(1j * k * z)

    # Single-layer operator
    S = boundary_single_layer(k, boundary_coords)

    # System: (I + S @ (Lambda_q - Lambda_0)) @ psi = rhs
    dLambda = Lambda_q - Lambda_0
    A = np.eye(N_b) + S @ dLambda

    psi_bnd = dense_solve(A, rhs)
    return psi_bnd


def compute_scattering_transform(k, psi_bnd, Lambda_q, Lambda_0, boundary_coords):
    """Compute the scattering transform t(k).

    t(k) = integral_{dOmega} e^{-i*kbar*zbar} * (Lambda_q - Lambda_0) * psi(., k) ds

    Parameters
    ----------
    k : complex
    psi_bnd : (N_b,) CGO boundary trace
    Lambda_q, Lambda_0 : (N_b, N_b) DtN matrices
    boundary_coords : (N_b, 2)

    Returns
    -------
    t_k : complex
    """
    N_b = len(boundary_coords)
    z = boundary_coords[:, 0] + 1j * boundary_coords[:, 1]
    kbar = np.conj(k)
    ds = 2 * np.pi / N_b

    dLambda_psi = (Lambda_q - Lambda_0) @ psi_bnd
    integrand = np.exp(-1j * kbar * np.conj(z)) * dLambda_psi

    return np.sum(integrand) * ds


def compute_scattering_data(Lambda_q, Lambda_0, boundary_coords, K_max=5.0,
                            N_k=64, verbose=True):
    """Compute the scattering transform on a k-grid.

    Parameters
    ----------
    Lambda_q : (N_b, N_b) DtN for the potential
    Lambda_0 : (N_b, N_b) DtN for zero potential
    boundary_coords : (N_b, 2)
    K_max : float, truncation radius in k-space
    N_k : int, grid size in each direction

    Returns
    -------
    t_grid : (N_k, N_k) complex, scattering transform values
    k1_arr, k2_arr : 1D arrays defining the k-grid
    """
    k1_arr = np.linspace(-K_max, K_max, N_k)
    k2_arr = np.linspace(-K_max, K_max, N_k)

    t_grid = np.zeros((N_k, N_k), dtype=complex)

    total = N_k * N_k
    for i, k1 in enumerate(k1_arr):
        for j, k2 in enumerate(k2_arr):
            k = k1 + 1j * k2

            if abs(k) < 1e-10:
                t_grid[i, j] = 0.0
                continue

            psi_bnd = solve_cgo_boundary(k, Lambda_q, Lambda_0, boundary_coords)
            t_grid[i, j] = compute_scattering_transform(
                k, psi_bnd, Lambda_q, Lambda_0, boundary_coords
            )

        if verbose and (i + 1) % max(1, N_k // 10) == 0:
            print(f"  Scattering transform: {i+1}/{N_k} rows done")

    return t_grid, k1_arr, k2_arr


def solve_dbar_equation(t_grid, k1_arr, k2_arr, z, max_iter=20, tol=1e-6):
    """Solve the D-bar equation at a single spatial point z.

    dbar_k mu(z, k) = (1/(4*pi*kbar)) * t(k) * exp(i*(kz + kbar*zbar)) * conj(mu(z, k))

    Solved as a fixed-point (Neumann series) iteration.

    Parameters
    ----------
    t_grid : (N_k, N_k) scattering data
    k1_arr, k2_arr : k-grid arrays
    z : complex, spatial point
    max_iter : int
    tol : float

    Returns
    -------
    mu_0 : complex, value of mu at k=0
    """
    N_k = len(k1_arr)
    dk = k1_arr[1] - k1_arr[0] if N_k > 1 else 1.0

    k1_2d, k2_2d = np.meshgrid(k1_arr, k2_arr, indexing="ij")
    k_grid = k1_2d + 1j * k2_2d
    kbar_grid = np.conj(k_grid)
    zbar = np.conj(z)

    # Exponential factor
    exp_factor = np.exp(1j * (k_grid * z + kbar_grid * zbar))

    # Weight: t(k) * exp(...) / (4*pi*kbar)
    safe_kbar = np.where(np.abs(kbar_grid) > 1e-12, kbar_grid, 1e-12)
    weight = t_grid * exp_factor / (4 * np.pi * safe_kbar)

    # dbar^{-1} operator via FFT: convolution with 1/(pi*k)
    # In Fourier space, dbar^{-1} corresponds to multiplication by 1/(i*pi*xi)
    # We implement via FFT of the convolution kernel

    # Set up the 1/(pi*k) kernel on the same grid
    inv_k = np.zeros_like(k_grid, dtype=complex)
    mask = np.abs(k_grid) > 1e-12
    inv_k[mask] = 1.0 / (np.pi * k_grid[mask])

    # Fixed-point iteration: mu = 1 + dbar^{-1}[weight * conj(mu)]
    mu = np.ones((N_k, N_k), dtype=complex)

    for iteration in range(max_iter):
        mu_old = mu.copy()

        # Source term
        source = weight * np.conj(mu)

        # Apply dbar^{-1} via FFT convolution
        source_hat = np.fft.fft2(source)
        kernel_hat = np.fft.fft2(inv_k)
        conv_hat = source_hat * kernel_hat
        correction = np.fft.ifft2(conv_hat) * dk**2

        mu = 1.0 + correction

        # Check convergence
        diff = np.linalg.norm(mu - mu_old) / (np.linalg.norm(mu) + 1e-15)
        if diff < tol:
            break

    # Extract mu at k=0 (center of grid)
    i0 = np.argmin(np.abs(k1_arr))
    j0 = np.argmin(np.abs(k2_arr))

    return mu[i0, j0]


def reconstruct_dbar(Lambda_q, Lambda_0, boundary_coords, K_max=5.0,
                     N_k=64, n_pixels=64, verbose=True):
    """Full D-bar reconstruction pipeline.

    Parameters
    ----------
    Lambda_q : (N_b, N_b) DtN matrix for the unknown conductivity
    Lambda_0 : (N_b, N_b) reference DtN (gamma=1)
    boundary_coords : (N_b, 2) boundary node coordinates
    K_max : float, spectral cutoff (regularization)
    N_k : int, k-grid size
    n_pixels : int, reconstruction grid size
    verbose : bool

    Returns
    -------
    gamma_rec : (n_pixels, n_pixels) reconstructed conductivity (NaN outside disk)
    pixel_info : tuple (xx, yy, mask, xf, yf)
    """
    from .mesh import pixel_grid

    # Step 1: Compute scattering data
    if verbose:
        print("D-bar: Computing scattering transform...")
    t_grid, k1_arr, k2_arr = compute_scattering_data(
        Lambda_q, Lambda_0, boundary_coords, K_max=K_max, N_k=N_k, verbose=verbose
    )

    # Step 2: Solve D-bar at each pixel
    xx, yy, mask, xf, yf = pixel_grid(n_pixels)
    n_inside = len(xf)

    if verbose:
        print(f"D-bar: Solving D-bar equation at {n_inside} pixels...")

    mu_values = np.zeros(n_inside, dtype=complex)
    for p in range(n_inside):
        z = xf[p] + 1j * yf[p]
        mu_values[p] = solve_dbar_equation(t_grid, k1_arr, k2_arr, z)

        if verbose and (p + 1) % max(1, n_inside // 10) == 0:
            print(f"  D-bar solve: {p+1}/{n_inside} pixels done")

    # Step 3: Extract conductivity
    gamma_values = np.abs(mu_values) ** 2

    gamma_rec = np.full(xx.shape, np.nan)
    gamma_rec[mask] = gamma_values

    # Clip to positivity
    gamma_rec[mask] = np.maximum(gamma_rec[mask], 0.01)

    return gamma_rec, (xx, yy, mask, xf, yf)
