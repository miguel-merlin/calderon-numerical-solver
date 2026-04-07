"""P1 FEM forward solver for the conductivity equation on the unit disk."""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import element_gradients


def assemble_stiffness(nodes, elements, gamma):
    """Assemble the global stiffness matrix K(gamma).

    K_ij = sum_T gamma_T * integral_T (grad phi_i . grad phi_j) dx

    Parameters
    ----------
    nodes : (N, 2)
    elements : (M, 3) int
    gamma : (M,) conductivity per element

    Returns
    -------
    K : (N, N) sparse CSR matrix
    """
    grads, areas = element_gradients(nodes, elements)
    n_nodes = len(nodes)
    n_el = len(elements)

    # For each element, 3x3 local stiffness: S[k,i,j] = area[k] * dot(grads[k,i], grads[k,j])
    # Weighted by gamma[k]
    rows = []
    cols = []
    vals = []

    for i in range(3):
        for j in range(3):
            local_val = (
                gamma
                * areas
                * np.sum(grads[:, i, :] * grads[:, j, :], axis=1)
            )
            rows.append(elements[:, i])
            cols.append(elements[:, j])
            vals.append(local_val)

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)

    K = sp.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    return K


def solve_forward(K, boundary_nodes, f_boundary):
    """Solve K u = 0 with Dirichlet data on boundary.

    Parameters
    ----------
    K : sparse (N, N) stiffness matrix
    boundary_nodes : (N_b,) int array of boundary node indices
    f_boundary : (N_b,) Dirichlet data values

    Returns
    -------
    u : (N,) full solution vector
    """
    n = K.shape[0]
    all_nodes = np.arange(n)
    bnd_set = set(boundary_nodes)
    interior = np.array([i for i in all_nodes if i not in bnd_set])

    K_csc = K.tocsc()
    K_II = K_csc[np.ix_(interior, interior)]
    K_IB = K_csc[np.ix_(interior, boundary_nodes)]

    rhs = -K_IB @ f_boundary

    u_I = spla.spsolve(K_II.tocsc(), rhs)

    u = np.zeros(n)
    u[boundary_nodes] = f_boundary
    u[interior] = u_I
    return u


def boundary_mass_matrix(nodes, boundary_nodes):
    """Compute the lumped boundary mass matrix.

    For equally-spaced boundary nodes on the unit circle,
    this is just the arc length per node: 2*pi / N_b.

    Returns
    -------
    M_b : (N_b,) lumped mass (arc length per node)
    """
    N_b = len(boundary_nodes)
    bnd_coords = nodes[boundary_nodes]

    # Compute arc lengths between consecutive boundary nodes
    M_b = np.zeros(N_b)
    for i in range(N_b):
        i_next = (i + 1) % N_b
        i_prev = (i - 1) % N_b
        d_next = np.linalg.norm(bnd_coords[i_next] - bnd_coords[i])
        d_prev = np.linalg.norm(bnd_coords[i] - bnd_coords[i_prev])
        M_b[i] = 0.5 * (d_next + d_prev)

    return M_b


def extract_neumann(K, boundary_nodes, u, nodes=None):
    """Extract boundary flux (Neumann data) from a solution.

    Returns the strong-form normal derivative by dividing the weak
    Neumann data by the lumped boundary mass.

    g_weak = (K u) restricted to boundary nodes
    g_strong = g_weak / M_b
    """
    g_weak = (K @ u)[boundary_nodes]

    if nodes is not None:
        M_b = boundary_mass_matrix(nodes, boundary_nodes)
        return g_weak / M_b

    return g_weak


def build_dtn_matrix(nodes, elements, gamma, boundary_nodes, n_modes=None):
    """Build the Dirichlet-to-Neumann matrix in Fourier basis.

    Uses Fourier modes on the boundary as excitations.

    Parameters
    ----------
    nodes, elements, gamma : mesh and conductivity
    boundary_nodes : ordered boundary node indices
    n_modes : int or None
        Number of Fourier modes: uses modes -n_modes..n_modes.
        If None, uses N_b // 2.

    Returns
    -------
    Lambda : (2M+1, 2M+1) DtN matrix in Fourier basis
    """
    N_b = len(boundary_nodes)
    if n_modes is None:
        n_modes = N_b // 2

    bnd_coords = nodes[boundary_nodes]
    angles = np.arctan2(bnd_coords[:, 1], bnd_coords[:, 0])

    K = assemble_stiffness(nodes, elements, gamma)

    # Build Fourier basis on boundary (orthonormal w.r.t. discrete inner product)
    modes = np.arange(-n_modes, n_modes + 1)
    n_total = len(modes)

    # Fourier basis vectors: F[j, m] = exp(i * modes[m] * theta_j) / sqrt(N_b)
    F = np.exp(1j * np.outer(angles, modes)) / np.sqrt(N_b)

    # Apply each basis function as Dirichlet data, extract Neumann
    Lambda = np.zeros((n_total, n_total), dtype=complex)

    for m in range(n_total):
        # Real and imaginary parts
        f_real = F[:, m].real
        f_imag = F[:, m].imag

        u_real = solve_forward(K, boundary_nodes, f_real)
        g_real = extract_neumann(K, boundary_nodes, u_real, nodes)

        u_imag = solve_forward(K, boundary_nodes, f_imag)
        g_imag = extract_neumann(K, boundary_nodes, u_imag, nodes)

        g = g_real + 1j * g_imag

        # Project onto Fourier basis: Lambda[:, m] = F^H @ g
        Lambda[:, m] = F.conj().T @ g

    return Lambda


def build_dtn_matrix_direct(nodes, elements, gamma, boundary_nodes):
    """Build DtN matrix in the nodal basis (not Fourier).

    Lambda[i, j] = Neumann_i when Dirichlet = delta_j on boundary.

    Returns
    -------
    Lambda : (N_b, N_b) real matrix
    """
    N_b = len(boundary_nodes)
    K = assemble_stiffness(nodes, elements, gamma)

    Lambda = np.zeros((N_b, N_b))
    for j in range(N_b):
        f = np.zeros(N_b)
        f[j] = 1.0
        u = solve_forward(K, boundary_nodes, f)
        Lambda[:, j] = extract_neumann(K, boundary_nodes, u, nodes)

    return Lambda
