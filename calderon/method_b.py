"""Method B: Gauss-Newton with Tikhonov (and TV) regularization."""

import numpy as np
import scipy.sparse as sp

from .mesh import element_gradients, element_centroids
from .forward import assemble_stiffness, solve_forward, extract_neumann, boundary_mass_matrix


def compute_jacobian_and_dtn(nodes, elements, gamma, boundary_nodes, excitations):
    """Compute the DtN matrix and Jacobian in the excitation basis.

    The DtN is represented as an L×L matrix:
        M_ij = <g_j, f_i>_{∂Ω} = integral gamma grad(u_j) . grad(u_i) dx

    The Jacobian of vec(M) w.r.t. gamma_k:
        dM_ij/d(gamma_k) = integral_{T_k} grad(u_i) . grad(u_j) dx

    Parameters
    ----------
    nodes, elements : mesh arrays
    gamma : (N_el,) current conductivity
    boundary_nodes : (N_b,) int
    excitations : (N_b, L) Dirichlet data for L excitations

    Returns
    -------
    M : (L, L) DtN matrix in excitation basis
    J : (L*L, N_el) Jacobian matrix
    """
    N_b = len(boundary_nodes)
    L = excitations.shape[1]
    N_el = len(elements)

    grads_basis, areas = element_gradients(nodes, elements)
    K = assemble_stiffness(nodes, elements, gamma)

    # Boundary mass for computing inner products
    M_b = boundary_mass_matrix(nodes, boundary_nodes)

    # Solve forward for all excitations
    solutions = []
    for j in range(L):
        u = solve_forward(K, boundary_nodes, excitations[:, j])
        solutions.append(u)

    # Compute element-wise gradients of each solution
    sol_grads = np.zeros((L, N_el, 2))
    for ell in range(L):
        u = solutions[ell]
        for j in range(3):
            sol_grads[ell, :, 0] += u[elements[:, j]] * grads_basis[:, j, 0]
            sol_grads[ell, :, 1] += u[elements[:, j]] * grads_basis[:, j, 1]

    # Build M and J
    M = np.zeros((L, L))
    J = np.zeros((L * L, N_el))

    for i in range(L):
        for j in range(L):
            dot_prod = (
                sol_grads[i, :, 0] * sol_grads[j, :, 0]
                + sol_grads[i, :, 1] * sol_grads[j, :, 1]
            )
            # M_ij = sum_k gamma_k * area_k * dot(grad u_i, grad u_j) on T_k
            M[i, j] = np.sum(gamma * areas * dot_prod)
            # J[(i*L+j), k] = area_k * dot(grad u_i, grad u_j) on T_k
            row = i * L + j
            J[row, :] = areas * dot_prod

    return M, J


def build_excitations(boundary_nodes, nodes, L=16):
    """Build trigonometric excitation patterns.

    Parameters
    ----------
    boundary_nodes : (N_b,) int
    nodes : (N, 2)
    L : int, number of excitations

    Returns
    -------
    excitations : (N_b, L)
    """
    N_b = len(boundary_nodes)
    bnd_coords = nodes[boundary_nodes]
    angles = np.arctan2(bnd_coords[:, 1], bnd_coords[:, 0])

    excitations = np.zeros((N_b, L))
    for j in range(L):
        n = (j // 2) + 1
        if j % 2 == 0:
            excitations[:, j] = np.cos(n * angles)
        else:
            excitations[:, j] = np.sin(n * angles)

    # Normalize
    for j in range(L):
        excitations[:, j] /= np.linalg.norm(excitations[:, j]) + 1e-15

    return excitations


def compute_dtn_excitation_basis(nodes, elements, gamma, boundary_nodes, excitations):
    """Compute the DtN matrix in the excitation basis.

    M_ij = integral gamma grad(u_j) . grad(u_i) dx

    Returns
    -------
    M : (L, L) DtN matrix
    """
    M, _ = compute_jacobian_and_dtn(nodes, elements, gamma, boundary_nodes, excitations)
    return M


def gauss_newton(nodes, elements, boundary_nodes, M_meas,
                 excitations, gamma_init=None, gamma_ref=None,
                 alpha=1e-2, alpha_decay=0.7, max_iter=20, tol=1e-4,
                 use_tv=False, tv_weight=1e-3, verbose=True):
    """Gauss-Newton reconstruction with Tikhonov or TV regularization.

    Parameters
    ----------
    nodes, elements : mesh arrays
    boundary_nodes : (N_b,) int
    M_meas : (L, L) measured DtN matrix in excitation basis
    excitations : (N_b, L) Dirichlet excitation patterns
    gamma_init : (N_el,) initial guess (default: ones)
    gamma_ref : (N_el,) reference for Tikhonov (default: ones)
    alpha : float, initial regularization weight
    alpha_decay : float, multiplicative decay per iteration
    max_iter : int
    tol : float, relative update tolerance
    use_tv : bool, use TV regularization instead of Tikhonov
    tv_weight : float, TV regularization weight
    verbose : bool

    Returns
    -------
    gamma : (N_el,) reconstructed conductivity
    history : dict with cost, residual norms, etc.
    """
    N_el = len(elements)
    L = excitations.shape[1]

    if gamma_init is None:
        gamma = np.ones(N_el)
    else:
        gamma = gamma_init.copy()

    if gamma_ref is None:
        gamma_ref = np.ones(N_el)

    m_meas = M_meas.flatten()

    history = {"cost": [], "residual_norm": [], "update_norm": []}

    # Build TV difference operator if needed
    if use_tv:
        D = _build_edge_difference_matrix(nodes, elements)

    for it in range(max_iter):
        # Forward solve and Jacobian
        M_curr, J = compute_jacobian_and_dtn(
            nodes, elements, gamma, boundary_nodes, excitations
        )

        # Residual
        r = M_curr.flatten() - m_meas
        residual_norm = np.linalg.norm(r)

        # Cost
        if use_tv:
            tv_val = np.sum(np.abs(D @ gamma))
            cost = 0.5 * residual_norm**2 + tv_weight * tv_val
        else:
            cost = 0.5 * residual_norm**2 + 0.5 * alpha * np.linalg.norm(gamma - gamma_ref)**2

        history["cost"].append(cost)
        history["residual_norm"].append(residual_norm)

        if verbose:
            print(f"  GN iter {it:3d}: cost={cost:.6e}, ||r||={residual_norm:.6e}")

        # Gauss-Newton update
        JtJ = J.T @ J

        if use_tv:
            Dg = D @ gamma
            weights = 1.0 / (np.abs(Dg) + 1e-6)
            W = sp.diags(weights)
            DtWD = D.T @ W @ D
            if sp.issparse(DtWD):
                DtWD = DtWD.toarray()
            lhs = JtJ + tv_weight * DtWD
            rhs = -J.T @ r - tv_weight * DtWD @ (gamma - gamma_ref)
        else:
            lhs = JtJ + alpha * np.eye(N_el)
            rhs = -J.T @ r - alpha * (gamma - gamma_ref)

        try:
            delta_gamma = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            delta_gamma = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        # Line search with positivity constraint
        step = 1.0
        for _ in range(20):
            gamma_new = gamma + step * delta_gamma
            if np.all(gamma_new > 0.01):
                break
            step *= 0.5
        else:
            gamma_new = np.maximum(gamma + step * delta_gamma, 0.01)

        update_norm = np.linalg.norm(delta_gamma) / (np.linalg.norm(gamma) + 1e-15)
        history["update_norm"].append(update_norm)

        gamma = gamma_new

        if update_norm < tol:
            if verbose:
                print(f"  Converged at iteration {it} (relative update {update_norm:.2e})")
            break

        # Decay regularization
        if not use_tv:
            alpha *= alpha_decay

    return gamma, history


def _build_edge_difference_matrix(nodes, elements):
    """Build a sparse edge difference matrix for TV regularization."""
    from collections import defaultdict

    N_el = len(elements)
    edge_to_elements = defaultdict(list)

    for k in range(N_el):
        tri = elements[k]
        for i in range(3):
            edge = tuple(sorted([tri[i], tri[(i + 1) % 3]]))
            edge_to_elements[edge].append(k)

    rows_list = []
    cols_p = []
    cols_m = []
    for edge, elems in edge_to_elements.items():
        if len(elems) == 2:
            rows_list.append(len(rows_list))
            cols_p.append(elems[0])
            cols_m.append(elems[1])

    n_edges = len(rows_list)
    D = sp.lil_matrix((n_edges, N_el))
    for i in range(n_edges):
        D[i, cols_p[i]] = 1.0
        D[i, cols_m[i]] = -1.0

    return D.tocsr()
