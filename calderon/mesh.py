"""Mesh generation and domain utilities for the unit disk."""

import numpy as np
import meshpy.triangle as triangle


def make_unit_disk_mesh(max_area=0.002, boundary_points=128):
    """Generate an unstructured triangulation of the unit disk.

    Parameters
    ----------
    max_area : float
        Maximum triangle area (controls mesh density).
    boundary_points : int
        Number of points on the circular boundary.

    Returns
    -------
    dict with keys:
        nodes : (N, 2) array of node coordinates
        elements : (M, 3) int array of triangle vertex indices
        boundary_nodes : (N_b,) int array of ordered boundary node indices
        boundary_coords : (N_b, 2) array of boundary node coordinates
    """
    # Create boundary polygon
    angles = np.linspace(0, 2 * np.pi, boundary_points, endpoint=False)
    boundary_pts = np.column_stack([np.cos(angles), np.sin(angles)])

    facets = [(i, (i + 1) % boundary_points) for i in range(boundary_points)]

    info = triangle.MeshInfo()
    info.set_points(boundary_pts.tolist())
    info.set_facets(facets)

    mesh = triangle.build(info, max_volume=max_area, min_angle=25)

    nodes = np.array(mesh.points)
    elements = np.array(mesh.elements, dtype=int)

    # Identify boundary nodes: those on (or very near) the unit circle
    r = np.sqrt(nodes[:, 0] ** 2 + nodes[:, 1] ** 2)
    bnd_mask = np.abs(r - 1.0) < 1e-8
    bnd_idx = np.where(bnd_mask)[0]

    # Order boundary nodes by angle
    bnd_angles = np.arctan2(nodes[bnd_idx, 1], nodes[bnd_idx, 0])
    order = np.argsort(bnd_angles)
    bnd_idx = bnd_idx[order]

    return {
        "nodes": nodes,
        "elements": elements,
        "boundary_nodes": bnd_idx,
        "boundary_coords": nodes[bnd_idx],
    }


def element_areas(nodes, elements):
    """Compute area of each triangle."""
    v0 = nodes[elements[:, 0]]
    v1 = nodes[elements[:, 1]]
    v2 = nodes[elements[:, 2]]
    return 0.5 * np.abs(
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )


def element_gradients(nodes, elements):
    """Compute constant gradient matrices for P1 elements.

    Returns
    -------
    grads : (M, 3, 2) array
        grads[k, j, :] is the gradient of basis function j on element k.
    areas : (M,) array
        Area of each element.
    """
    v0 = nodes[elements[:, 0]]
    v1 = nodes[elements[:, 1]]
    v2 = nodes[elements[:, 2]]

    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )

    # Gradient of phi_j = (1/(2*area)) * [y_{j+1} - y_{j+2}, x_{j+2} - x_{j+1}]
    grads = np.zeros((len(elements), 3, 2))
    coords = np.stack([v0, v1, v2], axis=1)  # (M, 3, 2)

    for j in range(3):
        j1 = (j + 1) % 3
        j2 = (j + 2) % 3
        grads[:, j, 0] = (coords[:, j1, 1] - coords[:, j2, 1]) / (2 * areas)
        grads[:, j, 1] = (coords[:, j2, 0] - coords[:, j1, 0]) / (2 * areas)

    return grads, np.abs(areas)


def element_centroids(nodes, elements):
    """Compute centroid of each triangle."""
    return nodes[elements].mean(axis=1)


def conductivity_on_elements(gamma_func, nodes, elements):
    """Evaluate a conductivity function at element centroids.

    Parameters
    ----------
    gamma_func : callable (x, y) -> scalar or array
    nodes, elements : mesh arrays

    Returns
    -------
    gamma : (N_el,) array
    """
    centroids = element_centroids(nodes, elements)
    return np.asarray(gamma_func(centroids[:, 0], centroids[:, 1]), dtype=float)


def pixel_grid(n_pixels=64):
    """Create a regular pixel grid inside the unit disk.

    Returns
    -------
    xx, yy : (n, n) meshgrid arrays
    mask : (n, n) boolean, True inside the disk
    xf, yf : (n_inside,) flattened coordinates of interior pixels
    """
    x = np.linspace(-1, 1, n_pixels)
    y = np.linspace(-1, 1, n_pixels)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    mask = xx**2 + yy**2 <= 1.0
    return xx, yy, mask, xx[mask], yy[mask]


def interpolate_elements_to_pixels(gamma_el, nodes, elements, n_pixels=64):
    """Interpolate piecewise-constant element values to a pixel grid.

    Uses nearest-centroid assignment.
    """
    xx, yy, mask, xf, yf = pixel_grid(n_pixels)
    centroids = element_centroids(nodes, elements)

    # For each interior pixel, find the nearest centroid
    from scipy.spatial import cKDTree

    tree = cKDTree(centroids)
    _, idx = tree.query(np.column_stack([xf, yf]))

    result = np.full(xx.shape, np.nan)
    result[mask] = gamma_el[idx]
    return xx, yy, result


def interpolate_pixels_to_elements(gamma_pixels, xx, yy, mask, nodes, elements):
    """Interpolate pixel grid values to element centroids.

    Uses nearest-pixel assignment.
    """
    from scipy.spatial import cKDTree

    xf = xx[mask]
    yf = yy[mask]
    vals = gamma_pixels[mask]

    tree = cKDTree(np.column_stack([xf, yf]))
    centroids = element_centroids(nodes, elements)
    _, idx = tree.query(centroids)

    return vals[idx]
