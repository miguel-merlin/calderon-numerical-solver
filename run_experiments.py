#!/usr/bin/env python
"""Main experiment runner for the Calderón problem comparison.

Runs all three methods on all phantoms with multiple noise levels,
computes metrics, and generates all plots.
"""

import os
import time
import numpy as np

from calderon.mesh import (
    make_unit_disk_mesh, conductivity_on_elements, pixel_grid,
    interpolate_elements_to_pixels, element_centroids,
)
from calderon.forward import (
    assemble_stiffness, build_dtn_matrix, build_dtn_matrix_direct,
)
from calderon.phantoms import PHANTOMS, PHANTOM_NAMES
from calderon.data import generate_dtn_data, add_noise, generate_reference_dtn
from calderon.method_a import reconstruct_linearized
from calderon.method_b import (
    gauss_newton, build_excitations, compute_dtn_excitation_basis,
)
from calderon.method_c import reconstruct_dbar
from calderon.method_c import reconstruct_dbar
from calderon.metrics import compute_all_metrics, relative_l2_error
from calderon.plots import (
    plot_reconstruction_gallery,
    plot_noise_sensitivity,
    plot_gn_convergence,
    plot_dbar_resolution,
    plot_computation_time,
    plot_contrast_scatter,
    plot_cross_section,
)

# ── Configuration ──────────────────────────────────────────────────────
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
N_PIXELS = 64
N_BOUNDARY = 64
M_FOURIER = 10  # Fourier truncation for Method A

# Mesh parameters (avoid inverse crime)
FINE_AREA = 0.0005    # for data generation
COARSE_AREA = 0.005   # for inverse solves

NOISE_LEVELS = [0.0001, 0.001, 0.01, 0.05]  # 0.01% to 5%

# Method B
L_EXCITATIONS = 16
GN_MAX_ITER = 15
GN_ALPHA = 1e-2

# Method C
DBAR_K_MAX = 4.0
DBAR_N_K = 32  # keep small for tractability


def generate_true_phantom_images():
    """Generate true phantom images on the pixel grid."""
    xx, yy, mask, xf, yf = pixel_grid(N_PIXELS)
    phantoms_true = {}
    for name in PHANTOM_NAMES:
        gamma = np.full(xx.shape, np.nan)
        gamma[mask] = PHANTOMS[name](xf, yf)
        phantoms_true[name] = gamma
    return phantoms_true, xx, yy, mask


def run_method_a(Lambda_meas, noise_level, phantom_name):
    """Run Method A (linearized) reconstruction."""
    print(f"  Method A: {phantom_name}, noise={noise_level*100:.2f}%")
    t0 = time.time()
    gamma_rec, pixel_info = reconstruct_linearized(
        Lambda_meas, M=M_FOURIER, n_pixels=N_PIXELS,
        method="tsvd", tsvd_threshold=0.01,
    )
    elapsed = time.time() - t0
    return gamma_rec, pixel_info, elapsed


def run_method_b(phantom_name, noise_level, use_tv=False):
    """Run Method B (Gauss-Newton) reconstruction."""
    label = "B-TV" if use_tv else "B"
    print(f"  Method {label}: {phantom_name}, noise={noise_level*100:.2f}%")

    # Coarse mesh for inversion
    mesh = make_unit_disk_mesh(max_area=COARSE_AREA, boundary_points=N_BOUNDARY)
    nodes, elements, bnd = mesh["nodes"], mesh["elements"], mesh["boundary_nodes"]

    # Fine mesh for data
    gamma_func = PHANTOMS[phantom_name]
    fine_mesh = make_unit_disk_mesh(max_area=FINE_AREA, boundary_points=N_BOUNDARY)
    gamma_fine = conductivity_on_elements(gamma_func, fine_mesh["nodes"], fine_mesh["elements"])

    # Build excitations on fine mesh
    excitations_fine = build_excitations(
        fine_mesh["boundary_nodes"], fine_mesh["nodes"], L=L_EXCITATIONS
    )

    # Compute DtN in excitation basis on fine mesh
    M_meas = compute_dtn_excitation_basis(
        fine_mesh["nodes"], fine_mesh["elements"], gamma_fine,
        fine_mesh["boundary_nodes"], excitations_fine
    )

    # Add noise
    rng = np.random.default_rng(SEED)
    M_meas = add_noise(M_meas, noise_level, rng=rng)

    # Build excitations on coarse mesh (same trig patterns)
    excitations = build_excitations(bnd, nodes, L=L_EXCITATIONS)

    t0 = time.time()
    gamma_el, history = gauss_newton(
        nodes, elements, bnd, M_meas, excitations,
        alpha=GN_ALPHA, max_iter=GN_MAX_ITER, use_tv=use_tv,
        tv_weight=1e-3 if use_tv else 0, verbose=True,
    )
    elapsed = time.time() - t0

    # Interpolate to pixel grid
    xx, yy, gamma_img = interpolate_elements_to_pixels(gamma_el, nodes, elements, N_PIXELS)
    mask = ~np.isnan(gamma_img)

    return gamma_img, history, elapsed


def run_method_c(Lambda_meas_nodal, Lambda_0_nodal, boundary_coords,
                 noise_level, phantom_name):
    """Run Method C (D-bar) reconstruction."""
    print(f"  Method C: {phantom_name}, noise={noise_level*100:.2f}%")
    t0 = time.time()
    gamma_rec, pixel_info = reconstruct_dbar(
        Lambda_meas_nodal, Lambda_0_nodal, boundary_coords,
        K_max=DBAR_K_MAX, N_k=DBAR_N_K, n_pixels=N_PIXELS, verbose=True,
    )
    elapsed = time.time() - t0
    return gamma_rec, pixel_info, elapsed


def main():
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("Calderón Problem: Numerical Comparison")
    print("=" * 60)

    # ── Generate true phantoms ─────────────────────────────────────
    phantoms_true, xx, yy, mask = generate_true_phantom_images()

    # ── Storage ────────────────────────────────────────────────────
    reconstructions = {}   # (method, phantom, noise) -> 2D array
    metrics_table = {}     # (method, phantom, noise) -> dict
    times_table = {}       # (method, phantom) -> float
    gn_histories = {}      # phantom -> history dict

    methods = ["A", "B", "B-TV", "C"]

    # ── Generate reference DtN (gamma=1) ───────────────────────────
    print("\nGenerating reference DtN (gamma=1)...")
    Lambda_1_fourier = generate_reference_dtn(
        boundary_points=N_BOUNDARY, n_modes=M_FOURIER
    )

    # Nodal-basis reference for D-bar
    ref_mesh = make_unit_disk_mesh(max_area=FINE_AREA, boundary_points=N_BOUNDARY)
    gamma_one = np.ones(len(ref_mesh["elements"]))
    Lambda_0_nodal = build_dtn_matrix_direct(
        ref_mesh["nodes"], ref_mesh["elements"], gamma_one,
        ref_mesh["boundary_nodes"]
    )
    bnd_coords_ref = ref_mesh["boundary_coords"]

    # ── Run experiments ────────────────────────────────────────────
    for phantom_name in PHANTOM_NAMES:
        print(f"\n{'─'*40}")
        print(f"Phantom: {phantom_name}")
        print(f"{'─'*40}")

        gamma_func = PHANTOMS[phantom_name]

        # Generate data on fine mesh (Fourier basis for Method A)
        print("  Generating fine-mesh DtN data (Fourier)...")
        Lambda_true_fourier, fine_mesh_fourier = generate_dtn_data(
            gamma_func, max_area=FINE_AREA, boundary_points=N_BOUNDARY,
            n_modes=M_FOURIER, use_fourier=True,
        )

        # Nodal basis for D-bar
        print("  Generating fine-mesh DtN data (nodal)...")
        Lambda_true_nodal, fine_mesh_nodal = generate_dtn_data(
            gamma_func, max_area=FINE_AREA, boundary_points=N_BOUNDARY,
            use_fourier=False,
        )

        for noise_level in NOISE_LEVELS:
            print(f"\n  Noise level: {noise_level*100:.2f}%")

            # ── Method A ──────────────────────────────────────────
            Lambda_meas_fourier = add_noise(Lambda_true_fourier, noise_level, rng=rng)
            gamma_a, pix_a, t_a = run_method_a(
                Lambda_meas_fourier, noise_level, phantom_name
            )
            reconstructions[("A", phantom_name, noise_level)] = gamma_a
            times_table[("A", phantom_name)] = t_a
            m_a = compute_all_metrics(gamma_a, phantoms_true[phantom_name], mask, xx, yy)
            metrics_table[("A", phantom_name, noise_level)] = m_a
            print(f"    A: L2={m_a['relative_l2']:.4f}, SSIM={m_a['ssim']:.4f}, t={t_a:.2f}s")

            # ── Method B (Tikhonov) ───────────────────────────────
            gamma_b, hist_b, t_b = run_method_b(phantom_name, noise_level, use_tv=False)
            reconstructions[("B", phantom_name, noise_level)] = gamma_b
            times_table[("B", phantom_name)] = t_b
            m_b = compute_all_metrics(gamma_b, phantoms_true[phantom_name], mask, xx, yy)
            metrics_table[("B", phantom_name, noise_level)] = m_b
            print(f"    B: L2={m_b['relative_l2']:.4f}, SSIM={m_b['ssim']:.4f}, t={t_b:.2f}s")

            if noise_level == 0.01:
                gn_histories[phantom_name] = hist_b

            # ── Method B-TV (only for sharp phantoms) ─────────────
            if phantom_name in ["single_inclusion", "two_inclusions", "shepp_logan"]:
                gamma_btv, hist_btv, t_btv = run_method_b(
                    phantom_name, noise_level, use_tv=True
                )
                reconstructions[("B-TV", phantom_name, noise_level)] = gamma_btv
                times_table[("B-TV", phantom_name)] = t_btv
                m_btv = compute_all_metrics(
                    gamma_btv, phantoms_true[phantom_name], mask, xx, yy
                )
                metrics_table[("B-TV", phantom_name, noise_level)] = m_btv
                print(f"    B-TV: L2={m_btv['relative_l2']:.4f}, SSIM={m_btv['ssim']:.4f}, t={t_btv:.2f}s")

            # ── Method C ──────────────────────────────────────────
            Lambda_meas_nodal = add_noise(Lambda_true_nodal, noise_level, rng=rng)
            gamma_c, pix_c, t_c = run_method_c(
                Lambda_meas_nodal, Lambda_0_nodal, bnd_coords_ref,
                noise_level, phantom_name,
            )
            reconstructions[("C", phantom_name, noise_level)] = gamma_c
            times_table[("C", phantom_name)] = t_c
            m_c = compute_all_metrics(gamma_c, phantoms_true[phantom_name], mask, xx, yy)
            metrics_table[("C", phantom_name, noise_level)] = m_c
            print(f"    C: L2={m_c['relative_l2']:.4f}, SSIM={m_c['ssim']:.4f}, t={t_c:.2f}s")

    # ── Generate plots ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    # 7.1 Reconstruction gallery
    plot_reconstruction_gallery(
        reconstructions, phantoms_true, PHANTOM_NAMES, methods,
        noise_level=0.01,
        save_path=os.path.join(RESULTS_DIR, "gallery.png"),
    )
    print("  Saved gallery.png")

    # 7.2 Noise sensitivity
    plot_noise_sensitivity(
        metrics_table, "single_inclusion", "relative_l2",
        methods, NOISE_LEVELS, ylabel="Relative L² error",
        save_path=os.path.join(RESULTS_DIR, "noise_l2.png"),
    )
    plot_noise_sensitivity(
        metrics_table, "single_inclusion", "ssim",
        methods, NOISE_LEVELS, ylabel="SSIM",
        save_path=os.path.join(RESULTS_DIR, "noise_ssim.png"),
    )
    print("  Saved noise sensitivity plots")

    # 7.3 GN convergence
    plot_gn_convergence(
        gn_histories, PHANTOM_NAMES,
        save_path=os.path.join(RESULTS_DIR, "gn_convergence.png"),
    )
    print("  Saved gn_convergence.png")

    # 7.4 D-bar resolution tradeoff
    print("  Computing D-bar resolution sweep...")
    K_values = [2, 4, 6, 8, 12]
    dbar_recs = {}
    dbar_errors = {}
    gamma_func = PHANTOMS["single_inclusion"]
    Lambda_true_nodal_p1, _ = generate_dtn_data(
        gamma_func, max_area=FINE_AREA, boundary_points=N_BOUNDARY, use_fourier=False,
    )
    Lambda_meas_nodal_p1 = add_noise(Lambda_true_nodal_p1, 0.01, rng=rng)
    for K in K_values:
        gamma_dk, pix_dk = reconstruct_dbar(
            Lambda_meas_nodal_p1, Lambda_0_nodal, bnd_coords_ref,
            K_max=K, N_k=DBAR_N_K, n_pixels=N_PIXELS, verbose=False,
        )
        dbar_recs[K] = gamma_dk
        dbar_errors[K] = relative_l2_error(
            gamma_dk, phantoms_true["single_inclusion"], mask
        )

    plot_dbar_resolution(
        dbar_recs, K_values, dbar_errors,
        save_path=os.path.join(RESULTS_DIR, "dbar_resolution.png"),
    )
    print("  Saved dbar_resolution.png")

    # 7.5 Computation time
    plot_computation_time(
        times_table, PHANTOM_NAMES, methods,
        save_path=os.path.join(RESULTS_DIR, "timing.png"),
    )
    print("  Saved timing.png")

    # 7.6 Contrast recovery scatter
    print("  Computing contrast recovery sweep...")
    contrasts = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]
    contrasts_rec = {m: [] for m in ["A", "B"]}
    for c in contrasts:
        print(f"    Contrast = {c}")
        gamma_func_c = lambda x, y, c=c: 1.0 + c * (x**2 + y**2 < 0.3**2).astype(float)

        # Method A
        Lf, _ = generate_dtn_data(
            gamma_func_c, max_area=FINE_AREA, boundary_points=N_BOUNDARY,
            n_modes=M_FOURIER, use_fourier=True,
        )
        Lf_noisy = add_noise(Lf, 0.001, rng=rng)
        ga, _, _ = run_method_a(Lf_noisy, 0.001, f"contrast_{c}")
        contrasts_rec["A"].append(np.nanmax(ga) - np.nanmin(ga))

        # Method B: create data with this specific contrast
        fine = make_unit_disk_mesh(max_area=FINE_AREA, boundary_points=N_BOUNDARY)
        gamma_fine_c = conductivity_on_elements(gamma_func_c, fine["nodes"], fine["elements"])
        exc_fine_c = build_excitations(fine["boundary_nodes"], fine["nodes"], L=L_EXCITATIONS)
        M_meas_c = compute_dtn_excitation_basis(
            fine["nodes"], fine["elements"], gamma_fine_c,
            fine["boundary_nodes"], exc_fine_c
        )
        M_meas_c = add_noise(M_meas_c, 0.001, rng=rng)
        coarse = make_unit_disk_mesh(max_area=COARSE_AREA, boundary_points=N_BOUNDARY)
        exc_coarse_c = build_excitations(coarse["boundary_nodes"], coarse["nodes"], L=L_EXCITATIONS)
        gb_el, _ = gauss_newton(
            coarse["nodes"], coarse["elements"], coarse["boundary_nodes"],
            M_meas_c, exc_coarse_c, max_iter=GN_MAX_ITER, verbose=False,
        )
        _, _, gb_img = interpolate_elements_to_pixels(gb_el, coarse["nodes"], coarse["elements"], N_PIXELS)
        contrasts_rec["B"].append(np.nanmax(gb_img) - np.nanmin(gb_img))

    true_ranges = [c for c in contrasts]
    plot_contrast_scatter(
        true_ranges, contrasts_rec, ["A", "B"],
        save_path=os.path.join(RESULTS_DIR, "contrast_scatter.png"),
    )
    print("  Saved contrast_scatter.png")

    # 7.7 Cross-section
    cross_recs = {}
    for method in ["A", "B", "C"]:
        key = (method, "two_inclusions", 0.01)
        if key in reconstructions:
            cross_recs[method] = reconstructions[key]

    plot_cross_section(
        phantoms_true["two_inclusions"], cross_recs, ["A", "B", "C"],
        xx, yy, mask, y_cut=0.0,
        save_path=os.path.join(RESULTS_DIR, "cross_section.png"),
    )
    print("  Saved cross_section.png")

    # ── Save metrics ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Final metrics summary")
    print("=" * 60)
    for key, m in sorted(metrics_table.items(), key=str):
        method, phantom, noise = key
        print(f"  {method:5s} | {phantom:20s} | noise={noise*100:6.2f}% | "
              f"L2={m['relative_l2']:.4f} SSIM={m['ssim']:.4f} "
              f"CR={m['contrast_recovery']:.4f}")

    # Save as npz
    np.savez(
        os.path.join(RESULTS_DIR, "metrics.npz"),
        metrics=metrics_table,
        times=times_table,
    )
    print(f"\nResults saved to {RESULTS_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
