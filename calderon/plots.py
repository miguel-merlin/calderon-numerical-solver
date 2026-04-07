"""Plotting routines for the Calderón problem comparison."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def plot_reconstruction_gallery(results, phantoms_true, phantom_names, methods,
                                noise_level=0.01, save_path=None):
    """Plot 7.1: Reconstruction gallery.

    Grid of images: rows = methods, columns = phantoms.
    Top row shows true phantoms.
    """
    n_methods = len(methods)
    n_phantoms = len(phantom_names)

    fig, axes = plt.subplots(
        n_methods + 1, n_phantoms,
        figsize=(3.5 * n_phantoms, 3.5 * (n_methods + 1)),
        squeeze=False,
    )

    # Determine global color limits
    vmin = min(np.nanmin(p) for p in phantoms_true.values())
    vmax = max(np.nanmax(p) for p in phantoms_true.values())

    for r in results.values():
        if r is not None:
            vmin = min(vmin, np.nanmin(r))
            vmax = max(vmax, np.nanmax(r))

    # Use diverging colormap centered at 1
    if vmin < 1.0 < vmax:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    else:
        norm = None

    cmap = "RdBu_r"

    # Top row: true phantoms
    for j, name in enumerate(phantom_names):
        ax = axes[0, j]
        im = ax.imshow(
            phantoms_true[name], extent=[-1, 1, -1, 1], origin="lower",
            cmap=cmap, norm=norm
        )
        ax.set_title(f"True: {name}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # Method rows
    for i, method in enumerate(methods):
        for j, name in enumerate(phantom_names):
            ax = axes[i + 1, j]
            key = (method, name, noise_level)
            if key in results and results[key] is not None:
                ax.imshow(
                    results[key], extent=[-1, 1, -1, 1], origin="lower",
                    cmap=cmap, norm=norm
                )
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes)
            if j == 0:
                ax.set_ylabel(method, fontsize=10)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.colorbar(im, ax=axes, shrink=0.6, label=r"$\gamma$")
    fig.suptitle(f"Reconstruction Gallery (noise = {noise_level*100:.1f}%)", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_noise_sensitivity(metrics_table, phantom_name, metric_key,
                           methods, noise_levels, ylabel=None, save_path=None):
    """Plot 7.2: Metric vs noise level for different methods."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for method in methods:
        vals = []
        for delta in noise_levels:
            key = (method, phantom_name, delta)
            if key in metrics_table:
                vals.append(metrics_table[key].get(metric_key, np.nan))
            else:
                vals.append(np.nan)
        ax.plot(np.array(noise_levels) * 100, vals, "o-", label=method, linewidth=2)

    ax.set_xscale("log")
    ax.set_xlabel("Noise level (%)")
    ax.set_ylabel(ylabel or metric_key)
    ax.set_title(f"{metric_key} vs noise ({phantom_name})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_gn_convergence(histories, phantom_names, save_path=None):
    """Plot 7.3: GN cost functional vs iteration."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for name in phantom_names:
        if name in histories:
            costs = histories[name]["cost"]
            ax.semilogy(range(len(costs)), costs, "o-", label=name, linewidth=2)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost functional F")
    ax.set_title("Gauss-Newton convergence (1% noise)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_dbar_resolution(reconstructions_by_K, K_values, errors_by_K,
                         save_path=None):
    """Plot 7.4: D-bar resolution-regularization tradeoff."""
    n = len(K_values)
    fig, axes = plt.subplots(1, n + 1, figsize=(3.5 * (n + 1), 3.5))

    cmap = "RdBu_r"
    for i, K in enumerate(K_values):
        ax = axes[i]
        if K in reconstructions_by_K:
            ax.imshow(
                reconstructions_by_K[K], extent=[-1, 1, -1, 1],
                origin="lower", cmap=cmap
            )
        ax.set_title(f"K = {K}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # Error curve
    ax = axes[-1]
    Ks = sorted(errors_by_K.keys())
    errs = [errors_by_K[K] for K in Ks]
    ax.plot(Ks, errs, "o-", linewidth=2)
    best_K = Ks[np.argmin(errs)]
    ax.axvline(best_K, color="r", linestyle="--", alpha=0.5)
    ax.set_xlabel("K")
    ax.set_ylabel("Relative L² error")
    ax.set_title("Error vs K")
    ax.grid(True, alpha=0.3)

    fig.suptitle("D-bar: Resolution vs Regularization", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_computation_time(times, phantom_names, methods, save_path=None):
    """Plot 7.5: Computation time bar chart."""
    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(phantom_names))
    width = 0.8 / len(methods)

    for i, method in enumerate(methods):
        vals = []
        for name in phantom_names:
            key = (method, name)
            vals.append(times.get(key, 0))
        ax.bar(x + i * width, vals, width, label=method)

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(phantom_names, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Computation Time")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_contrast_scatter(contrasts_true, contrasts_rec, methods, save_path=None):
    """Plot 7.6: Contrast recovery scatter."""
    fig, ax = plt.subplots(figsize=(6, 6))

    markers = ["o", "s", "^", "D", "v"]
    for i, method in enumerate(methods):
        if method in contrasts_rec:
            ax.scatter(
                contrasts_true, contrasts_rec[method],
                marker=markers[i % len(markers)], s=80, label=method, zorder=3
            )

    lim = max(max(contrasts_true), max(max(v) for v in contrasts_rec.values() if v)) * 1.1
    ax.plot([0, lim], [0, lim], "k--", alpha=0.5, label="y = x")
    ax.set_xlabel("True contrast")
    ax.set_ylabel("Recovered contrast")
    ax.set_title("Contrast Recovery")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cross_section(gamma_true, reconstructions, methods, xx, yy, mask,
                       y_cut=0.0, save_path=None):
    """Plot 7.7: Spatial profile cross-section along y = y_cut."""
    fig, ax = plt.subplots(figsize=(9, 5))

    # Find the row closest to y_cut
    y_vals = yy[:, 0] if yy.ndim == 2 else yy
    row = np.argmin(np.abs(y_vals - y_cut))

    x_line = xx[row, :] if xx.ndim == 2 else xx
    mask_line = mask[row, :] if mask.ndim == 2 else mask

    # True
    true_line = gamma_true[row, :]
    ax.plot(x_line[mask_line], true_line[mask_line], "k-", linewidth=2.5,
            label="True", zorder=5)

    styles = [("--", "tab:blue"), ("-", "tab:orange"), ("-.", "tab:green"), (":", "tab:red")]
    for i, method in enumerate(methods):
        if method in reconstructions and reconstructions[method] is not None:
            rec_line = reconstructions[method][row, :]
            ls, color = styles[i % len(styles)]
            ax.plot(x_line[mask_line], rec_line[mask_line], ls, color=color,
                    linewidth=1.8, label=method)

    ax.set_xlabel("x")
    ax.set_ylabel(r"$\gamma(x, 0)$")
    ax.set_title(f"Cross-section at y = {y_cut}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
