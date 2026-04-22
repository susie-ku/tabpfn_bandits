import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def _unpack(v) -> tuple[np.ndarray, np.ndarray | None]:
    """Accept either a plain array or a (mean, std) tuple."""
    if isinstance(v, tuple):
        return v[0], v[1]
    return v, None


def plot_cumulative_regret(results: dict, save_path: str | None = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, v in results.items():
        mean, std = _unpack(v)
        (line,) = ax.plot(mean, label=name)
        if std is not None:
            ax.fill_between(
                range(len(mean)),
                np.maximum(mean - std, 0),
                mean + std,
                alpha=0.2,
                color=line.get_color(),
            )
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative regret")
    ax.set_title("Policy comparison for K-armed Gaussian bandit")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return fig


def plot_per_step_regret(results: dict, save_path: str | None = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    kernel = np.ones(10) / 10
    for name, v in results.items():
        mean, std = _unpack(v)
        smoothed_mean = np.convolve(np.diff(mean, prepend=0), kernel, mode="same")
        (line,) = ax.plot(smoothed_mean, label=name, alpha=0.85)
        if std is not None:
            smoothed_std = np.convolve(std, kernel, mode="same")
            ax.fill_between(
                range(len(smoothed_mean)),
                smoothed_mean - smoothed_std,
                smoothed_mean + smoothed_std,
                alpha=0.15,
                color=line.get_color(),
            )
    ax.set_xlabel("Step")
    ax.set_ylabel("Per-step regret (smoothed, w=10)")
    ax.set_title("Per-step regret comparison")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return fig


def plot_prior_sweep(
    prior_means: list[float],
    gts_points: list[tuple[float, float]],
    references: dict[str, tuple[float, float]],
    save_path: str | None = None,
):
    """
    gts_points: list of (mean_final, std_final) for GTS at each prior_mean
    references: {name: (mean_final, std_final)} — fixed baselines (TabPFN, UCB1, etc.)
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    means = np.array([p[0] for p in gts_points])
    stds  = np.array([p[1] for p in gts_points])
    ax.errorbar(prior_means, means, yerr=stds, marker="o", capsize=5,
                label="Gaussian TS (varying prior_mean)")

    true_mean_idx = np.argmin(np.abs(np.array(prior_means)))
    ax.axvline(prior_means[true_mean_idx], color="gray", linestyle=":", linewidth=1,
               label=f"prior_mean ≈ 0 (correct)")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (name, (ref_mean, ref_std)) in enumerate(references.items(), start=1):
        ax.axhline(ref_mean, linestyle="--", color=colors[i], label=name)
        ax.axhspan(ref_mean - ref_std, ref_mean + ref_std,
                   alpha=0.1, color=colors[i])

    ax.set_xlabel("prior_mean")
    ax.set_ylabel("Final cumulative regret")
    ax.set_title("GTS sensitivity to prior misspecification")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return fig


def plot_k_sweep(
    sweep: dict,
    k_values: list[int],
    save_path: str | None = None,
):
    """
    sweep: {policy_name: list of (mean_final, std_final) per K}
    k_values: list of K values tested
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, points in sweep.items():
        means = np.array([p[0] for p in points])
        stds  = np.array([p[1] for p in points])
        ax.errorbar(k_values, means, yerr=stds, marker="o", capsize=5, label=name)
    ax.set_xlabel("Number of arms K")
    ax.set_ylabel("Final cumulative regret")
    ax.set_title("Scaling with number of arms")
    ax.set_xticks(k_values)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return fig


def plot_final_regret_bar(results: dict, save_path: str | None = None):
    names = list(results.keys())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][: len(names)]

    finals, errs = [], []
    for n in names:
        mean, std = _unpack(results[n])
        finals.append(mean[-1])
        errs.append(std[-1] if std is not None else 0.0)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, finals, color=colors,
                  yerr=errs, capsize=5, error_kw={"elinewidth": 1.5})
    ax.bar_label(bars, fmt="%.2f", padding=6)
    ax.set_ylabel("Total cumulative regret")
    ax.set_title("Final cumulative regret by policy")
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return fig
