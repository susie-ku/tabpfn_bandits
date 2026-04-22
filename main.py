"""
Bandit policy comparison: ε-greedy, UCB1, Gaussian TS, TabPFN-TS.

Usage:
    python main.py                    # run all policies
    python main.py --no-tabpfn        # skip TabPFN (no HF token needed)
    python main.py --steps 500        # longer horizon
    python main.py --show             # also open plots interactively

Results are saved to ./results/
"""

import argparse
import os
import sys

import numpy as np
from sklearn.utils.validation import check_random_state

from policies import (run_epsilon_greedy, run_gaussian_ts, run_ucb1, run_multi_seed,
                       run_sw_epsilon_greedy, run_exp_weight_greedy,
                       run_sw_ucb, run_tabpfn_ts_sw)
from plot import plot_cumulative_regret, plot_per_step_regret, plot_final_regret_bar, plot_k_sweep, plot_prior_sweep


def _maybe_hf_login():
    token = os.environ.get("HF_TOKEN")
    if token:
        import huggingface_hub
        huggingface_hub.login(token=token, add_to_git_credential=False)
    # if no token, TabPFN will use a cached model or raise a clear error


def parse_args():
    p = argparse.ArgumentParser(description="K-armed bandit policy comparison")
    p.add_argument("--K", type=int, default=3, help="number of arms")
    p.add_argument("--steps", type=int, default=200, help="number of steps")
    p.add_argument("--noise-std", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nonstationary", action="store_true",
                   help="run non-stationary bandit experiment (random-walk drift)")
    p.add_argument("--drift-std", type=float, default=0.02,
                   help="per-step drift std for non-stationary bandit (default: 0.02)")
    p.add_argument("--window", type=int, default=50,
                   help="sliding window size for SW algorithms (default: 50)")
    p.add_argument("--skip-main", action="store_true",
                   help="skip the main stationary experiment (useful when only running sweeps)")
    p.add_argument("--sweep-prior", action="store_true",
                   help="run GTS prior_mean sweep and compare with TabPFN/baselines")
    p.add_argument("--sweep-k", action="store_true",
                   help="run K sweep (K=2,5,10,20) and save final_regret(K) plot")
    p.add_argument("--n-seeds", type=int, default=20,
                   help="number of seeds for baseline averaging (default: 20)")
    p.add_argument("--no-tabpfn", action="store_true", help="skip TabPFN-TS")
    p.add_argument("--device", type=str, default=None,
                   help="torch device for TabPFN (default: cuda if available, else cpu)")
    p.add_argument("--show", action="store_true", help="open plots interactively")
    return p.parse_args()


def run_nonstationary_experiment(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    n_seeds: int,
    drift_std: float,
    window: int,
    device: str = "cpu",
) -> dict:
    from policies import run_tabpfn_ts_sw

    ns = dict(mus=mus, noise_std=noise_std, num_steps=num_steps, drift_std=drift_std)
    policies = {
        "ε-greedy (standard)":       (run_epsilon_greedy,    dict(eps=0.1)),
        f"SW ε-greedy (W={window})":  (run_sw_epsilon_greedy, dict(window=window, eps=0.1)),
        f"EW ε-greedy (α=0.1)":      (run_exp_weight_greedy, dict(alpha=0.1,  eps=0.1)),
        f"SW-UCB (W={window})":       (run_sw_ucb,            dict(window=window, c=1.0)),
        f"TabPFN-TS (W={window})":    (run_tabpfn_ts_sw,      dict(window=window, device=device)),
    }
    results = {}
    for name, (fn, kwargs) in policies.items():
        s = 1 if fn is run_tabpfn_ts_sw else n_seeds
        results[name] = run_multi_seed(fn, n_seeds=s, **ns, **kwargs)
        print(f"  {name}: final={results[name][0][-1]:.2f}")
    return results


def run_prior_sweep(
    prior_means: list[float],
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    n_seeds: int,
    device: str = "cpu",
) -> tuple[list, dict]:
    from policies import run_tabpfn_ts

    gts_points = []
    for pm in prior_means:
        mean_curve, std_curve = run_multi_seed(
            run_gaussian_ts, n_seeds=n_seeds,
            mus=mus, noise_std=noise_std, num_steps=num_steps,
            prior_mean=pm, prior_var=1.0,
        )
        gts_points.append((float(mean_curve[-1]), float(std_curve[-1])))
        print(f"  prior_mean={pm:+.1f}  final_regret={mean_curve[-1]:.3f}")

    references = {}
    for name, fn, kwargs in [
        ("ε-greedy",    run_epsilon_greedy, dict(eps=0.1)),
        ("UCB1",        run_ucb1,           dict(c=1.0)),
        ("TabPFN-TS",   run_tabpfn_ts,      dict(device=device, warmup_steps=5)),
    ]:
        s = 1 if fn is run_tabpfn_ts else n_seeds
        mean_curve, std_curve = run_multi_seed(
            fn, n_seeds=s,
            mus=mus, noise_std=noise_std, num_steps=num_steps,
            **kwargs,
        )
        references[name] = (float(mean_curve[-1]), float(std_curve[-1]))

    return gts_points, references


def run_k_sweep(
    k_values: list[int],
    noise_std: float,
    num_steps: int,
    n_seeds: int,
    global_seed: int,
    device: str = "cpu",
) -> dict:
    from policies import run_tabpfn_ts

    policies = {
        "ε-greedy":    (run_epsilon_greedy, dict(eps=0.1)),
        "UCB1":        (run_ucb1,           dict(c=1.0)),
        "Gaussian TS": (run_gaussian_ts,    dict(prior_mean=0.0, prior_var=1.0)),
        "TabPFN-TS":   (run_tabpfn_ts,      dict(device=device, warmup_steps=5)),
    }
    sweep = {name: [] for name in policies}

    for K in k_values:
        rng = check_random_state(global_seed)
        mus = rng.normal(loc=0.0, scale=1.0, size=K)
        print(f"  K={K}: best arm mu={mus.max():.3f}")
        for name, (fn, kwargs) in policies.items():
            s = 1 if fn is run_tabpfn_ts else n_seeds
            mean_curve, std_curve = run_multi_seed(
                fn, n_seeds=s,
                mus=mus, noise_std=noise_std, num_steps=num_steps,
                **kwargs,
            )
            sweep[name].append((float(mean_curve[-1]), float(std_curve[-1])))

    return sweep


def main():
    args = parse_args()

    rng = check_random_state(args.seed)
    mus = rng.normal(loc=0.0, scale=1.0, size=args.K)

    print(f"K={args.K}, steps={args.steps}, noise_std={args.noise_std}")
    print(f"True mu_k: {np.round(mus, 3)}")
    print(f"Best arm : {int(np.argmax(mus))}  (mu={mus.max():.3f})")
    print()

    if not args.skip_main:
        results = {}
        n = args.n_seeds

        print(f"Running ε-greedy ({n} seeds)...")
        results["ε-greedy"] = run_multi_seed(
            run_epsilon_greedy, n_seeds=n,
            mus=mus, noise_std=args.noise_std, num_steps=args.steps, eps=0.1,
        )

        print(f"Running UCB1 ({n} seeds)...")
        results["UCB1"] = run_multi_seed(
            run_ucb1, n_seeds=n,
            mus=mus, noise_std=args.noise_std, num_steps=args.steps, c=1.0,
        )

        print(f"Running Gaussian TS ({n} seeds)...")
        results["Gaussian TS"] = run_multi_seed(
            run_gaussian_ts, n_seeds=n,
            mus=mus, noise_std=args.noise_std, num_steps=args.steps,
            prior_mean=0.0, prior_var=1.0,
        )

        if not args.no_tabpfn:
            import torch
            device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Running TabPFN-TS (device={device})...")
            _maybe_hf_login()
            try:
                from policies import run_tabpfn_ts
                results["TabPFN-TS"] = run_tabpfn_ts(
                    mus=mus, noise_std=args.noise_std, num_steps=args.steps,
                    device=device, seed=2, warmup_steps=5,
                )
            except Exception as e:
                print(f"  TabPFN-TS skipped: {e}", file=sys.stderr)
        else:
            print("TabPFN-TS skipped (--no-tabpfn).")

        print()
        for plot_fn, path in [
            (plot_cumulative_regret, "results/cumulative_regret.png"),
            (plot_per_step_regret,   "results/per_step_regret.png"),
            (plot_final_regret_bar,  "results/final_regret_bar.png"),
        ]:
            plot_fn(results, save_path=path)
    else:
        print("Main experiment skipped (--skip-main).")

    if args.nonstationary:
        import torch
        ns_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        _maybe_hf_login()
        print(f"\nRunning non-stationary experiment "
              f"(drift_std={args.drift_std}, W={args.window}, {args.n_seeds} seeds)...")
        ns_results = run_nonstationary_experiment(
            mus=mus, noise_std=args.noise_std, num_steps=args.steps,
            n_seeds=args.n_seeds, drift_std=args.drift_std,
            window=args.window, device=ns_device,
        )
        plot_cumulative_regret(ns_results, save_path="results/nonstationary_regret.png")

    if args.sweep_prior:
        PRIOR_MEANS = [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0]
        print(f"\nRunning prior_mean sweep {PRIOR_MEANS} ({args.n_seeds} seeds)...")
        import torch
        prior_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        _maybe_hf_login()
        gts_points, references = run_prior_sweep(
            prior_means=PRIOR_MEANS,
            mus=mus,
            noise_std=args.noise_std,
            num_steps=args.steps,
            n_seeds=args.n_seeds,
            device=prior_device,
        )
        plot_prior_sweep(PRIOR_MEANS, gts_points, references,
                         save_path="results/prior_sweep.png")

    if args.sweep_k:
        K_VALUES = [2, 5, 10, 20, 30, 40, 50]
        print(f"\nRunning K sweep {K_VALUES} ({args.n_seeds} seeds each)...")
        import torch
        sweep_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        _maybe_hf_login()
        sweep = run_k_sweep(
            k_values=K_VALUES,
            noise_std=args.noise_std,
            num_steps=args.steps,
            n_seeds=args.n_seeds,
            global_seed=args.seed,
            device=sweep_device,
        )
        plot_k_sweep(sweep, K_VALUES, save_path="results/k_sweep.png")

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()

    print("\nDone. Plots saved to ./results/")


if __name__ == "__main__":
    main()
