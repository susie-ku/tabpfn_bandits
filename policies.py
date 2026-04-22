import numpy as np
import torch
from sklearn.utils.validation import check_random_state

from collections import deque

from bandit import GaussianBandit, NonStationaryBandit


def _make_bandit(mus, noise_std, drift_std, seed):
    if drift_std > 0:
        return NonStationaryBandit(mus, noise_std=noise_std, drift_std=drift_std, seed=seed)
    return GaussianBandit(mus, noise_std=noise_std, seed=seed)


def run_epsilon_greedy(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    eps: float = 0.1,
    drift_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    rng = check_random_state(seed)
    bandit = _make_bandit(mus, noise_std, drift_std, seed)
    K = bandit.K

    counts = np.zeros(K, dtype=int)
    means = np.zeros(K, dtype=float)
    regrets = np.zeros(num_steps, dtype=float)

    for t in range(num_steps):
        eps_t = eps / np.sqrt(t + 1)
        if (counts == 0).any():
            arm = int(np.where(counts == 0)[0][0])
        elif rng.rand() < eps_t:
            arm = rng.randint(0, K)
        else:
            arm = int(np.argmax(means))

        best_t, mu_arm_t = bandit.best_mean, float(bandit.mus[arm])
        reward = bandit.pull(arm)
        counts[arm] += 1
        means[arm] += (reward - means[arm]) / counts[arm]
        regrets[t] = best_t - mu_arm_t

    return np.cumsum(regrets)


def run_ucb1(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    c: float = 1.0,
    seed: int = 1,
) -> np.ndarray:
    rng = check_random_state(seed)
    bandit = GaussianBandit(mus, noise_std=noise_std, seed=seed)
    K = bandit.K

    counts = np.zeros(K, dtype=int)
    means = np.zeros(K, dtype=float)
    regrets = np.zeros(num_steps, dtype=float)

    for t in range(num_steps):
        if t < K:
            arm = t
        else:
            ucb = means + c * noise_std * np.sqrt(2.0 * np.log(t + 1) / counts)
            arm = int(np.argmax(ucb))

        reward = bandit.pull(arm)
        counts[arm] += 1
        means[arm] += (reward - means[arm]) / counts[arm]
        regrets[t] = bandit.best_mean - bandit.mus[arm]

    return np.cumsum(regrets)


def run_gaussian_ts(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    prior_mean: float = 0.0,
    prior_var: float = 1.0,
    seed: int = 3,
) -> np.ndarray:
    """
    Gaussian Thompson Sampling with conjugate Normal-Normal model.
    Posterior: mu | D ~ N(mu_post, var_post)
    """
    rng = check_random_state(seed)
    bandit = GaussianBandit(mus, noise_std=noise_std, seed=seed)
    K = bandit.K

    counts = np.zeros(K, dtype=int)
    sums = np.zeros(K, dtype=float)
    regrets = np.zeros(num_steps, dtype=float)

    for t in range(num_steps):
        samples = np.zeros(K)
        for k in range(K):
            n = counts[k]
            if n == 0:
                var_post, mu_post = prior_var, prior_mean
            else:
                var_post = 1 / (1 / prior_var + n / noise_std**2)
                mu_post = var_post * (
                    prior_mean / prior_var + n * (sums[k] / n) / noise_std**2
                )
            samples[k] = rng.normal(mu_post, np.sqrt(var_post))

        arm = int(np.argmax(samples))
        reward = bandit.pull(arm)
        counts[arm] += 1
        sums[arm] += reward
        regrets[t] = bandit.best_mean - bandit.mus[arm]

    return np.cumsum(regrets)


class _TabPFNBanditRegressor:
    def __init__(self, num_arms: int, device: str = "auto", random_state: int = 0):
        from tabpfn import TabPFNRegressor

        self.num_arms = num_arms
        self.rng = check_random_state(random_state)
        self.model = TabPFNRegressor(device=device)
        self.X_hist: list = []
        self.y_hist: list = []

    def _feature(self, arm: int) -> np.ndarray:
        return np.eye(self.num_arms)[arm]

    def add_observation(self, arm: int, reward: float):
        self.X_hist.append(self._feature(arm))
        self.y_hist.append(float(reward))

    def _fit(self, min_points: int = 5) -> bool:
        if len(self.X_hist) < min_points:
            return False
        X = np.stack(self.X_hist)
        y = np.array(self.y_hist)
        self.model.fit(X, y)
        return True

    def choose_arm_ts(self) -> int:
        if not self._fit(min_points=5):
            return self.rng.randint(0, self.num_arms)

        X_query = np.eye(self.num_arms)
        out = self.model.predict(X_query, output_type="full")
        criterion = out["criterion"]
        logits = out["logits"]

        u = float(self.rng.rand())
        with torch.no_grad():
            samples = criterion.icdf(logits, u).detach().cpu().numpy().reshape(-1)

        return int(np.argmax(samples))


def run_sw_epsilon_greedy(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    drift_std: float = 0.02,
    window: int = 50,
    eps: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """ε-greedy with sliding window of size W — tracks non-stationarity."""
    rng = check_random_state(seed)
    bandit = _make_bandit(mus, noise_std, drift_std, seed)
    K = bandit.K
    history = deque(maxlen=window)
    regrets = np.zeros(num_steps)

    for t in range(num_steps):
        counts = np.zeros(K, dtype=int)
        sums = np.zeros(K)
        for a, r in history:
            counts[a] += 1
            sums[a] += r
        means = np.where(counts > 0, sums / counts, np.inf)

        if (counts == 0).any():
            arm = int(np.where(counts == 0)[0][0])
        elif rng.rand() < eps:
            arm = rng.randint(0, K)
        else:
            arm = int(np.argmax(means))

        best_t, mu_arm_t = bandit.best_mean, float(bandit.mus[arm])
        reward = bandit.pull(arm)
        history.append((arm, reward))
        regrets[t] = best_t - mu_arm_t

    return np.cumsum(regrets)


def run_exp_weight_greedy(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    drift_std: float = 0.02,
    alpha: float = 0.1,
    eps: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """ε-greedy with exponentially weighted mean: Q[k] = (1-α)Q[k] + α·r."""
    rng = check_random_state(seed)
    bandit = _make_bandit(mus, noise_std, drift_std, seed)
    K = bandit.K
    Q = np.zeros(K)
    initialized = np.zeros(K, dtype=bool)
    regrets = np.zeros(num_steps)

    for t in range(num_steps):
        if not initialized.all():
            arm = int(np.where(~initialized)[0][0])
        elif rng.rand() < eps:
            arm = rng.randint(0, K)
        else:
            arm = int(np.argmax(Q))

        best_t, mu_arm_t = bandit.best_mean, float(bandit.mus[arm])
        reward = bandit.pull(arm)
        Q[arm] = reward if not initialized[arm] else (1 - alpha) * Q[arm] + alpha * reward
        initialized[arm] = True
        regrets[t] = best_t - mu_arm_t

    return np.cumsum(regrets)


def run_sw_ucb(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    drift_std: float = 0.02,
    window: int = 50,
    c: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """UCB1 with sliding window — counts and means computed over last W steps."""
    rng = check_random_state(seed)
    bandit = _make_bandit(mus, noise_std, drift_std, seed)
    K = bandit.K
    history = deque(maxlen=window)
    regrets = np.zeros(num_steps)

    for t in range(num_steps):
        counts = np.zeros(K, dtype=int)
        sums = np.zeros(K)
        for a, r in history:
            counts[a] += 1
            sums[a] += r

        if (counts == 0).any():
            arm = int(np.where(counts == 0)[0][0])
        else:
            means = sums / counts
            n_win = len(history)
            ucb = means + c * noise_std * np.sqrt(2 * np.log(n_win) / counts)
            arm = int(np.argmax(ucb))

        best_t, mu_arm_t = bandit.best_mean, float(bandit.mus[arm])
        reward = bandit.pull(arm)
        history.append((arm, reward))
        regrets[t] = best_t - mu_arm_t

    return np.cumsum(regrets)


def run_tabpfn_ts_sw(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    drift_std: float = 0.02,
    window: int = 50,
    device: str = "cpu",
    seed: int = 0,
    warmup_steps: int = 5,
) -> np.ndarray:
    """TabPFN-TS with sliding window history for non-stationary bandits."""
    rng = check_random_state(seed)
    bandit = _make_bandit(mus, noise_std, drift_std, seed)
    K = bandit.K

    pfn = _TabPFNBanditRegressor(num_arms=K, device=device, random_state=seed)
    regrets = np.zeros(num_steps)

    for t in range(num_steps):
        # keep only last `window` observations
        if len(pfn.X_hist) > window:
            pfn.X_hist = pfn.X_hist[-window:]
            pfn.y_hist = pfn.y_hist[-window:]

        arm = rng.randint(0, K) if t < warmup_steps else pfn.choose_arm_ts()

        best_t, mu_arm_t = bandit.best_mean, float(bandit.mus[arm])
        reward = bandit.pull(arm)
        pfn.add_observation(arm, reward)
        regrets[t] = best_t - mu_arm_t

    return np.cumsum(regrets)


def run_multi_seed(
    policy_fn,
    n_seeds: int = 20,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Run policy_fn n_seeds times (seed=0..n_seeds-1), return (mean, std) curves."""
    curves = np.stack([policy_fn(**{**kwargs, "seed": s}) for s in range(n_seeds)])
    return curves.mean(axis=0), curves.std(axis=0)


def run_tabpfn_ts(
    mus: np.ndarray,
    noise_std: float,
    num_steps: int,
    device: str = "auto",
    seed: int = 2,
    warmup_steps: int = 5,
) -> np.ndarray:
    rng = check_random_state(seed)
    bandit = GaussianBandit(mus, noise_std=noise_std, seed=seed)
    K = bandit.K

    pfn = _TabPFNBanditRegressor(num_arms=K, device=device, random_state=seed)
    regrets = np.zeros(num_steps, dtype=float)

    for t in range(num_steps):
        arm = rng.randint(0, K) if t < warmup_steps else pfn.choose_arm_ts()
        reward = bandit.pull(arm)
        pfn.add_observation(arm, reward)
        regrets[t] = bandit.best_mean - bandit.mus[arm]

        if (t + 1) % 20 == 0:
            print(f"  [TabPFN-TS] step {t+1}/{num_steps}")

    return np.cumsum(regrets)
