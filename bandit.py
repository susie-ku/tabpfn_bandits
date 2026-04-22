import numpy as np
from sklearn.utils.validation import check_random_state


class GaussianBandit:
    """K-armed Gaussian bandit: reward ~ N(mu_k, noise_std^2)."""

    def __init__(self, mus: np.ndarray, noise_std: float = 0.1, seed: int = 0):
        self.mus = np.asarray(mus)
        self.K = self.mus.shape[0]
        self.noise_std = noise_std
        self.rng = check_random_state(seed)

    @property
    def best_mean(self) -> float:
        return float(self.mus.max())

    def pull(self, arm: int) -> float:
        return float(self.mus[arm] + self.noise_std * self.rng.randn())


class NonStationaryBandit:
    """Random-walk bandit: mus drift by N(0, drift_std^2) after every step."""

    def __init__(self, mus: np.ndarray, noise_std: float = 0.1,
                 drift_std: float = 0.02, seed: int = 0):
        self.mus = np.array(mus, dtype=float)
        self.K = len(self.mus)
        self.noise_std = noise_std
        self.drift_std = drift_std
        self.rng = check_random_state(seed)

    @property
    def best_mean(self) -> float:
        return float(self.mus.max())

    def pull(self, arm: int) -> float:
        reward = float(self.mus[arm] + self.noise_std * self.rng.randn())
        self.mus += self.drift_std * self.rng.randn(self.K)
        return reward
