"""Calibration metrics and post-hoc recalibration methods (numpy/scipy/sklearn only)."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def reliability(y, p, n_bins=10):
    """Equal-width bins; returns rows (mean_pred, frac_pos, count)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum())) for b in range(n_bins) if (idx == b).any()]


def ece(y, p, n_bins=10):
    rows = reliability(y, p, n_bins)
    n = sum(r[2] for r in rows)
    return float(sum(abs(mp - fp) * c for mp, fp, c in rows) / n)


class Identity:
    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, float)


class Platt:
    """Logistic regression on the logit of the score."""

    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(p)


class Temperature:
    """Single temperature on the logit, fitted by negative log-likelihood."""

    def fit(self, p, y):
        z, y = logit(p), np.asarray(y)

        def nll(t):
            q = _clip(sigmoid(z / t))
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        self.t = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
        return self

    def predict(self, p):
        return sigmoid(logit(p) / self.t)


METHODS = {"none": Identity, "platt": Platt, "isotonic": Isotonic, "temperature": Temperature}


def net_benefit(y, p, threshold):
    """Decision-curve net benefit at a probability threshold."""
    y = np.asarray(y)
    treat = np.asarray(p) >= threshold
    n = len(y)
    return float((np.sum(treat & (y == 1)) - np.sum(treat & (y == 0)) * threshold / (1 - threshold)) / n)


def group_report(y, p, groups, n_bins=10, min_n=50):
    """ECE and observed/expected ratio per subgroup; skips tiny groups."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < min_n:
            continue
        out[str(g)] = {"n": int(m.sum()), "ece": ece(y[m], p[m], n_bins), "obs_over_exp": float(y[m].mean() / p[m].mean())}
    return out


class GroupRecalibrator:
    """Fits one recalibrator per subgroup; falls back to a global one for small or unseen groups."""

    def __init__(self, method="platt", min_n=200):
        self.method, self.min_n = method, min_n

    def fit(self, p, y, groups):
        p, y, groups = np.asarray(p), np.asarray(y), np.asarray(groups)
        self.glob = METHODS[self.method]().fit(p, y)
        self.per = {}
        for g in np.unique(groups):
            m = groups == g
            if m.sum() >= self.min_n and 0 < y[m].sum() < m.sum():
                self.per[g] = METHODS[self.method]().fit(p[m], y[m])
        return self

    def predict(self, p, groups):
        p, groups = np.asarray(p, float), np.asarray(groups)
        out = self.glob.predict(p).astype(float)
        for g, r in self.per.items():
            m = groups == g
            if m.any():
                out[m] = r.predict(p[m])
        return out
