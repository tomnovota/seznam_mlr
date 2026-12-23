"""Logistic regression with a separate L2 penalty per coefficient.

Used for the "shrunk per-bidder slope" model in Part 3: the common terms are left free
(penalty 0) and only the per-bidder deviations are pulled towards zero, i.e. towards a common
slope. Penalty 0 everywhere is ordinary maximum likelihood.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    """Coefficients minimising −log-likelihood + Σ penalty_j · β_j².

    ``X`` must contain its own intercept column; ``penalty`` has one non-negative value per
    column (in units of the summed, not averaged, log-likelihood).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    penalty = np.asarray(penalty, dtype=float)
    if penalty.shape != (X.shape[1],) or (penalty < 0).any():
        raise ValueError("penalty must be non-negative, one value per column of X")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("y must be 0/1")

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll = -np.sum(y * log_expit(eta) + (1 - y) * log_expit(-eta))
        grad = X.T @ (expit(eta) - y) + 2 * penalty * beta
        return nll + np.sum(penalty * beta**2), grad

    res = minimize(
        objective,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 10_000, "gtol": 1e-9},
    )
    if not res.success:
        raise RuntimeError(f"optimiser did not converge: {res.message}")
    return res.x


def predict_logistic(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return expit(np.asarray(X, dtype=float) @ beta)
