import numpy as np
import pytest
import statsmodels.api as sm

from seznam_mlr.model import fit_logistic_l2, predict_logistic


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(500), rng.normal(size=500), rng.normal(size=500)])
    y = (rng.random(500) < 1 / (1 + np.exp(-(X @ [-0.5, 1.0, -0.7])))).astype(float)
    return X, y


def test_zero_penalty_is_maximum_likelihood(data):
    X, y = data
    beta = fit_logistic_l2(X, y, np.zeros(3))
    ref = sm.GLM(y, X, family=sm.families.Binomial()).fit().params
    assert np.allclose(beta, ref, atol=1e-5)


def test_large_penalty_removes_only_the_penalised_column(data):
    X, y = data
    beta = fit_logistic_l2(X, y, np.array([0.0, 0.0, 1e8]))
    ref = sm.GLM(y, X[:, :2], family=sm.families.Binomial()).fit().params
    assert abs(beta[2]) < 1e-6
    assert np.allclose(beta[:2], ref, atol=1e-4)


def test_hand_computed_intercept_only():
    # Intercept-only MLE is logit(mean y): 3 of 4 ones → log(3).
    beta = fit_logistic_l2(np.ones((4, 1)), np.array([1, 1, 1, 0]), np.zeros(1))
    assert beta[0] == pytest.approx(np.log(3), abs=1e-6)
    assert predict_logistic(np.ones((1, 1)), beta)[0] == pytest.approx(0.75, abs=1e-6)


def test_bad_inputs(data):
    X, y = data
    with pytest.raises(ValueError):
        fit_logistic_l2(X, y, np.zeros(2))
    with pytest.raises(ValueError):
        fit_logistic_l2(X, y, np.array([0.0, -1.0, 0.0]))
    with pytest.raises(ValueError):
        fit_logistic_l2(X, y * 2, np.zeros(3))
