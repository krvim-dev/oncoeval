import numpy as np

from oncoeval import metrics as m


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3])
    P = np.eye(4)[y]
    assert m.accuracy(P, y) == 1.0 and m.brier(P, y) == 0.0 and m.ece(P, y) == 0.0


def test_uniform_brier_and_nll():
    y = np.array([0, 1, 2, 3])
    P = np.full((4, 4), 0.25)
    assert abs(m.brier(P, y) - 0.75) < 1e-12
    assert abs(m.nll(P, y) - np.log(4)) < 1e-12


def test_ece_overconfident_case():
    # always 90% confident, right half the time -> ECE = 0.4
    P = np.tile([0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3], (10, 1))
    y = np.array([0] * 5 + [1] * 5)
    assert abs(m.ece(P, y) - 0.4) < 1e-9


def test_risk_coverage_orders_by_confidence():
    P = np.array([[0.9, 0.1, 0, 0], [0.6, 0.4, 0, 0], [0.3, 0.7, 0, 0]])
    y = np.array([0, 1, 1])  # the 0.6-confidence item is wrong
    cov, risk = m.risk_coverage(P, y)
    assert list(cov) == [1 / 3, 2 / 3, 1.0]
    assert list(risk) == [0.0, 0.0, 1 / 3]


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(4), 300)
    y = rng.integers(0, 4, 300)
    est, lo, hi = m.bootstrap_ci(m.accuracy, P, y, n_boot=500)
    assert lo <= est <= hi
