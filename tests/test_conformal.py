import numpy as np

from oncoeval import conformal as c


def calibrated_data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(4) * 0.5, n)
    y = np.array([rng.choice(4, p=p) for p in P])
    return P, y


def test_marginal_coverage_lac_and_aps():
    P, y = calibrated_data()
    for score in ("lac", "aps"):
        r = c.repeated_conformal(P, y, 0.1, score, n_splits=100)
        assert 0.88 <= r["coverage"] <= 0.93, (score, r["coverage"])


def test_aps_scores_definition():
    P = np.array([[0.5, 0.3, 0.2, 0.0]])
    assert np.allclose(c.aps_scores(P), [[0.5, 0.8, 1.0, 1.0]])


def test_quantile_infinite_when_calibration_too_small():
    assert c.conformal_quantile(np.array([0.1, 0.2]), alpha=0.1) == float("inf")


def test_mondrian_fixes_group_undercoverage():
    # group B is much harder (uniform probabilities that ignore the label)
    rng = np.random.default_rng(3)
    Pa, ya = calibrated_data(1500, 1)
    Pb = rng.dirichlet(np.ones(4) * 0.5, 1500)
    yb = rng.integers(0, 4, 1500)
    P, y = np.vstack([Pa, Pb]), np.concatenate([ya, yb])
    g = np.array(["A"] * 1500 + ["B"] * 1500)
    marg = c.repeated_conformal(P, y, 0.1, "lac", n_splits=50, report_groups=g)
    mond = c.repeated_conformal(P, y, 0.1, "lac", n_splits=50, groups=g, report_groups=g)
    assert marg["group_coverage"]["B"] < 0.87
    assert mond["group_coverage"]["B"] >= 0.88 and mond["group_coverage"]["A"] >= 0.88
