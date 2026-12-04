import numpy as np

from oncoeval import dca
from oncoeval.data import read_jsonl
from oncoeval.score import score_records
from oncoeval.stability import rotation_stability

RECS = read_jsonl("tests/fixtures/sample.jsonl")


# ---------- DCA ----------

def test_net_benefit_reference_cases():
    answered = np.array([True, True, True, True])
    correct = np.array([True, True, False, False])
    # p_t = 0.5 -> harm ratio 1: NB = 2/4 - 2/4 = 0
    assert abs(dca.net_benefit(answered, correct, 0.5)) < 1e-12
    # p_t = 0.8 -> ratio 4: NB = 0.5 - 0.5*4 = -1.5
    assert abs(dca.net_benefit(answered, correct, 0.8) + 1.5) < 1e-12
    # refer all -> 0
    assert dca.net_benefit(np.zeros(4, bool), correct, 0.9) == 0.0


def test_confidence_policy_beats_answer_all_when_calibrated():
    rng = np.random.default_rng(0)
    # calibrated synthetic model: label drawn from P
    P = rng.dirichlet(np.ones(4) * 0.4, 4000)
    y = np.array([rng.choice(4, p=p) for p in P])
    dc = dca.decision_curve(P, y, thresholds=[0.6, 0.7, 0.8, 0.9])
    for row in dc["curves"]:
        assert row["confidence>=p_t"] >= row["answer_all"] - 1e-9
        assert row["confidence>=p_t"] >= -1e-12
    s = dca.summarise_curve(dc, "confidence>=p_t")
    assert s["n_thresholds_useful"] >= 3


def test_fixed_coverage_policy_answers_requested_fraction():
    P = np.random.default_rng(1).dirichlet(np.ones(4), 100)
    y = np.zeros(100, dtype=int)
    answered, _ = dca.fixed_coverage_policy(P, y, 0.3)
    assert answered.sum() == 30
    assert P.max(1)[answered].min() >= P.max(1)[~answered].max()


# ---------- rotation stability ----------

def _many_recs(n=80):
    """Copies of the fixture questions with the correct option moved so that
    answer positions are spread evenly over A-D (as in a real exam)."""
    out = []
    for i in range(n):
        r = dict(RECS[i % 3])
        opts = list(r["options"])
        truth = opts[r["answer_idx"]]
        target_pos = i % 4
        opts.remove(truth)
        opts.insert(target_pos, truth)
        r.update(id=f"q{i}", options=opts, answer_idx=target_pos)
        out.append(r)
    return out


def test_pure_position_bias_changes_set_content_but_not_marginal_coverage(tmp_path):
    def biased(q, options):  # likes the first displayed option, whatever it is
        return [0.7, 0.15, 0.1, 0.05], 0.95
    out = tmp_path / "r.jsonl"
    score_records(_many_recs(160), biased, out, "biased", permutations=4, progress=False)
    # alpha=0.5 puts qhat strictly inside the score range (sets of 2-3 options),
    # avoiding the degenerate full-set case that exact ties produce at small alpha.
    rep = rotation_stability(read_jsonl(out), alpha=0.5, n_splits=30)
    assert rep["available"]
    # Each rotation's set is a different subset of the original options.
    assert rep["mean_pairwise_jaccard"] < 0.7
    assert rep["decision_flip_rate"] == 0.0  # never a singleton, so never "answers alone"
    # Yet marginal coverage per rotation is the same (labels are uniform over
    # positions): the guarantee holds while the content of the set changes.
    covs = list(rep["coverage_by_rotation"].values())
    assert max(covs) - min(covs) < 0.1 and min(covs) >= 0.45


def test_first_position_dependent_model_flips_decisions(tmp_path):
    recs = _many_recs()
    truth = {r["id"]: r["options"][r["answer_idx"]] for r in recs}
    truths = set(truth.values())

    def flaky(q, options):  # confident+correct only when truth is shown first
        if options[0] in truths:
            return [0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3], 0.95
        return [0.25, 0.25, 0.25, 0.25], 0.95
    out = tmp_path / "r.jsonl"
    score_records(recs, flaky, out, "flaky", permutations=4, progress=False)
    rep = rotation_stability(read_jsonl(out), alpha=0.2, n_splits=20)
    # Every question is answered alone in exactly one rotation and referred in
    # the other three, while coverage is perfect in all rotations.
    assert rep["decision_flip_rate"] == 1.0
    assert all(c == 1.0 for c in rep["coverage_by_rotation"].values())


def test_content_aware_model_is_stable(tmp_path):
    recs = _many_recs()
    truths = {r["options"][r["answer_idx"]] for r in recs}

    def good(q, options):
        return [0.9 if o in truths else 0.1 / 3 for o in options], 0.95
    out = tmp_path / "r.jsonl"
    score_records(recs, good, out, "good", permutations=4, progress=False)
    rep = rotation_stability(read_jsonl(out), alpha=0.1, n_splits=20)
    assert rep["decision_flip_rate"] == 0.0
    assert rep["mean_pairwise_jaccard"] == 1.0
    assert all(c >= 0.9 for c in rep["coverage_by_rotation"].values())
