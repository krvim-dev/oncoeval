import json

from oncoeval.data import read_jsonl
from oncoeval.robustness import rotation_report, to_arrays
from oncoeval.score import rotate, score_records

RECS = read_jsonl("tests/fixtures/sample.jsonl")


def position_biased(q, options):  # always prefers the first displayed option
    return [0.7, 0.1, 0.1, 0.1], 0.9


def make_content_aware(recs):  # prefers the correct option wherever it is shown
    truth = {r["question"]: r["options"][r["answer_idx"]] for r in recs}

    def fn(q, options):
        p = [0.9 if o == truth[q] else 0.1 / 3 for o in options]
        return p, 0.95
    return fn


def test_rotate_maps_back():
    shown, perm = rotate(["a", "b", "c", "d"], 1)
    assert shown == ["b", "c", "d", "a"] and all(shown[j] == "abcd"[perm[j]] for j in range(4))


def test_position_biased_model_is_inconsistent(tmp_path):
    out = tmp_path / "r.jsonl"
    score_records(RECS, position_biased, out, "biased", permutations=4, progress=False)
    rep = rotation_report(read_jsonl(out))
    assert rep["consistency"] == 0.0
    assert abs(rep["position_bias_tvd"] - 0.75) < 1e-9


def test_content_aware_model_is_consistent_and_correct(tmp_path):
    out = tmp_path / "r.jsonl"
    score_records(RECS, make_content_aware(RECS), out, "good", permutations=4, progress=False)
    rows = read_jsonl(out)
    rep = rotation_report(rows)
    assert rep["consistency"] == 1.0 and rep["accuracy_range"] == 0.0
    _, P, y, _ = to_arrays(rows, "average")
    assert (P.argmax(1) == y).all()


def test_resume_does_not_duplicate(tmp_path):
    out = tmp_path / "r.jsonl"
    score_records(RECS[:2], position_biased, out, "m", permutations=2, progress=False)
    n = score_records(RECS, position_biased, out, "m", permutations=2, progress=False)
    assert n == 2 and len(read_jsonl(out)) == 6
