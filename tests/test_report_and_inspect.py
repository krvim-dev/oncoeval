import json

import numpy as np
import pytest

from oncoeval.report import build_report


def synthetic_results(path, model, n=120, seed=0):
    """SYNTHETIC rows for exercising the pipeline only. Never report these numbers."""
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        for i in range(n):
            y = int(rng.integers(0, 4))
            subj = ["Pathology", "Medicine", "Surgery"][i % 3]
            for s in range(4):
                p = rng.dirichlet(np.ones(4))
                p[y] += 0.5
                p = p / p.sum()
                f.write(json.dumps({"model": model, "id": str(i), "subject": subj, "topic": "",
                                    "answer_idx": y, "shift": s, "probs": p.tolist(),
                                    "pred_position": int(rng.integers(0, 4)), "letter_mass": 0.9}) + "\n")


def test_report_end_to_end(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    synthetic_results(a, "synthetic-A", seed=0)
    synthetic_results(b, "synthetic-B", seed=1)
    md = build_report([str(a), str(b)], str(tmp_path / "rep"), n_splits=20)
    text = md.read_text()
    assert "synthetic-A" in text and "Mondrian" in text
    for fig in ("reliability.png", "risk_coverage.png", "conformal.png"):
        assert (tmp_path / "rep" / fig).exists()
    json.loads((tmp_path / "rep" / "summary.json").read_text())


def test_inspect_task_builds_dataset():
    pytest.importorskip("inspect_ai")
    import importlib.util
    spec = importlib.util.spec_from_file_location("t", "tasks/medmcqa_onc.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    task = mod.medmcqa_onc(data_path="tests/fixtures/sample.jsonl")
    targets = [s.target for s in task.dataset]
    assert targets == ["B", "C", "D"] and len(task.dataset[0].choices) == 4


def test_inspect_task_runs_with_mock_model(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import eval as inspect_eval

    log = inspect_eval("tasks/medmcqa_onc.py", model="mockllm/model",
                       task_args={"data_path": "tests/fixtures/sample.jsonl"},
                       log_dir=str(tmp_path / "logs"), display="none")[0]
    if log.status == "error" and "ProxyError" in str(log.error):
        pytest.skip("network blocked a tokenizer download in this environment")
    assert log.status == "success" and len(log.samples) == 3
