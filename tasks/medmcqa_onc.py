"""Inspect (UK AISI) task: generative multiple-choice evaluation on the same
oncology subset, as a cross-check on the logit-scoring pipeline.

Examples:
  inspect eval tasks/medmcqa_onc.py --model ollama/qwen2.5:1.5b
  inspect eval tasks/medmcqa_onc.py --model hf/Qwen/Qwen2.5-1.5B-Instruct
  inspect eval tasks/medmcqa_onc.py --model ollama/qwen2.5:1.5b -T shuffle=true
  inspect view   # browse logs
"""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, json_dataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

LETTERS = "ABCD"
REPO_ROOT = Path(__file__).resolve().parent.parent


def record_to_sample(r: dict) -> Sample:
    return Sample(
        id=r["id"],
        input=r["question"],
        choices=r["options"],
        target=LETTERS[r["answer_idx"]],
        metadata={"subject": r["subject"], "topic": r.get("topic", "")},
    )


@task
def medmcqa_onc(data_path: str = "data/medmcqa_onc.jsonl", shuffle: bool = False, seed: int = 0) -> Task:
    # Inspect runs tasks from their own folder, so resolve relative paths
    # against the repository root.
    path = Path(data_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    dataset = json_dataset(str(path), record_to_sample)
    if shuffle:
        dataset.shuffle_choices(seed=seed)
    return Task(dataset=dataset, solver=multiple_choice(), scorer=choice())
