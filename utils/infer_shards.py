"""Deterministic inference sharding shared by the launcher and workers.

Keep this module independent of the training and accelerator runtimes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _read_questions(question_file: str) -> list[dict]:
    path = Path(question_file).expanduser()
    with path.open(encoding="utf-8") as source:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in source if line.strip()]
        data = json.load(source)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("questions", "data", "samples", "annotations", "instances"):
            if isinstance(data.get(key), list):
                return data[key]
        return list(data.values())
    raise ValueError(f"Expected a question list or mapping in {path}")


def load_shard_plan(question_file: str, num_chunks: int, policy: str) -> tuple[list[dict], list[int]]:
    """Return questions and their worker indices in source order, including repeated IDs."""
    if num_chunks < 1:
        raise ValueError("num_chunks must be positive")
    samples = _read_questions(question_file)
    if policy == "static":
        # Contiguous, evenly sized chunks. Small inputs can leave trailing
        # workers empty, even if the sample count is not divisible by n.
        size, extra = divmod(len(samples), num_chunks)
        owners = [worker for worker in range(num_chunks)
                  for _ in range(size + (worker < extra))]
        return samples, owners
    if policy not in {"image_cost", "image-cost", "cost"}:
        raise ValueError(f"Unknown inference shard policy: {policy!r}")

    # mcit-rag image_cost: keep questions about one image on one worker,
    # then assign the heaviest groups to the least loaded worker first.
    groups = {}
    for index, sample in enumerate(samples):
        image = sample.get("image")
        key = os.path.normcase(os.path.normpath(str(image))) if image else index
        groups.setdefault(key, []).append(index)

    def cost(indices):
        return sum(1024 + min(len(str(samples[i].get("text", ""))), 4096) for i in indices)

    loads = [0] * num_chunks
    owners = [0] * len(samples)
    for indices in sorted(groups.values(), key=cost, reverse=True):
        worker = min(range(num_chunks), key=loads.__getitem__)
        loads[worker] += cost(indices)
        for i in indices:
            owners[i] = worker
    return samples, owners
