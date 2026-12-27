"""Question list loading for inference (CL-agnostic)."""
import os
from typing import Any, Dict, Iterator, List

from utils.infer_shards import load_shard_plan


class InferenceDataset:
    def __init__(self, question_file: str, num_chunks: int = 1, chunk_idx: int = 0) -> None:
        self.question_file = os.path.expanduser(question_file)
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        self._samples: List[Dict[str, Any]] | None = None

    def load(self) -> List[Dict[str, Any]]:
        if self._samples is None:
            if not 0 <= self.chunk_idx < self.num_chunks:
                raise ValueError(f"Invalid chunk {self.chunk_idx} of {self.num_chunks}")
            policy = os.environ.get("MCIT_SHARD_POLICY", "static").strip().lower()
            samples, owners = load_shard_plan(self.question_file, self.num_chunks, policy)
            self._samples = [row for row, owner in zip(samples, owners) if owner == self.chunk_idx]
        return self._samples

    def __len__(self) -> int:
        return len(self.load())

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.load())

    @property
    def samples(self) -> List[Dict[str, Any]]:
        return self.load()
