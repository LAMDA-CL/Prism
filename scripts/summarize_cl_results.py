#!/usr/bin/env python3
"""
Aggregate per-task ``Result.text`` accuracies into continual-learning metrics.

``scripts/eval_merge_jsonl.py`` evaluates one ``<TaskName>/<stage>/merge.jsonl``
at a time and leaves a ``Result.text`` file (``Samples: N\nAccuracy: X.XX%\n``)
next to it.  This script walks a result tree such as::

    <RESULT_DIR>/<BACKBONE>/<UCIT|CoIN>/<method>/<TaskName>/<stage>/Result.text

parses every ``Accuracy: X%`` line, orders tasks with
``config.benchmarks.BENCHMARKS`` when a UCIT/CoIN segment is present
(alphabetical fallback), and reports the task-by-stage accuracy matrix with
standard continual-learning metrics:

* final average accuracy -- mean over tasks of the last-stage accuracy
* backward transfer (BWT) -- mean over tasks of (last-stage - diagonal),
  where the diagonal of task ``i`` is the stage right after task ``i`` was
  trained (stage ``i`` without a reference stage, stage ``i + 1`` with a
  leading zero-shot/reference stage)
* forward transfer (FWT) -- mean over tasks of (accuracy just before the task
  is trained - reference/zero-shot accuracy); N/A without a reference stage

Any metric the discovered stages cannot support is rendered as ``N/A``.
Writes ``summary.csv`` and ``summary.md`` into ``--output-dir`` and prints the
Markdown summary to stdout.

Usage::

    python scripts/summarize_cl_results.py <result_dir> [--output-dir <dir>]
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Project root: parent of scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_RESULT_FILENAME = "Result.text"

# Stage directory names that denote a zero-shot / pre-training reference row.
_REFERENCE_STAGES = {
    "zeroshot",
    "zero_shot",
    "zero-shot",
    "zero shot",
    "init",
    "initial",
    "before",
    "pretrained",
    "base",
}
# Stage directory names that denote the final checkpoint.
_FINAL_STAGES = {"last", "final", "after_all", "end", "all"}
# Benchmark directory segments (same rule as scripts/eval_merge_jsonl.py).
_BENCHMARK_SEGMENTS = ("ucit", "coin")

Matrix = List[List[Optional[float]]]

_ACC_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*%")


def parse_accuracy(text: str) -> Optional[float]:
    """Extract the accuracy from a ``Result.text`` body (``Accuracy: 62.50%``)."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("accuracy"):
            match = _ACC_RE.search(stripped)
            if match:
                return float(match.group(1))
    return None


def is_reference_stage(name: str) -> bool:
    """True when a stage directory name denotes a zero-shot/reference stage."""
    return name.strip().lower() in _REFERENCE_STAGES


def stage_sort_key(name: str) -> Tuple[int, float, str, str]:
    """Order stages: reference first, then numbered checkpoints, then the rest, "last" last."""
    normalized = name.strip().lower()
    if is_reference_stage(normalized):
        return (0, 0.0, "", normalized)
    if normalized in _FINAL_STAGES:
        return (3, 0.0, "", normalized)
    match = re.search(r"(\d+)\s*$", normalized)
    if match:
        return (1, float(match.group(1)), "", normalized)
    return (2, 0.0, normalized, normalized)


def order_stages(stages: Sequence[str]) -> List[str]:
    """Sort stage names so evaluation checkpoints appear in training order."""
    return sorted(stages, key=stage_sort_key)


def final_average_accuracy(matrix: Matrix) -> Optional[float]:
    """Mean over tasks of the accuracy in the last discovered stage."""
    if not matrix or not matrix[0]:
        return None
    last = len(matrix[0]) - 1
    values = [row[last] for row in matrix if row[last] is not None]
    if not values:
        return None
    return sum(values) / len(values)


def backward_transfer(matrix: Matrix, has_reference_stage: bool) -> Optional[float]:
    """BWT = mean over tasks of (last-stage accuracy - diagonal accuracy).

    The diagonal of task ``i`` is the stage right after task ``i`` was trained:
    stage index ``i`` without a reference stage, ``i + 1`` with a leading
    reference (zero-shot) stage.  Returns None when the discovered stages
    cannot support the diagonal (e.g. only a ``last`` stage per task).
    """
    if not matrix:
        return None
    n_tasks = len(matrix)
    n_stages = len(matrix[0])
    offset = 1 if has_reference_stage else 0
    if n_stages < n_tasks + offset:
        return None
    last = n_stages - 1
    deltas: List[float] = []
    for i, row in enumerate(matrix):
        diagonal = row[i + offset]
        final = row[last]
        if diagonal is None or final is None:
            continue
        deltas.append(final - diagonal)
    if not deltas:
        return None
    return sum(deltas) / len(deltas)


def forward_transfer(matrix: Matrix, has_reference_stage: bool) -> Optional[float]:
    """FWT = mean over tasks of (accuracy just before training - reference).

    Requires a leading reference (zero-shot) stage: column 0 is the reference
    and column ``i`` is the checkpoint right before task ``i`` is trained.
    """
    if not has_reference_stage or not matrix:
        return None
    n_tasks = len(matrix)
    if n_tasks < 2:
        return None
    n_stages = len(matrix[0])
    if n_stages < n_tasks + 1:
        return None
    deltas: List[float] = []
    for i in range(1, n_tasks):
        row = matrix[i]
        before = row[i]
        reference = row[0]
        if before is None or reference is None:
            continue
        deltas.append(before - reference)
    if not deltas:
        return None
    return sum(deltas) / len(deltas)


def find_result_files(root: Path) -> List[Path]:
    """All ``Result.text`` files under ``root`` (or ``root`` itself if it is one)."""
    if root.is_file():
        return [root]
    return sorted(path for path in root.rglob(_RESULT_FILENAME) if path.is_file())


def detect_benchmark(result_files: Sequence[Path]) -> Optional[str]:
    """Return 'ucit' / 'coin' when a benchmark segment appears above a stage dir.

    Uses the same segment rule as ``parse_result_layout`` in
    ``scripts/eval_merge_jsonl.py``.  Returns None when no benchmark segment is
    present, or when several different ones are found (alphabetical fallback).
    """
    found = set()
    for path in result_files:
        current = path.parent
        for _ in range(12):
            if not current or not current.name:
                break
            if current.name.strip().lower() in _BENCHMARK_SEGMENTS:
                found.add(current.name.strip().lower())
                break
            current = current.parent
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        print(
            f"[warn] multiple benchmark segments found {sorted(found)}; "
            "using alphabetical task order"
        )
    return None


def collect_accuracies(result_files: Sequence[Path]) -> Dict[Tuple[str, str], float]:
    """Map ``(task, stage)`` -> accuracy from ``Result.text`` files.

    Task and stage names come from the two directory levels above each
    ``Result.text``, matching the layout written by ``scripts/eval_merge_jsonl.py``
    (canonical ``.../<method>/<TaskName>/<stage>/`` and legacy
    ``.../<TaskName>/<stage>/`` alike).
    """
    accuracies: Dict[Tuple[str, str], float] = {}
    for path in result_files:
        stage = path.parent.name
        task = path.parent.parent.name
        if not task or not stage:
            print(f"[warn] skipping (path too shallow): {path}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"[warn] cannot read {path}: {exc}")
            continue
        accuracy = parse_accuracy(text)
        if accuracy is None:
            print(f"[warn] no 'Accuracy: X%' line in {path}; skipping")
            continue
        key = (task, stage)
        if key in accuracies:
            print(
                f"[warn] duplicate (task={task!r}, stage={stage!r}) at {path}; "
                "keeping the first value"
            )
            continue
        accuracies[key] = accuracy
    return accuracies


def benchmark_task_order(benchmark: str) -> Optional[List[str]]:
    """Task names for a benchmark, in ``config.benchmarks.BENCHMARKS`` order."""
    try:
        from config.benchmarks import BENCHMARKS  # noqa: E402
    except Exception as exc:  # pragma: no cover - depends on local checkout
        print(
            f"[warn] cannot import config.benchmarks ({exc}); "
            "falling back to alphabetical task order"
        )
        return None
    entries = BENCHMARKS.get(benchmark)
    if not entries:
        return None
    names = [e.get("name") for e in entries if isinstance(e, dict) and e.get("name")]
    return names or None


def order_tasks(tasks: Sequence[str], benchmark: Optional[str]) -> List[str]:
    """Benchmark task order when known, otherwise alphabetical."""
    task_set = set(tasks)
    if benchmark:
        order = benchmark_task_order(benchmark)
        if order:
            known = [name for name in order if name in task_set]
            extra = sorted(task_set - set(order))
            return known + extra
    return sorted(tasks)


def _fmt(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def render_csv(
    stages: Sequence[str],
    tasks: Sequence[str],
    matrix: Matrix,
    metrics: Sequence[Tuple[str, Optional[float]]],
) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["task", *stages])
    for task, row in zip(tasks, matrix):
        writer.writerow([task, *("" if value is None else f"{value:.2f}" for value in row)])
    writer.writerow([])
    for name, value in metrics:
        writer.writerow([name, _fmt(value)])
    return buffer.getvalue()


def render_markdown(
    result_dir: Path,
    benchmark: Optional[str],
    stages: Sequence[str],
    tasks: Sequence[str],
    matrix: Matrix,
    metrics: Sequence[Tuple[str, Optional[float]]],
) -> str:
    lines: List[str] = []
    lines.append("# Continual learning results")
    lines.append("")
    lines.append(f"Source: `{result_dir}`")
    if benchmark:
        lines.append(f"Task order: benchmark {benchmark.upper()} (config.benchmarks.BENCHMARKS)")
    else:
        lines.append("Task order: alphabetical (no UCIT/CoIN segment found)")
    lines.append("")
    header = ["Task", *stages]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for task, row in zip(tasks, matrix):
        lines.append("| " + " | ".join([task, *(_fmt(value) for value in row)]) + " |")
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    for name, value in metrics:
        lines.append(f"- {name}: {_fmt(value)}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate per-task Result.text accuracies into continual-learning "
            "metrics (CSV + Markdown)."
        )
    )
    parser.add_argument(
        "result_dir",
        type=str,
        help="Result tree containing .../<TaskName>/<stage>/Result.text files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Where to write summary.csv / summary.md (default: result_dir).",
    )
    args = parser.parse_args(argv)

    root = Path(args.result_dir).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Result directory not found: {root}")

    result_files = find_result_files(root)
    if not result_files:
        raise SystemExit(f"No {_RESULT_FILENAME} files found under: {root}")

    accuracies = collect_accuracies(result_files)
    if not accuracies:
        raise SystemExit("No parseable 'Accuracy: X%' lines found in any Result.text")

    benchmark = detect_benchmark(result_files)
    tasks = order_tasks({task for task, _ in accuracies}, benchmark)
    stages = order_stages({stage for _, stage in accuracies})
    matrix: Matrix = [
        [accuracies.get((task, stage)) for stage in stages] for task in tasks
    ]
    has_reference = bool(stages) and is_reference_stage(stages[0])

    metrics: List[Tuple[str, Optional[float]]] = [
        ("Average accuracy (final)", final_average_accuracy(matrix)),
        ("Backward transfer (BWT)", backward_transfer(matrix, has_reference)),
        ("Forward transfer (FWT)", forward_transfer(matrix, has_reference)),
    ]

    markdown = render_markdown(root, benchmark, stages, tasks, matrix, metrics)
    csv_text = render_csv(stages, tasks, matrix, metrics)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else root
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.csv").write_text(csv_text, encoding="utf-8")
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"[ok] wrote {out_dir / 'summary.csv'} and {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
