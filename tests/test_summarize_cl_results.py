"""Tests for ``scripts/summarize_cl_results.py`` (CL metric aggregation).

Pins the pure metric functions against hand-computed 3-task matrices and runs
the CLI end-to-end over fixture result trees containing
``<TaskName>/<stage>/Result.text`` files in the exact format written by
``eval_ucit_deepseek_style_merge`` in ``scripts/eval_merge_jsonl.py``.
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "summarize_cl_results.py"
_spec = importlib.util.spec_from_file_location("summarize_cl_results", _SCRIPT_PATH)
summarize = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize)


class ParseAndOrderTests(unittest.TestCase):
    def test_parse_accuracy_result_text_format(self):
        # Exact format written by eval_ucit_deepseek_style_merge.
        self.assertEqual(summarize.parse_accuracy("Samples: 10\nAccuracy: 62.50%\n"), 62.5)
        self.assertIsNone(summarize.parse_accuracy("Samples: 10\n"))

    def test_stage_ordering(self):
        stages = ["last", "after_task_10", "after_task_2", "zeroshot", "after_task_1"]
        self.assertEqual(
            summarize.order_stages(stages),
            ["zeroshot", "after_task_1", "after_task_2", "after_task_10", "last"],
        )


class MetricTests(unittest.TestCase):
    def test_metrics_square_matrix(self):
        # 3 tasks x 3 checkpoints (stage j = after training task j).
        matrix = [
            [80.0, 70.0, 60.0],
            [None, None, 45.0],
            [None, None, 40.0],
        ]
        self.assertAlmostEqual(summarize.final_average_accuracy(matrix), (60.0 + 45.0 + 40.0) / 3)
        # Task 0: 60 - 80 = -20; task 1 diagonal missing -> skipped; task 2: 40 - 40 = 0.
        self.assertAlmostEqual(summarize.backward_transfer(matrix, False), -10.0)
        self.assertIsNone(summarize.forward_transfer(matrix, False))

    def test_metrics_with_reference_stage(self):
        # 3 tasks x (zeroshot + 3 checkpoints); column 0 is the reference row.
        matrix = [
            [30.0, 80.0, 70.0, 60.0],
            [20.0, 40.0, 50.0, 45.0],
            [10.0, 25.0, 30.0, 40.0],
        ]
        # Final stage accuracies: 60 + 45 + 40 = 145, over 3 tasks.
        self.assertAlmostEqual(summarize.final_average_accuracy(matrix), 145.0 / 3.0)
        # Diagonal is column i + 1: (60-80) + (45-50) + (40-40) = -25 over 3 tasks.
        self.assertAlmostEqual(summarize.backward_transfer(matrix, True), -25.0 / 3.0)
        # Just-before-training minus reference: (40-20) + (30-10) over tasks 1 and 2.
        self.assertAlmostEqual(summarize.forward_transfer(matrix, True), 20.0)

    def test_metrics_na_when_only_last_stage(self):
        matrix = [[62.5], [50.0], [40.0]]
        self.assertAlmostEqual(summarize.final_average_accuracy(matrix), (62.5 + 50.0 + 40.0) / 3)
        self.assertIsNone(summarize.backward_transfer(matrix, False))
        self.assertIsNone(summarize.forward_transfer(matrix, False))


class EndToEndTests(unittest.TestCase):
    @staticmethod
    def _write_result(root, task, stage, accuracy):
        stage_dir = Path(root) / task / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "Result.text").write_text(
            f"Samples: 10\nAccuracy: {accuracy:.2f}%\n", encoding="utf-8"
        )

    def test_run_aggregates_and_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results" / "llava" / "same"
            self._write_result(root, "TaskB", "last", 62.50)
            self._write_result(root, "TaskA", "last", 50.00)
            out = Path(tmp) / "summary_out"

            code = summarize.main([str(root), "--output-dir", str(out)])

            self.assertEqual(code, 0)
            csv_text = (out / "summary.csv").read_text(encoding="utf-8")
            md_text = (out / "summary.md").read_text(encoding="utf-8")
            for text in (csv_text, md_text):
                self.assertIn("TaskA", text)
                self.assertIn("TaskB", text)
                self.assertIn("62.50", text)
                # No UCIT/CoIN segment in the path -> alphabetical task order.
                self.assertLess(text.index("TaskA"), text.index("TaskB"))
            self.assertIn("Average accuracy (final): 56.25", md_text)
            self.assertIn("Backward transfer (BWT): N/A", md_text)
            self.assertIn("Forward transfer (FWT): N/A", md_text)

    def test_run_multistage_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            data = {
                "T0": [30.0, 80.0, 70.0, 60.0],
                "T1": [20.0, 40.0, 50.0, 45.0],
                "T2": [10.0, 25.0, 30.0, 40.0],
            }
            stages = ["zeroshot", "s0", "s1", "s2"]
            for task, accuracies in data.items():
                for stage, accuracy in zip(stages, accuracies):
                    self._write_result(root, task, stage, accuracy)
            out = Path(tmp) / "out"

            code = summarize.main([str(root), "--output-dir", str(out)])

            self.assertEqual(code, 0)
            md_text = (out / "summary.md").read_text(encoding="utf-8")
            csv_text = (out / "summary.csv").read_text(encoding="utf-8")
            # Final stage accuracies: 60 + 45 + 40 = 145, over 3 tasks = 48.33.
            self.assertIn("Average accuracy (final): 48.33", md_text)
            self.assertIn("Backward transfer (BWT): -8.33", md_text)
            self.assertIn("Forward transfer (FWT): 20.00", md_text)
            # Stage columns follow training order with the reference row first.
            header = "| Task | zeroshot | s0 | s1 | s2 |"
            self.assertIn(header, md_text)
            self.assertIn("task,zeroshot,s0,s1,s2", csv_text)

    def test_run_uses_benchmark_task_order(self):
        from config.benchmarks import BENCHMARKS

        benchmark_tasks = [
            task["name"]
            for task in BENCHMARKS["ucit"]
            if isinstance(task, dict) and task.get("name")
        ]
        self.assertGreaterEqual(len(benchmark_tasks), 2)
        first, second = benchmark_tasks[0], benchmark_tasks[1]

        with tempfile.TemporaryDirectory() as tmp:
            # Canonical layout with a UCIT segment; write in reverse benchmark order.
            root = Path(tmp) / "results" / "llava" / "UCIT" / "same"
            self._write_result(root, second, "last", 40.00)
            self._write_result(root, first, "last", 60.00)
            out = Path(tmp) / "out"

            code = summarize.main([str(root), "--output-dir", str(out)])

            self.assertEqual(code, 0)
            md_text = (out / "summary.md").read_text(encoding="utf-8")
            csv_text = (out / "summary.csv").read_text(encoding="utf-8")
            self.assertLess(md_text.index(f"| {first}"), md_text.index(f"| {second}"))
            self.assertLess(csv_text.index(first), csv_text.index(second))


if __name__ == "__main__":
    unittest.main()
