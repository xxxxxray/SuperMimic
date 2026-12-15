"""Local tests using only temporary JSON records and CSV files."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_evaluations_g1 as tool


class EvaluationComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "first", self.root / "second"
        self.a.mkdir()
        self.b.mkdir()
        self.pair()

    def pair(self, split="sample", mode="clean"):
        for folder, step, failed in ((self.a, 1000, {0, 1}), (self.b, 10000, {1, 2})):
            rows = []
            for i, name in enumerate(("walk_ff_001", "动作A", "=jump_001", "dance_turn")):
                bad = i in failed
                pushed = mode == "push" and not bad
                rows.append(dict(clip=name, frames=34, evaluated_steps=9 if bad else 33,
                                 failed=bad, pushed=pushed, normalized_return=-.1 if bad else .9,
                                 body_pos=.02, joint_pos=.4, wm_windows=1 if bad else (3 if pushed else 4),
                                 wm_mse8=.5 if bad else .1))
            if folder == self.b:
                rows.reverse()
            push = mode == "push"
            summary = dict(robot="G1", step=step, split=split, mode=mode, solver_iterations=20,
                           training_list_checked=split != "sample", dataset_sha256="f"*64,
                           push_speed=1.0 if push else 0, pushed=2 if push else 0,
                           clips=4, failed=2, success_rate=.5, normalized_return=.4,
                           body_pos=.02, joint_pos=.4, wm_windows=8 if push else 10,
                           wm_mse8=.2 if push else .18)
            (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (folder / "per_clip.json").write_text(json.dumps(rows), encoding="utf-8")

    def change(self, fields, index=None):
        path = self.b / ("summary.json" if index is None else "per_clip.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        (data if index is None else data[index]).update(fields)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_reordered_transitions_and_name_groups(self):
        result = tool.compare(self.a, self.b)
        self.assertEqual(result["transitions"], dict(resolved=1, new=1, persistent=1, both_success=1))
        self.assertEqual(result["groups"]["未分类"]["persistent"], 1)
        self.assertEqual(result["groups"]["舞蹈"]["both_success"], 1)
        self.assertEqual(result["groups"]["行走"]["resolved"], 1)
        self.assertEqual(result["groups"]["跳跃"]["new"], 1)
        self.assertEqual(tool.group("moonwalker_001"), ("未分类", ""))
        self.assertAlmostEqual(result["before"]["wm_mse8"], .18)
        self.assertEqual(result["delta"]["failed"], 0)
        self.assertEqual(len(result["failures"]), 3)

    def test_cli_csv_and_json(self):
        out = self.root / "失败.csv"
        args = ["compare", str(self.a), str(self.b), "--json", "--csv", str(out)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as stdout:
            tool.main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["conditions"]["split"], "sample")
        with out.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["转移"] for r in rows}, {"转为成功", "新增失败", "两次失败"})
        self.assertIn("'=jump_001", [r["动作名称"] for r in rows])
        self.assertIn("第10000轮_归一化回报", rows[0])
        with self.assertRaises(FileExistsError):
            tool.write_csv(out, report)
        with redirect_stdout(io.StringIO()) as stdout:
            tool.display(report)
        self.assertIn("不能据此推断全量", stdout.getvalue())

    def test_different_conditions_rejected(self):
        for fields in ({"solver_iterations": 10}, {"dataset_sha256": "e" * 64},
                       {"split": "full", "training_list_checked": True},
                       {"robot": "other"}, {"training_list_checked": True}, {"step": 1000},
                       {"mode": "push", "push_speed": 1.0}):
            with self.subTest(fields=fields):
                self.pair()
                self.change(fields)
                with self.assertRaises(ValueError):
                    tool.compare(self.a, self.b)

    def test_summary_reconciliation(self):
        for fields in ({"wm_mse8": .3}, {"clips": 3}, {"failed": 1}, {"success_rate": 50},
                       {"normalized_return": .8}, {"wm_windows": 8}, {"pushed": 1}):
            with self.subTest(fields=fields):
                self.pair()
                self.change(fields)
                with self.assertRaisesRegex(ValueError, "重算"):
                    tool.compare(self.a, self.b)

    def test_missing_or_corrupt_clip(self):
        for fields in ({"clip": "walk_ff_001"}, {"clip": "different_name"},
                       {"failed": 0}, {"evaluated_steps": 30}, {"wm_windows": 3},
                       {"pushed": True}, {"joint_pos": float("nan")}, {"body_pos": -.1}):
            with self.subTest(fields=fields):
                self.pair()
                self.change(fields, 0)
                with self.assertRaises(ValueError):
                    tool.compare(self.a, self.b)
        self.pair()
        self.change({"frames": 35}, 1)  # still an early failure with 9 scored steps
        with self.assertRaisesRegex(ValueError, "参考帧数"):
            tool.compare(self.a, self.b)

    def test_full_checked_and_kick_window(self):
        self.pair("full", "push")
        report = tool.compare(self.a, self.b)
        self.assertAlmostEqual(report["after"]["wm_mse8"], .2)
        self.assertEqual(report["before"]["pushed"], 2)
        self.change({"push_speed": 2.0})
        with self.assertRaisesRegex(ValueError, "push_speed"):
            tool.compare(self.a, self.b)
        self.pair("full")
        self.change({"training_list_checked": False})
        with self.assertRaisesRegex(ValueError, "核验"):
            tool.compare(self.a, self.b)

    def test_no_windows_is_not_zero(self):
        row = dict(clip="short", frames=9, evaluated_steps=8, failed=False, pushed=False,
                   normalized_return=.2, body_pos=.1, joint_pos=.6, wm_windows=0, wm_mse8=None)
        tool.validate_row(row, "clean")
        self.assertIsNone(tool.aggregate([row])["wm_mse8"])
        with self.assertRaises(ValueError):
            tool.validate_row(dict(row, wm_mse8=0), "clean")


if __name__ == "__main__":
    unittest.main()
