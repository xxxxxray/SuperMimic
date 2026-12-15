"""纯合成的小型归档，测试不读取真实权重、动作或仿真环境。"""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import audit_full_g1 as audit
from compare_evaluations_g1 import aggregate


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FullAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.index = self.run / "best" / ("a" * 64 + ".json")
        self.index.parent.mkdir()
        (self.run / "snapshots").mkdir()
        self.folders = {}
        (self.run / "evaluations" / "it0028000-sample-clean-skip").mkdir(parents=True)
        for step, failures in [(28000, {0, 1}), (32000, {1, 2}), (40000, {2}), (60000, set())]:
            folder = self.run / "evaluations" / f"it{step:07d}-full-clean-test"
            self.folders[step] = folder
            folder.mkdir()
            snap = self.run / "snapshots" / f"it{step:07d}.pt"
            payload = f"synthetic {step}".encode()
            snap.write_bytes(payload)
            rows = []
            for i, name in enumerate(("walk_1", "=jump_1", "walk_2", "动作,甲")):
                failed = i in failures
                rows.append(dict(clip=name, frames=12, evaluated_steps=3 if failed else 11,
                                 failed=failed, pushed=False, normalized_return=-.2 if failed else .8,
                                 body_pos=.05, joint_pos=.6, wm_windows=0 if failed else 1,
                                 wm_mse8=None if failed else .1))
            if step == 32000:
                rows.reverse()
            summary = dict(robot="G1", step=step, split="full", mode="clean", push_speed=0.0,
                           solver_iterations=20, training_list_checked=True, dataset_sha256="a" * 64,
                           snapshot=snap.name, snapshot_sha256=hashlib.sha256(payload).hexdigest(),
                           evaluation_id=folder.name, best=step != 32000, **aggregate(rows))
            if summary["best"]:
                (folder / "snapshot.pt").write_bytes(payload)
            if step == 60000:
                # 发布程序和离线复核的浮点求和顺序可以不同。
                summary["normalized_return"] -= 1e-15
                write(self.index, summary)
            write(folder / "summary.json", summary)
            write(folder / "per_clip.json", rows)

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_cli_statistics_and_csv(self):
        out = self.run / "结果"
        with patch("sys.argv", ["audit", str(self.run), "--output-dir", str(out)]), \
                redirect_stdout(io.StringIO()) as stdout:
            audit.main()
        self.assertIn("60000", stdout.getvalue())
        report = read(out / "full-audit.json")
        self.assertEqual(report["best_step"], 60000)
        self.assertEqual(len(report["comparisons"]), 6)
        first = report["candidates"]["28000"]
        self.assertTrue(first["best_when_published"])
        self.assertEqual(first["groups"]["未分类"]["success_rate"], 1)
        walk = first["groups"]["行走"]
        self.assertEqual((walk["clips"], walk["failed"], walk["success_rate"]), (2, 1, .5))
        self.assertAlmostEqual(walk["normalized_return"], .3)
        pair = report["comparisons"]["28000-32000"]
        self.assertEqual([pair[k] for k in ("resolved", "new", "persistent", "both_success")],
                         [1, 1, 1, 1])
        self.assertEqual([pair[k] for k in ("improved", "declined", "unchanged")], [1, 1, 2])
        self.assertEqual(pair["groups"]["行走"]["new"], 1)
        for step, count in zip(audit.STEPS, (2, 2, 1, 0)):
            path = out / f"full-failures-{step}.csv"
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter=",")
                self.assertIn("动作名称", reader.fieldnames)
                rows = list(reader)
            self.assertEqual(len(rows), count)
            if step == 28000:
                self.assertEqual(rows[1]["动作名称"], "'=jump_1")

    def test_production_clip_limit(self):
        self.assertEqual(audit.EXPECTED_CLIPS, 129543)
        with self.assertRaisesRegex(ValueError, "129543"):
            audit.audit(self.run)

    def make_review(self, change=None, *, duplicate=False, truncate=False):
        path = self.run / "review.csv"
        rows = [
            dict(clip="walk_2", frames=12, no_foot_contact=False, speed_over_40=True,
                 contact_frames=9, max_speed_rad_s=41),
            dict(clip="动作,甲", frames=12, no_foot_contact=True, speed_over_40=True,
                 contact_frames=0, max_speed_rad_s=43),
            dict(clip="walk_1", frames=12, no_foot_contact=True, speed_over_40=False,
                 contact_frames=0, max_speed_rad_s=40),
        ]
        if change:
            rows[0].update(change)
        if duplicate:
            rows.append(rows[0])
        if truncate:
            rows.pop()
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    @patch.object(audit, "REVIEW_COUNTS", dict(no_foot_contact=2, speed_over_40=2, union=3))
    def test_review_partition_and_unchanged_standard(self):
        review = self.make_review()
        baseline = audit.audit(self.run, self.run / "original")
        with patch("sys.argv", ["audit", str(self.run), "--review-csv", str(review)]), \
                redirect_stdout(io.StringIO()):
            audit.main()
        result = read(self.run / "full-audit.json")
        self.assertEqual(result["review_csv_sha256"], hashlib.sha256(review.read_bytes()).hexdigest())
        self.assertEqual(result["review_overlap"], 1)
        self.assertEqual(result["best_step"], baseline["best_step"])
        self.assertEqual(result["comparisons"], baseline["comparisons"])
        for step, item in result["candidates"].items():
            groups = item.pop("review_groups")
            self.assertEqual(item, baseline["candidates"][step])
            self.assertEqual((self.run / item["failures_csv"]).read_bytes(),
                             (self.run / "original" / item["failures_csv"]).read_bytes())
            self.assertEqual({key: g["clips"] for key, g in groups.items()},
                             dict(no_foot_contact=2, speed_over_40=2, union=3, complement=1))
            self.assertEqual(groups["union"]["failed"] + groups["complement"]["failed"], item["failed"])
            self.assertEqual(groups["no_foot_contact"]["failed"], int(step == "28000"))
            self.assertEqual(groups["speed_over_40"]["failed"], int(step in ("32000", "40000")))
            self.assertAlmostEqual(groups["union"]["normalized_return"], .8 if step == "60000" else 1.4 / 3)
            self.assertAlmostEqual(groups["union"]["body_pos"], .05)
            self.assertAlmostEqual(groups["complement"]["joint_pos"], .6)

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    @patch.object(audit, "REVIEW_COUNTS", dict(no_foot_contact=2, speed_over_40=2, union=3))
    def test_reject_invalid_review(self):
        for change in (dict(clip="other"), dict(frames=13), dict(frames="12.0"),
                       dict(no_foot_contact="false"), dict(speed_over_40=1), dict(speed_over_40=""),
                       dict(contact_frames=0), dict(max_speed_rad_s=40), dict(max_speed_rad_s="nan"),
                       dict(speed_over_40=False, max_speed_rad_s=40)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.audit(self.run, review_csv=self.make_review(change))
        for options in [dict(duplicate=True), dict(truncate=True)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                audit.audit(self.run, review_csv=self.make_review(**options))
        review = self.make_review()
        for header in ["clip,frames,no_foot_contact", "clip,clip,frames,no_foot_contact,speed_over_40"]:
            review.write_text(header + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "表头"):
                audit.audit(self.run, review_csv=review)
        self.assertFalse(list(self.run.glob("full-*")))

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_invalid_summary(self):
        path = self.folders[40000] / "summary.json"
        original = read(path)
        for key, value in [("training_list_checked", False), ("split", "sample"), ("mode", "push"),
                           ("solver_iterations", 10), ("snapshot", "it0060000.pt"), ("step", 32000),
                           ("evaluation_id", "other"), ("dataset_sha256", "b" * 64),
                           ("clips", 3), ("failed", 0), ("snapshot_sha256", "c" * 64)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                write(path, {**original, key: value})
                audit.audit(self.run)
        self.assertFalse(list(self.run.glob("full-*")))

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_incomplete_or_changed_clips(self):
        path = self.folders[40000] / "per_clip.json"
        original = read(path)
        for changes in [{"clip": "walk_1"}, {"clip": "other"}, {"frames": 13}, {"wm_windows": 4}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                rows = original.copy()
                rows[2] = {**rows[2], **changes}
                write(path, rows)
                audit.audit(self.run)
        write(path, original[:-1])
        with self.assertRaisesRegex(ValueError, "重算"):
            audit.audit(self.run)
        self.assertFalse(list(self.run.glob("full-*")))

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_wrong_best_index(self):
        best = read(self.index)
        for invalid in [read(self.folders[40000] / "summary.json"),
                        dict(best, evaluation_id="fake"), dict(best, best=False)]:
            write(self.index, invalid)
            with self.assertRaisesRegex(ValueError, "最佳索引"):
                audit.audit(self.run)
        self.assertFalse(list(self.run.glob("full-*")))

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_changed_snapshot(self):
        for path in (self.folders[60000] / "snapshot.pt", self.run / "snapshots" / "it0032000.pt"):
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, path.parent.name):
                audit.audit(self.run)
        self.assertFalse(list(self.run.glob("full-*")))

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_missing_or_duplicate_result(self):
        extra = self.folders[32000].with_name("it0032000-full-clean-extra")
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "2 份"):
            audit.audit(self.run)
        extra.rmdir()
        self.folders[32000].rename(self.run / "unused")
        with self.assertRaisesRegex(ValueError, "0 份"):
            audit.audit(self.run)

    @patch.object(audit, "EXPECTED_CLIPS", 4)
    def test_keep_existing_outputs_and_rollback(self):
        old = self.run / "full-failures-60000.csv"
        old.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            audit.audit(self.run)
        self.assertEqual(old.read_bytes(), b"existing")
        self.assertEqual(list(self.run.glob("full-*")), [old])
        out = self.run / "new"
        with patch.object(audit.shutil, "copyfileobj", side_effect=[None, OSError("full")]), \
                self.assertRaises(OSError):
            audit.audit(self.run, out)
        self.assertFalse(list(out.iterdir()))


if __name__ == "__main__":
    unittest.main()
