"""纯标准库合成归档测试，不访问真实实验目录。"""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import offline_report_g1 as report


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def checksum(data):
    return sha256(data).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for k, value in attrs:
            if k in ("href", "src"):
                self.hrefs.append(value)
            if k == "id":
                self.ids.add(value)


class OfflineReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "归档"
        self.out = self.root / "实验报告.html"
        self.index = self.root / "best" / ("b"*64 + ".json")
        write(self.root / "run_config.json", dict(local=dict(
            world_size=4, num_envs=2048, solver_iterations=20, launcher_sha="x",
            motion_sha256="d"*64)))
        for n, start in zip(report.STAGES, (0, *report.STAGES[:-1])):
            def period(steps):
                return dict(start=n-steps+1, end=n, seconds=steps/5, gpu_hours=steps/4500,
                            cost=steps/1800, env_steps_per_s=40960, iter_s=.2)
            write(self.root / f"stage-{n}.json", dict(
                stage_time=period(n-start), cumulative=period(n), cards=4, envs_per_card=2048,
                run="test<script>", price_per_machine_hour=10))
        for n in report.SAMPLES:
            self.add(n)
            movie = self.root / report.video(n)
            movie.parent.mkdir(exist_ok=True)
            movie.write_bytes(b"test")

    def add(self, step, split="sample", mode="clean", score=None):
        name = f"it{step:07d}-{split}-{mode}-abc123"
        snap = f"it{step:07d}.pt"
        clips, h = {"sample": (64, "a"), "full": (129543, "b"), "unseen": (40, "c")}[split]
        if score is None:
            score = .95 if step == 28000 else .85
        row = dict(evaluation_id=name, step=step, robot="G1", snapshot=snap,
                   snapshot_sha256=checksum(snap.encode()), split=split, mode=mode,
                   solver_iterations=20, dataset_sha256=h*64, training_list_checked=split!="sample",
                   clips=clips, failed=0, success_rate=1., normalized_return=score,
                   body_pos=1-score, joint_pos=.3, wm_mse8=.01, best=split=="full" and step==28000,
                   pushed=40 if mode=="push" else 0, push_speed=1)
        folder = self.root / report.evaluation(row)
        if step in report.STAGES:
            row["video_suite_sha256"] = "e"*64
        write(folder / "summary.json", row)
        (folder / "clip.mp4").write_bytes(b"test")
        if row["best"]:
            write(self.index, row)
            (folder / "snapshot.pt").write_bytes(snap.encode())
        return row

    def all_full(self):
        return [self.add(n, "full") for n in report.FULL][0]

    def test_only_local_links_no_overwrite(self):
        report.generate(self.root, self.out)
        html = self.out.read_text(encoding="utf-8")
        parser = Links()
        parser.feed(html)
        for href in parser.hrefs:
            if href.startswith("#"):
                self.assertIn(href[1:], parser.ids)
            else:
                self.assertFalse(":" in href or href.startswith("/"))
                self.assertTrue((self.root / href).is_file())
        self.assertTrue(all(report.video(n) in parser.hrefs for n in report.SAMPLES))
        self.assertIn("全量选优待核验", html)
        self.assertIn("后期跟踪精度下降", html)
        self.assertIn("test&lt;script&gt;", html)
        self.assertNotIn("test<script>", html)
        with self.assertRaises(FileExistsError):
            report.generate(self.root, self.out)
        self.assertEqual(self.out.read_text(encoding="utf-8"), html)
        with self.assertRaises(ValueError):
            report.generate(self.root, self.root.parent / self.out.name)

    def test_pending_until_all_four_and_index_agree(self):
        for n in report.FULL[:-1]:
            self.add(n, "full")
        self.assertIsNone(report.Archive(self.root).winner)
        self.add(report.FULL[-1], "full")
        original = report.read(self.index)
        self.assertEqual(report.Archive(self.root).winner, original)
        write(self.index, dict(original, normalized_return=.999))
        self.assertIsNone(report.Archive(self.root).winner)
        self.index.unlink()
        self.assertIsNone(report.Archive(self.root).winner)

    def test_detect_wrong_rank_or_digest(self):
        self.all_full()
        other = self.add(32000, "full", score=.98)
        self.assertIsNone(report.Archive(self.root).winner)
        for change in (dict(training_list_checked=False), dict(dataset_sha256="0"*64),
                       dict(snapshot_sha256="1"*64), dict(clips=5), dict(solver_iterations=10)):
            row = dict(other, normalized_return=.83, **change)
            write(self.root / report.evaluation(row) / "summary.json", row)
            self.assertIsNone(report.Archive(self.root).winner)

    def test_best_snapshot_and_exports(self):
        row = self.all_full()
        folder = self.root / report.evaluation(row)
        dest = folder / "export"
        write(dest / "contract.json", dict(evaluation_id=row["evaluation_id"],
              snapshot_sha256=row["snapshot_sha256"], sha256={"actor.pt": checksum(b"actor")}))
        (dest / "actor.pt").write_bytes(b"actor")
        html = report.render(self.root)
        self.assertIn("全量选优已核验 · 28,000 轮", html)
        self.assertIn("export/actor.pt", html)
        (dest / "actor.pt").write_bytes(b"damaged")
        self.assertNotIn("export/actor.pt", report.render(self.root))
        (folder / "snapshot.pt").write_bytes(b"damaged")
        self.assertIn("全量选优待核验", report.render(self.root))

    def test_distinct_return_leader_and_packages(self):
        self.all_full()
        other = self.add(32000, "full", score=.96)
        other.update(failed=2, success_rate=1-2/129543)
        folder = self.root / report.evaluation(other)
        write(folder / "summary.json", other)
        write(folder / "export/contract.json", other)
        bundle = self.root / "G1-32000-推理包.zip"
        bundle.write_bytes(b"package")
        (self.root / (bundle.name + ".sha256")).write_text(checksum(b"package"), encoding="utf8")
        html = report.render(self.root)
        self.assertIn("正式入选第 28,000 轮", html)
        self.assertIn("最高回报 · 32,000 轮推理包", html)
        bundle.write_bytes(b"changed")
        self.assertNotIn("32,000 轮推理包", report.render(self.root))

    def test_mixed_sample_fingerprints_rejected(self):
        row = self.add(10000)
        write(self.root / report.evaluation(row) / "summary.json", dict(row, dataset_sha256="9"*64))
        with self.assertRaisesRegex(ValueError, "同一数据指纹"):
            report.render(self.root)

    def test_static_and_unseen(self):
        row = self.add(60000, "unseen", "push")
        for kind in ("control", "push"):
            path = self.root / f"extra-eval/static/it0060000-solver20-{kind}.json"
            write(path, dict(step=60000, solver_iterations=20, pushed=kind=="push", count=40,
                             seed=0, frequency=50, reference_sha256="d"*64,
                             snapshot_sha256=row["snapshot_sha256"], pre_speed_median=.71,
                             displacement_median_m=4.973, fell=2, settled=7))
        html = report.render(self.root)
        for item in ("+Y 1 m/s", "4.973", "7 / 40", "2 / 40", "solver20-push.json"):
            self.assertIn(item, html)


if __name__ == "__main__":
    unittest.main()
