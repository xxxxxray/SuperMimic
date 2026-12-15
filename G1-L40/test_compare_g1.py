"""Synthetic fixtures only. No training dependencies."""
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from compare_g1 import compare, main


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def log(self, n, seconds, *, envs=2048, digest="a", batch=2048, legacy=False):
        folder = self.root / str(n)
        folder.mkdir(exist_ok=True)
        rate = 2e-4 * math.sqrt(n)
        cfg = dict(
            runner_cfg=dict(world_size=n, run_name=folder.name,
                            wm=dict(horizon=8, batch_size=1024, lr=rate),
                            policy=dict(horizon=32, batch_size=batch, lr=rate)),
            env_cfg=dict(scene=dict(num_envs=envs), commands=dict(motion=dict(motion_file="sample"))),
        )
        if not legacy:
            cfg["local"] = dict(world_size=n, num_envs=envs, motion_sha256=digest,
                                gpus=",".join(map(str, range(n))), launcher_sha="abc")
        (folder / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        rows = [dict(step=s, elapsed_s=t, robot="G1", fps=9999999)
                for s, t in zip((0, 1000, 1500, 2000), (1, 100, 100+seconds/2, 100+seconds))]
        (folder / "metrics.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return folder

    def test_scaling_and_machine_cost(self):
        a, b, e, hashed, rows = compare(
            [self.log(4, 150), self.log(1, 100), self.log(2, 125)], prices={4: 12})
        self.assertEqual((a, b, e, hashed), (1000, 2000, 2048, True))
        self.assertEqual(rows[0]["speed"], 20480)
        self.assertIsNone(rows[0]["cost"])
        self.assertAlmostEqual(rows[1]["gain"], 1.6)
        self.assertAlmostEqual(rows[1]["efficiency"], 0.8)
        self.assertAlmostEqual(rows[2]["gpu_hours"], 1 / 6)
        self.assertAlmostEqual(rows[2]["cost"], 0.5)

    def test_reject_mismatches(self):
        one = self.log(1, 50)
        for change in (dict(batch=1024), dict(digest="b"), dict(envs=1024), dict(legacy=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare([one, self.log(2, 50, **change)])

    def test_missing_baseline_interval_and_bad_clock(self):
        two = self.log(2, 50)
        with self.assertRaises(ValueError):
            compare([two, self.log(4, 50)])
        with self.assertRaises(ValueError):
            compare([self.log(1, 50), two], end=1500)
        with self.assertRaises(ValueError):
            compare([self.log(1, -2), two])
        with self.assertRaises(ValueError):
            compare([self.log(1, 50), two], prices={1: float("nan")})

    def test_legacy_cli(self):
        folders = [str(self.log(n, 50, legacy=True)) for n in (1, 4)]
        with redirect_stdout(io.StringIO()) as output:
            main([*folders, "--price", "1=5", "--start", "0", "--end", "1500"])
        text = output.getvalue()
        for label in ("仅核对动作路径", "未提供整机报价", "区间费用", "0 → 1500"):
            self.assertIn(label, text)


if __name__ == "__main__":
    unittest.main()
