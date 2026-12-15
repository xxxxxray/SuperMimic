"""Pure synthetic stage logs only."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stage_summary_g1 import main, summarize


class StageReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(local=dict(num_envs=2048, world_size=4, gpus="0,1,2,3"),
                           runner_cfg=dict(world_size=4, max_iterations=60000, log_interval=10),
                           env_cfg=dict(scene=dict(num_envs=2048)))
        self.rows = [dict(step=s, elapsed_s=100 + s / 4, robot="G1", fps=1,
                          reward=s, grad_norm=2.5, policy_loss=-.2, wm_loss=.33,
                          gpu3_util=80, gpu3_peak_gib=44, gpu3_mem_gib=36 if s <= 1000 else 20)
                     for s in (1, *range(10, 10001, 10))]
        self.save()

    def save(self, suffix=""):
        (self.root / "run_config.json").write_text(json.dumps(self.config))
        (self.root / "metrics.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows) + suffix)

    def test_opening_and_eta(self):
        report = summarize(self.root, 1000, price=3.6)
        self.assertEqual(report["stage_time"]["seconds"], 350)
        self.assertAlmostEqual(report["stage_time"]["gpu_hours"], 350*4/3600)
        self.assertAlmostEqual(report["stage_time"]["cost"], .35)
        self.assertEqual(report["opening"]["seconds"], 150)
        self.assertEqual(report["recent"]["env_steps_per_s"], 32768)
        self.assertEqual(report["remaining_s"], 59000/4)
        self.assertEqual(report["eta_seconds"]["10000"], 2250)
        self.assertEqual(report["metrics"]["reward"]["last_mean"], 905)
        self.assertEqual(report["metrics"]["grad_norm"]["stage_max"], 2.5)
        self.assertIsNone(report["metrics"]["value_loss"]["first_mean"])
        self.assertIsNone(report["gpus"]["1"]["mean_util"])

    def test_later_cut_and_json(self):
        self.save('{"step":10001')
        with patch("sys.argv", ["tool", "--run-dir", str(self.root), "--end", "10000", "--json"]), \
                redirect_stdout(io.StringIO()) as output:
            main()
        report = json.loads(output.getvalue())
        current = report["stage_time"]
        self.assertEqual((current["start"], current["end"], current["rounds"]), (1001, 10000, 9000))
        self.assertEqual(current["seconds"], 2250)
        self.assertEqual(report["cumulative"]["seconds"], 2600)
        self.assertIsNone(current["cost"])
        self.assertEqual(report["gpus"]["3"]["peak_gib"], 20)
        self.assertEqual(report["gpus"]["3"]["mean_util"], 80)
        self.assertEqual(report["last_window"], [9510, 10000])

    def test_missing_cut_or_invalid_clock(self):
        with self.assertRaises(ValueError):
            summarize(self.root, 40000)
        del self.rows[100]
        self.save()
        with self.assertRaises(ValueError):
            summarize(self.root, 10000)
        self.rows[7]["elapsed_s"] = 0
        self.save()
        with self.assertRaises(ValueError):
            summarize(self.root, 1000)

    def test_quality_flags_and_bad_config(self):
        self.rows[0].update(wm_loss=float("inf"), gpu3_util=150)
        self.rows[1]["wm_loss"] = None
        self.save()
        report = summarize(self.root, 1000)
        self.assertEqual(report["invalid"], {"wm_loss": 1, "gpu3_util": 1})
        self.assertEqual(report["metrics"]["wm_loss"]["first_n"], 19)
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            summarize(self.root, 1000, price=-1)
        self.config["local"]["world_size"] = 2
        self.save()
        with self.assertRaises(ValueError):
            summarize(self.root, 1000)

    def test_cap(self):
        self.rows = [dict(step=s, elapsed_s=s/2, robot="G1") for s in range(40000, 60001, 10)]
        self.save()
        report = summarize(self.root, 60000)
        self.assertEqual(report["remaining_s"], 0)
        self.assertEqual(report["eta_seconds"], {})
        self.assertEqual(report["stage_time"]["rounds"], 20000)

    def test_third_stage_chinese_and_sparse_records(self):
        self.rows = [dict(step=s, elapsed_s=s/2, robot="G1")
                     for s in range(10000, 40001, 10) if s != 16000]
        self.save()
        with patch("sys.argv", ["tool", "--run-dir", str(self.root), "--end", "40000"]), \
                redirect_stdout(io.StringIO()) as output:
            main()
        for phrase in ("本阶段 10001–40000 轮", "估算费用 —", "缺少 1 个常规日志点",
                       "到第 60000 轮预计还需", "平均利用率 —%"):
            self.assertIn(phrase, output.getvalue())


if __name__ == "__main__":
    unittest.main()
