"""Run with the project Python. Does not import a trainer or create an optimizer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from dashboard import scan
from monitor import Capture, Monitor


class MonitorTests(unittest.TestCase):
    def test_chinese_metrics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for run in ("demo", "repeat"):
                folder = root / "SuperMimic-GenCoord-G1" / run
                sink = Monitor(folder, "G1", SummaryWriter(str(folder)))
                sink.write({"Train/mean_reward": 3.0, "Policy/reward": 1.25,
                            "Metrics/motion/error_body_pos": 0.1,
                            "Metrics/motion/error_joint_pos": 0.2}, 20, 1.0)
                sink.close()
                event = EventAccumulator(str(folder)).Reload()
                self.assertEqual(event.Scalars("训练/平均回合回报")[0].step, 20)
            unrelated = root / "other" / "demo"
            unrelated.mkdir(parents=True)
            (unrelated / "metrics.jsonl").write_text('{"robot":"other","step":1}\n', encoding="utf-8")
            rows, clips = scan(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual({run["robot"] for run in rows}, {"G1"})
            self.assertEqual(rows[0]["rows"][0]["body_pos"], 0.1)
            self.assertFalse(clips)

    def test_recording_interval_and_resets(self):
        env = SimpleNamespace(sim=SimpleNamespace(mj_model=None, data=SimpleNamespace(
            qpos=torch.zeros((2, 36)))), reset_buf=torch.tensor([False, False]))
        with TemporaryDirectory() as tmp, patch("mujoco.mj_saveModel"), \
                patch("monitor.subprocess.Popen") as popen, \
                patch.dict("os.environ", VIDEO_FIRST="1000", VIDEO_EVERY="4000", VIDEO_SECONDS="10"):
            popen.return_value.poll.return_value = 0
            cap = Capture(tmp, "G1", 50, 4100)
            for step in range(4101):
                env.reset_buf[0] = (step == 725)
                cap.take(step, env)
            self.assertEqual(popen.call_count, 3)
            for step in (1000, 4000, 4100):
                with np.load(Path(tmp)/"videos"/f"G1_it{step:07d}.npz") as data:
                    self.assertEqual(data["qpos"].shape, (500, 36))
                    self.assertEqual(int(data["reset"].sum()), int(step == 1000))
                    np.testing.assert_array_equal(data["steps"], np.arange(step-499, step+1))


if __name__ == "__main__":
    unittest.main()
