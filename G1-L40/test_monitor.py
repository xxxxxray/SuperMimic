"""Run with the project Python. Does not import a trainer or create an optimizer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from dashboard import scan
from monitor import Capture, Monitor
from assessment import Assessments
from schedule_g1 import MILESTONES, MAX_ROUNDS, planned_rounds


class MonitorTests(unittest.TestCase):
    def test_world_throughput_resources_and_best(self):
        with TemporaryDirectory() as tmp, patch("monitor.resources_g1.sample") as sample:
            folder = Path(tmp)
            cfg = dict(env_cfg=dict(scene=dict(num_envs=2048)), runner_cfg=dict(world_size=4))
            (folder / "run_config.json").write_text(json.dumps(cfg))
            sample.side_effect = [
                {"gpu3_mem_gib": 28, "shm_percent": 50, "root_disk_used_gib": 7},
                {"gpu3_mem_gib": 21, "disk_percent": 75, "ram_percent": 29},
            ]
            writer = SummaryWriter(tmp)
            mon = Monitor(folder, "G1", writer, last=10000, world_size=4)
            ev = folder / "evaluations" / "it0001000"
            ev.mkdir(parents=True)
            summary = dict(step=1000, split="full", mode="clean", dataset_sha256="a"*64,
                           success_rate=.8, failed=10, normalized_return=.9,
                           training_list_checked=True, best=True)
            (ev / "summary.json").write_text(json.dumps(summary))
            mon.start, mon.elapsed_base = 10, 20
            with patch("monitor.time.monotonic", return_value=11):
                mon.write({"Perf/total_fps": 512, "Metrics/motion/error_body_pos": .023}, 1000, 8)
            with patch("monitor.time.monotonic", return_value=13):
                mon.write({"Perf/total_fps": 1, "Loss/state": .25, "Policy/value_function": .9,
                           "Policy/grad_norm": .3, "Perf/actor_lr": .0004}, 1010, 10)
            mon.close()
            one, two = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
            self.assertNotIn("global_fps", one)
            self.assertEqual((one["stage"], two["stage"]), (1, 2))
            self.assertEqual((one["shm_percent"], one["root_disk_used_gib"]), (50, 7))
            self.assertEqual(two["global_fps"], 40960)
            self.assertEqual(two["fps"], 1)
            self.assertEqual(two["elapsed_s"], 23)
            self.assertEqual((two["gpu3_peak_gib"], two["gpu3_mem_gib"]), (28, 21))
            self.assertEqual((two["wm_loss"], two["value_loss"], two["grad_norm"]), (.25, .9, .3))
            event = EventAccumulator(tmp).Reload()
            self.assertEqual(event.Scalars("历史最佳/入选轮次")[0].value, 1000)
            self.assertEqual(event.Scalars("历史最佳/失败动作数")[0].value, 10)
            self.assertEqual(event.Scalars("性能/整机每秒环境步数")[0].value, 40960)

    def test_round_cap_and_stage_lengths(self):
        self.assertEqual(MILESTONES, (1000, 10000, 40000, 60000))
        self.assertEqual(MAX_ROUNDS, 60000)
        segments = [planned_rounds(end, start)
                    for start, end in zip((0, *MILESTONES), MILESTONES)]
        self.assertEqual(list(map(len, segments)), [1000, 9000, 30000, 20000])
        self.assertEqual([x for segment in segments for x in segment], list(range(1, 60001)))
        for target, done in [(0,0), (60001,0), (60000,60000), (1000,1001), (60000,-1)]:
            with self.assertRaises(ValueError):
                planned_rounds(target, done)
        with patch.dict("os.environ", VIDEO_FIRST="1000", VIDEO_EVERY="4000", VIDEO_SECONDS="10"):
            cap = Capture(".", "G1", 50, 60000)
            self.assertEqual(cap.markers, {1000, 10000, *range(4000, 60001, 4000)})

    def test_independent_reports_and_progress(self):
        with TemporaryDirectory() as tmp, patch("monitor.resources_g1.sample", return_value={"gpu3_util": 25}):
            folder = Path(tmp)
            mon = Monitor(folder, "G1", SummaryWriter(tmp), last=99, world_size=4)
            for i in (1, 2):
                target = folder/"evaluations"/f"it{i}"
                target.mkdir(parents=True)
                data = dict(step=i, dataset_sha256="demo", split="sample", mode="clean",
                            normalized_return=1-i/10, success_rate=.5, failed=5,
                            body_pos=.01, joint_pos=.03)
                (target/"summary.json").write_text(json.dumps(data))
            mon.write({"Perf/actor_lr":.0002, "Policy/loss":-.2}, 10, 1.)
            mon.write({"Loss/wm_grad_norm":1.2}, 99, 2.)
            mon.close()
            logs = [json.loads(x) for x in (folder/"metrics.jsonl").read_text().splitlines()]
            self.assertEqual(logs[0]["gpu3_util"], 25)
            self.assertEqual(logs[0]["policy_loss"], -.2)
            self.assertAlmostEqual(logs[0]["progress"], 1000/99)
            self.assertEqual(logs[1]["progress"], 100)
            self.assertEqual(logs[1]["eta_s"], 0)
            event = EventAccumulator(tmp).Reload()
            self.assertEqual(len(event.Scalars("评测/抽样/无扰动/成功率百分比")), 2)
            self.assertIn("警报/回报下降/text_summary", event.Tags()["tensors"])

    def test_evaluation_schedule_without_processes(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", EVAL_GPU="3", MOTION="demo",
                WORLD_SIZE="4", EVAL_INTERVAL="4000", FULL_EVAL_INTERVAL="40000"), \
                patch("assessment.subprocess.Popen") as proc:
            proc.return_value.poll.return_value = 0
            proc.return_value.wait.return_value = 0
            ev = Assessments(60000, 129543)
            for step in (1000, 4000, 10000, 40000, 60000):
                ev.on_snapshot(Path(tmp), Path(f"it{step:07d}.pt"), step)
            self.assertEqual(proc.call_count, 4)
            ev.finish(True)
            calls = proc.call_args_list
            self.assertEqual(len(calls), 5)
            for call in calls[:3]:
                self.assertIn("sample", call.args[0])
            self.assertNotIn("WORLD_SIZE", calls[0].kwargs["env"])
            for call in calls[3:]:
                self.assertIn("full", call.args[0])
                self.assertIn("--train-motion-file", call.args[0])

    def test_busy_evaluator_preserves_milestones(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", EVAL_GPU="3", MOTION="demo",
                EVAL_INTERVAL="4000", FULL_EVAL_INTERVAL="0"), patch("assessment.subprocess.Popen") as proc:
            proc.return_value.poll.return_value = None
            proc.return_value.wait.return_value = 0
            ev = Assessments(MAX_ROUNDS, 129543)
            for step in (1000, 4000, 10000, 40000, 60000):
                ev.on_snapshot(Path(tmp), Path(f"it{step:07d}.pt"), step)
            self.assertEqual(proc.call_count, 1)
            ev.finish(True)
            self.assertEqual(len(proc.call_args_list), 4)
            for call, step in zip(proc.call_args_list, MILESTONES):
                self.assertIn(f"it{step:07d}.pt", call.args[0])
                self.assertIn("full" if step >= 40000 else "sample", call.args[0])

    def test_paired_reference(self):
        model = SimpleNamespace(njnt=30, jnt_qposadr=[0]+list(range(7,36)),
                                joint=lambda i: SimpleNamespace(name=f"robot/j{i}"))
        env = SimpleNamespace(sim=SimpleNamespace(mj_model=model, data=SimpleNamespace(
            qpos=torch.zeros((2,36)))), reset_buf=torch.tensor([False,False]),
            scene=SimpleNamespace(env_origins=torch.ones((2,3))))
        motion = SimpleNamespace(fk=SimpleNamespace(joint_names=[f"j{i}" for i in range(29,0,-1)]),
                                 motion_ends=torch.tensor([2,4]), motion_names=["a","b"],
                                 root_pos_w=torch.ones(4,3), root_quat_w=torch.ones(4,4),
                                 joint_pos=torch.arange(29).repeat(4,1))
        command = SimpleNamespace(motion=motion, time_steps=torch.zeros(1,dtype=torch.long))
        with TemporaryDirectory() as tmp, patch("mujoco.mj_saveModel"), \
                patch("monitor.subprocess.Popen") as popen:
            popen.return_value.poll.return_value = 0
            cap = Capture(tmp, "G1", 50, 3)
            for i in range(4):
                command.time_steps[0] = i
                cap.take(i, env, command)
            with np.load(Path(tmp)/"videos/G1_it0000003.npz") as trace:
                self.assertEqual(trace["motion_name"].tolist(), ["a","a","b","b"])
                self.assertEqual(trace["reference_qpos"][0,7], 28)
                self.assertEqual(trace["reference_qpos"][0,0], 2)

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
