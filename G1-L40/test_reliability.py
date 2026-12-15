"""CPU-only tests for the checkpoint format. No trainer, environment or optimizer."""
from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from dataclasses import make_dataclass
import io
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch

import numpy as np
import torch

import reliability as rel


class State:
    """Small stand-in for an object's state_dict/load_state_dict protocol."""

    def __init__(self, tensor):
        self.value = tensor

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, d):
        self.value.copy_(d["value"])


def fixture():
    def fields(names):
        return Box(**{n: torch.tensor([1., 2.]) for n in names.split()})

    buf = Box(_step=2, num_transitions=4, buffer_size=4, _storage={
        "state": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        "terminated": torch.zeros((2, 4), dtype=torch.bool),
        "motion_time": torch.arange(8, dtype=torch.int64).reshape(2, 4),
    })
    cmd = fields("time_steps time_left command_counter bin_failed_count _current_bin_failed "
                 "_external_probs _body_pos_w _body_quat_w _body_lin_vel_w _body_ang_vel_w "
                 "body_pos_relative_w body_quat_relative_w")
    cmd.metrics = {"error": torch.tensor([0.4, 0.8])}
    sampler = fields("value count effort _frames _rewards _terminated _clip_end _timed_out")
    sampler._step = 3
    env = fields("episode_length_buf _manual_reset_pending")
    env.sim = Box(model=fields("body_ipos geom_friction"),
                  data=fields("qpos qvel ctrl time qacc_warmstart"),
                  recompute_constants=lambda _: None, forward=lambda: None, sense=lambda: None)
    env._sim_step_counter, env.common_step_counter = 24, 6
    env.scene = {"robot": Box(data=fields("encoder_bias"))}
    env.action_manager = fields("_action _prev_action _prev_prev_action")
    env.reward_manager = Box(_episode_sums={"r": torch.ones(2)})
    env.termination_manager = fields("_truncated_buf _terminated_buf")
    env.termination_manager._term_dones = {"done": torch.zeros(2, dtype=torch.bool)}
    env.observation_manager = Box(_obs_buffer={"actor": torch.tensor([100.])})
    logger = fields("cur_reward_sum cur_episode_length")
    logger.tot_timesteps, logger.tot_time = 12, 3.2
    logger.rewbuffer, logger.lenbuffer = deque([1.]), deque([2.])
    wm = State(torch.tensor([7.]))
    fake_opt_state = State(torch.tensor([42.]))
    fake_opt_state.param_groups = [{"lr_t": torch.tensor(0.002), "lr": 0.001}]
    return Box(cfg=Box(rank=0, world_size=1, max_iterations=20), _is_main=True,
               _iteration=4, device="cpu", _pending_norm_updates=[],
               env=Box(unwrapped=env), replay_buffer=buf, _sampler=sampler, motion_cmd=cmd,
               logger=logger, _sim_history=torch.ones((2, 3, 2)),
               _wm=Box(bundle=wm.state_dict, load_bundle=wm.load_state_dict),
               _all_optimizers=lambda: [fake_opt_state], motion=Box(time_step_total=20000),
               _representation=Box(actor_obs_mode="proprio"),
               policy_learner=Box(actor=State(torch.tensor([0.1, 0.2])),
                                  critic=State(torch.tensor([0.3, 0.4]))))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.run, self.root = folder / "log", folder / "states"
        self.run.mkdir()
        self.root.mkdir()
        self.r = fixture()
        self.ratio = Box(_prev=3.75)
        self.cfg = rel.Settings(min_free_gib=0.001, state_keep=2,
                                snapshot_keep=1, milestones=(5,))
        self.fingerprint = {"task": "G1"}
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def save(self):
        rel._save_full(self.r, self.run, self.root, self.fingerprint, self.ratio, self.cfg, 3.7)

    def test_record_setup(self):
        path = self.run / "run_config.json"
        rel._json(path, {"runner_cfg": {"lr": 0.0002}})
        self.r._motion_sha256 = "b" * 64
        self.r.env.num_envs = 512
        self.r.env.unwrapped.sim.mj_model = Box(opt=Box(iterations=10))
        rel._record_setup(self.r, self.run)
        config = rel._read_json(path)
        self.assertEqual(config["runner_cfg"]["lr"], .0002)
        self.assertEqual(config["local"]["num_envs"], 512)
        self.assertEqual(config["local"]["motion_sha256"], "b" * 64)

    def test_round_trip_tensors_cursors_and_rng(self):
        self.save()
        expected = random.random(), float(np.random.rand()), torch.rand(1).item()
        runner = fixture()
        for t in rel._walk([rel._live_state(runner), rel._shared(runner)]):
            t.zero_()
        runner.logger.rewbuffer.clear()
        runner.logger.lenbuffer.clear()
        runner._sampler._step = runner.replay_buffer._step = 0
        ratio = Box(_prev=None)
        api = Box(RecomputeLevel=Box(set_const=1))
        with patch.dict(sys.modules, {"mjlab.managers.event_manager": api}):
            completed, elapsed, _ = rel._resume(runner, self.run, self.fingerprint, ratio)
        self.assertEqual((completed, elapsed, ratio._prev), (5, 3.7, 3.75))
        self.assertEqual(rel.planned_rounds(20, completed).start, 6)
        self.assertEqual((runner._sampler._step, runner.replay_buffer._step), (3, 2))
        self.assertEqual(list(runner.logger.rewbuffer), [1.])
        self.assertEqual(expected, (random.random(), float(np.random.rand()), torch.rand(1).item()))
        for access in (rel._live_state, rel._shared):
            for a, b in zip(rel._walk(access(runner)), rel._walk(access(self.r)), strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_incomplete_or_corrupt_state_rejected(self):
        self.save()
        folder, info = rel._resolve(self.run, self.fingerprint, 1)
        with self.assertRaisesRegex(ValueError, "configuration"):
            rel._resolve(folder, {"task": "other"}, 1)
        with self.assertRaisesRegex(ValueError, "rank set"):
            rel._resolve(folder, self.fingerprint, 2)
        part = folder / "rank-0.pt"
        with part.open("r+b") as stream:
            stream.write(b"bad")
        with self.assertRaisesRegex(ValueError, "integrity"):
            rel._read_bundle(part, info["files"][part.name])
        part.unlink()
        with self.assertRaisesRegex(ValueError, "rank set"):
            rel._resolve(self.run, self.fingerprint, 1)

    def test_failed_generation_preserves_last_committed_state(self):
        self.save()
        self.r._iteration = 5
        with patch.object(rel, "_bundle_file", side_effect=OSError(28, "disk full")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(rel._resolve(self.run, self.fingerprint, 1)[1]["iteration"], 5)
        self.assertEqual([p.name for p in self.root.iterdir()], ["it0000005"])
        self.save()
        self.r._iteration = 6
        self.save()
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["it0000006", "it0000007"])

    def test_corrupt_replay_cannot_advance_recovery_pointer(self):
        self.save()
        self.r._iteration = 5
        self.r.replay_buffer._storage["state"][0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            self.save()
        self.assertEqual(rel._resolve(self.run, self.fingerprint, 1)[1]["iteration"], 5)
        self.assertEqual([p.name for p in self.root.iterdir()], ["it0000005"])

    def test_fingerprint_validates_actual_motion_order_and_hyperparameters(self):
        r = self.r
        r.task_id = "SuperMimic-GenCoord-G1"
        r.env.num_envs = 2
        r.env.unwrapped.step_dt = 0.02
        r.env.unwrapped.cfg = Box(decimation=4, seed=0)
        r.env.unwrapped.sim.mj_model = Box(opt=Box(iterations=20))
        r.motion.fk = Box(joint_names=["hip"])
        r.motion_cmd.cfg = Box(body_names=["torso"])
        r.cfg = make_dataclass("Config", ["rank", "max_iterations", "lr"])(0, 20, 0.001)
        for field in ("motion_ends", "root_pos_w", "root_quat_w", "root_lin_vel_w",
                      "root_ang_vel_w", "joint_pos", "joint_vel"):
            setattr(r.motion, field, torch.arange(2))
        original = rel._fingerprint(r)
        r.cfg.rank, r.cfg.max_iterations = 1, 100
        self.assertNotEqual(rel._fingerprint(r), original)
        r.env.unwrapped.cfg.seed = 1
        self.assertEqual(rel._fingerprint(r), original)
        r.env.unwrapped.sim.mj_model.opt.iterations = 10
        self.assertNotEqual(rel._fingerprint(r), original)
        r.env.unwrapped.sim.mj_model.opt.iterations = 20
        r.cfg.lr = 0.002
        self.assertNotEqual(rel._fingerprint(r), original)
        r.cfg.lr = 0.001
        r.motion.joint_pos = r.motion.joint_pos.flip(0)
        self.assertNotEqual(rel._fingerprint(r), original)

    def test_latest_milestones_and_best_are_independent(self):
        def hook(run, snapshot, step):
            self.assertEqual(rel._read_json(run / "latest.json")["iteration"], step)
            self.assertEqual(torch.load(snapshot, weights_only=True)["iteration"], step)
            self.calls.append(step)
            torch.rand(2)

        self.calls = []
        self.r.on_snapshot = hook
        initial_rng = torch.get_rng_state()
        best = self.run / "best.pt"
        best.write_bytes(b"validated")
        for iteration in range(5, 8):
            self.r._iteration = iteration - 1
            rel._publish(self.r, self.run, self.cfg, 4.1)
        self.assertEqual(self.calls, [5, 6, 7])
        self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))
        self.assertEqual(best.read_bytes(), b"validated")
        snaps = sorted(p.name for p in (self.run / "snapshots").iterdir())
        self.assertEqual(snaps, ["it0000005.pt", "it0000007.pt"])

    def test_60k_checkpoint_labels_retention_and_stop(self):
        cfg = rel.Settings(snapshot_keep=1, min_free_gib=.001)
        for done in (1000, 4000, 10000, 12000, 40000, 44000, 60000):
            self.r._iteration = done - 1
            rel._publish(self.r, self.run, cfg, 1.0)
        expected = {f"it{n:07d}.pt" for n in (1000, 10000, 40000, 44000, 60000)}
        self.assertEqual({p.name for p in (self.run/"snapshots").glob("*.pt")}, expected)
        self.assertEqual(rel._read_json(self.run/"latest.json")["iteration"], 60000)
        self.save()
        self.r.cfg.max_iterations = 60000
        self.assertEqual(rel._read_json(self.run/"recovery.json")["iteration"], 60000)
        with self.assertRaises(ValueError):
            rel._resume(self.r, self.run, self.fingerprint, self.ratio)

    def test_finite_and_gradient_guards(self):
        probe = rel._Probe(self.r)
        probe.stats.copy_(torch.tensor([1., 2., 3., -0.7, 1.]))
        stats = {}
        probe.record(stats)
        self.assertAlmostEqual(float(stats["Policy/loss"]), -0.7)
        with self.assertRaisesRegex(FloatingPointError, "explosion"):
            probe.verify(2.5)
        probe.check_values([torch.tensor(float("nan"))])
        with self.assertRaisesRegex(FloatingPointError, "NaN"):
            probe.verify(4.0)
        self.r.policy_learner.critic.value[0] = float("inf")
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            rel._assert_synced(self.r)

    def test_peer_divergence_or_write_error_propagates(self):
        with patch.object(rel, "_gather", return_value=[(None, "abc"), (None, "def")]):
            with self.assertRaisesRegex(RuntimeError, "DIVERGED"):
                rel._assert_synced(self.r)
        with patch.object(rel, "_gather", return_value=[(None, None), ("disk_full", None)]):
            with self.assertRaisesRegex(RuntimeError, "rank 1"):
                rel._phase(0, lambda: None)
        self.assertEqual(rel._error_kind(RuntimeError("CUDA out of memory")), "oom")
        with self.assertRaises(OSError):
            rel._room(self.root, 1 << 62, 0.01)

    def test_atomic_update_and_settings(self):
        destination = self.run / "pointer"
        destination.write_bytes(b"old")

        def fail(stream):
            stream.write(b"bad")
            raise ValueError("write aborted")

        with self.assertRaises(ValueError):
            rel._atomic(destination, fail)
        self.assertEqual(destination.read_bytes(), b"old")
        with patch.dict(os.environ, {"STATE_KEEP": "0"}, clear=True):
            with self.assertRaises(ValueError):
                rel.Settings.read()
        with patch.dict(os.environ, {"MILESTONES": "500,800", "EVAL_INTERVAL": "0"}, clear=True):
            self.assertEqual(rel.Settings.read().milestones, (500, 800, *rel.MILESTONES))


if __name__ == "__main__":
    unittest.main()
