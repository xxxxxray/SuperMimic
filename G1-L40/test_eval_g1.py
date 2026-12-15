"""Small file-format and inference-only checks. No simulator or trainer starts."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import eval_g1 as ev


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_packed_and_split(self):
        names = [f"j{i}" for i in range(29)]
        ev.write_json(self.root / "joint_names.json", names)
        ev.write_json(self.root / "motion_names.json", ["a", "b"])
        np.save(self.root / "motion_ends.npy", [6, 10])
        fields = {k: np.zeros((10, w), np.float32) for k, w in ev.WIDTHS.items()}
        fields["root_quat_w"][:, 0] = 1
        fields["joint_pos"][:, 0] = np.arange(10)
        for k, x in fields.items():
            np.save(self.root / (k + ".npy"), x)
        lib = ev.Library(self.root)
        self.assertEqual(lib.indices(0), [1, 0])
        self.assertEqual(lib.indices(1), [0])
        self.assertEqual(lib.indices(1, "b"), [1])
        before = lib.motion_sha256()
        if importlib.util.find_spec("torch"):
            import torch
            from reliability import motion_digest
            tensors = SimpleNamespace(motion_ends=torch.tensor([6, 10]),
                                      **{k: torch.from_numpy(v) for k,v in fields.items()})
            self.assertEqual(before, motion_digest(tensors))
        fields["joint_pos"][0, 0] += 1
        altered = ev.Library(self.root)
        altered.fields["joint_pos"] = fields["joint_pos"]
        self.assertNotEqual(before, altered.motion_sha256())
        self.assertEqual(lib.clip(1)["joint_pos"][:, 0].tolist(), [6, 7, 8, 9])
        np.savez(self.root / "b.npz", joint_names=names, fps=50., **lib.clip(1))
        (self.root / "test.txt").write_text("b.npz\n", encoding="utf-8")
        np.testing.assert_equal(ev.Library(self.root / "test.txt").clip(0), lib.clip(1))
        for split, limit, training in [("full", 1, ["a", "b"]), ("full", 0, ["b"]),
                                       ("validation", 0, None), ("unseen", 0, ["a"])]:
            with self.assertRaises(ValueError):
                ev.check_split(split, limit, lib.names, training)
        ev.check_split("unseen", 0, lib.names, ["c"])

    @unittest.skipUnless(importlib.util.find_spec("filelock"), "filelock required")
    def test_best_keeps_older_winners(self):
        (self.root / "evaluations").mkdir()
        for i, (mode, split, rate, best) in enumerate([
                ("clean", "sample", 1., False), ("push", "full", 1., False),
                ("clean", "full", .5, True), ("clean", "full", .5, False),
                ("clean", "full", .6, True)]):
            tmp = self.root / "work"
            tmp.mkdir()
            (tmp / "snapshot.pt").write_text(str(i), encoding="utf-8")
            summary = dict(mode=mode, split=split, success_rate=rate, training_list_checked=True,
                           evaluation_id=str(i), dataset_sha256="a"*64, normalized_return=.6,
                           joint_pos=.21, body_pos=.03)
            out = ev.publish(self.root, tmp, summary)
            self.assertEqual((out / "snapshot.pt").is_file(), best)
        args = SimpleNamespace(evaluation="best", run_dir=self.root)
        self.assertEqual(ev.result_dir(args).name, "4")
        self.assertEqual((self.root / "evaluations/2/snapshot.pt").read_text(), "2")

    def test_wm_summary(self):
        row = dict(failed=False, normalized_return=.7, joint_pos=.2, body_pos=.03,
                   wm_mse8=None, wm_windows=0)
        self.assertIsNone(ev.summarize([row])["wm_mse8"])
        summary = ev.summarize([row, dict(row, wm_mse8=1., wm_windows=1),
                                dict(row, wm_mse8=3., wm_windows=3)])
        self.assertEqual(summary["wm_windows"], 4)
        self.assertEqual(summary["wm_mse8"], 2.5)

    def test_solver_and_optional_cuda_limit(self):
        cfg = SimpleNamespace(sim=SimpleNamespace(mujoco=SimpleNamespace(iterations=5)))
        self.assertEqual(ev.configure_solver(cfg, {}), 5)
        cfg_file = {"env_cfg": {"sim": {"mujoco": {"iterations": 10}}}}
        self.assertEqual(ev.configure_solver(cfg, cfg_file), 10)
        cfg_file["local"] = {"solver_iterations": 20}
        self.assertEqual(ev.configure_solver(cfg, cfg_file), 20)
        self.assertEqual(cfg.sim.mujoco.iterations, 20)
        fake = SimpleNamespace(device=lambda d: SimpleNamespace(type=d.split(":")[0]), cuda=Mock())
        with patch.dict(ev.os.environ, EVAL_CUDA_FRACTION="0.10"):
            self.assertIsNone(ev.limit_cuda(fake, "cpu"))
            self.assertEqual(ev.limit_cuda(fake, "cuda:0"), .1)
            fake.cuda.set_per_process_memory_fraction.assert_called_once_with(.1, device="cuda:0")
        with patch.dict(ev.os.environ, EVAL_CUDA_FRACTION="1.1"):
            with self.assertRaises(ValueError):
                ev.limit_cuda(fake, "cuda:0")

    def test_fixed_suite_across_stages(self):
        spec = Path(__file__).with_name("video_suite_g1.json")
        names = list(reversed(ev.read_json(spec).values()))
        data = {k: np.zeros((251, w), np.float32) for k, w in ev.WIDTHS.items()}
        data["root_quat_w"][:, 0] = 1
        lib = SimpleNamespace(names=names, clip=lambda i: data)
        for duration in range(10, 21):
            plan = ev.video_plan(lib, spec, duration)
            self.assertEqual(sum(s[3] for s in plan), 50 * duration)
            self.assertTrue(all(s[3] % 2 == 0 for s in plan))
        with self.assertRaises(ValueError):
            ev.video_plan(lib, spec, 9)
        plan = ev.video_plan(lib, spec, 16)
        self.assertEqual([s[0] for s in plan], ["walk", "run", "jump", "dance"])
        digest = None
        for step in (1000, 10000):
            out = self.root / str(step)
            out.mkdir()
            actual = np.arange(200 * 36).reshape(200, 36)
            traces = [(actual, actual + 1, False)] * 4
            if step == 1000:
                traces[0] = (actual[:5], actual[:5] + 1, True)
            current = ev.write_suite(out, step, plan, traces, ["j"])
            self.assertEqual(digest or current, current)
            digest = current
            with np.load(out / "clip.npz", allow_pickle=False) as trace:
                self.assertEqual(trace["kind"].item(), "eval")
                self.assertEqual(trace["qpos"].shape, (800, 36))
                np.testing.assert_equal(trace["reference_qpos"], trace["qpos"] + 1)
                np.testing.assert_equal(np.flatnonzero(trace["reset"]), [200, 400, 600])
                self.assertTrue((trace["steps"] == step).all())
                self.assertEqual(int(trace["frozen"].sum()), 195 if step == 1000 else 0)
                if step == 1000:
                    self.assertIn("失败定格", trace["motion_name"][5])
                    np.testing.assert_equal(trace["qpos"][199], actual[4])
                    np.testing.assert_equal(trace["qpos"][200], actual[0])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_suite_stops_at_reset_and_maps_joints(self):
        import torch
        names = [f"j{i}" for i in range(29)]
        model = SimpleNamespace(nq=36, njnt=30, jnt_qposadr=[0, *range(7, 36)],
                                joint=lambda i: SimpleNamespace(name="robot/" + names[-i]))
        qpos = torch.zeros(2, 36)
        manager = SimpleNamespace(compute=Mock())
        uw = SimpleNamespace(metrics_manager=manager, scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
                             sim=SimpleNamespace(mj_model=model, data=SimpleNamespace(qpos=qpos)))
        cmd = SimpleNamespace(device="cpu", motion=SimpleNamespace(fk=SimpleNamespace(joint_names=names)))
        clip = {key: np.zeros((8, w), np.float32) for key, w in ev.WIDTHS.items()}
        clip["root_quat_w"][:, 0] = 1
        clip["joint_pos"][:, 0] = np.arange(8)
        plan = [(key, key, clip, 4) for key in ev.VIDEO_LABELS]

        def reset():
            qpos.zero_()
            return {}, {}

        def advance(_):
            qpos.add_(1)
            manager.compute()
            done = qpos[:, 0].eq(2)
            done[1] = False
            qpos[done] = -100
            return {}, None, done, {}

        env = SimpleNamespace(num_envs=2, unwrapped=uw, reset=reset, step=advance)
        with (torch.inference_mode(), patch.object(ev, "save_reference") as save,
              patch.object(ev, "policy_step", return_value=(None, None, None))):
            ev.record_suite(env, None, cmd, plan, self.root, 1000)
        save.assert_called_once()
        self.assertEqual(manager.compute.call_count, 8)
        with np.load(self.root / "clip.npz", allow_pickle=False) as z:
            expected = [1, 2, 2, 2, 1, 2, 3, 4] * 2
            np.testing.assert_equal(z["qpos"][:, 0], expected)
            np.testing.assert_equal(z["reference_qpos"][:, -1], expected)
            np.testing.assert_equal(z["reference_qpos"][:, 7], 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_verified_weight_files(self):
        import torch
        state = dict(actor={"a": torch.ones(3)}, critic={"c": torch.arange(5)},
                     world_model={"dynamics": {"x": torch.zeros(3)},
                                  "sim_context": {"mean": torch.ones(1)}})
        for bad in (None, {"broken": torch.tensor(float("inf"))}):
            with self.subTest(bad=bad), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                ev.export_weights(dict(state, critic=bad), Path(tmp))
        paths = ev.export_weights(state, self.root)
        self.assertEqual({p.stem for p in paths}, set(state))
        for path in paths:
            restored = torch.load(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(restored, state[path.stem], atol=0, rtol=0)
        with self.assertRaises(FileExistsError):
            ev.export_weights(state, self.root)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_wm_eight_transitions(self):
        import torch
        rep = SimpleNamespace(
            LOSS_WEIGHT_CONFIG={"state": "a", "root": "b"},
            represent=lambda x: x[:, :2], extract_aux_state=lambda x: x[:, 2:],
            loss_blocks=lambda s, r: {"state": s, "root": r})
        wm = SimpleNamespace(representation=rep,
                             dynamics=lambda s, a, r, ctx: (r + ctx, s + a))
        with torch.inference_mode():
            totals = torch.zeros(3, 2)
            pushed = torch.zeros(3, dtype=torch.bool)
            alive = ~pushed
            m = ev.WorldModelMetric(wm, SimpleNamespace(a=2., b=4.), torch.ones(3, 1))
            state = torch.zeros(3, 3)
            for i in range(23):
                m.record(state, torch.full((3, 2), i % 8 + 1.), pushed)
                if i == 0:
                    pushed[1] = True
                if i == 7:
                    alive[2] = False
                state += torch.tensor([4., 4., 0.])
                m.score(state, alive, pushed, totals)
            # Predicted changes [36,36,8] vs [32,32,0] => normalized MSE 4.
            # First kick invalidates one window, reset also excludes later windows.
            self.assertEqual(totals.tolist(), [[8., 2.], [4., 1.], [0., 0.]])

    def test_native_observations(self):
        q = np.zeros(36)
        q[3] = 1
        targets = np.zeros((8, 58))
        targets[:, 0] = np.arange(8)
        rotations = np.broadcast_to(np.eye(3), (8, 3, 3))
        x, goal = ev.replay_features(q, np.zeros(35), np.zeros(29), np.zeros(29),
                                     targets, rotations, 0)
        self.assertEqual((x.shape, goal.shape), ((93,), (640,)))
        np.testing.assert_equal(x[:3], [0, 0, -1])
        np.testing.assert_equal(goal[:580:58], [1, 6] + [7]*8)
        np.testing.assert_equal(goal[-6:], [1, 0, 0, 1, 0, 0])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "onnx", "onnxruntime")),
                         "CPU torch/onnx/onnxruntime required")
    def test_export_read_only_fixture(self):
        import torch
        from torch import nn

        # Fixed functions and inert tensors only. No optimizer, simulation or training.
        class Encoder(nn.Module):
            def forward(self, x):
                return x[:, :32]

        class Decoder(nn.Module):
            def forward(self, x):
                return x[:, :29] + x[:, -29:]

        actor = SimpleNamespace(history_length=10, obs_normalizer=nn.Identity(),
                                goal_normalizers={"motion": nn.Identity()},
                                encoders={"motion": Encoder()}, decoder=Decoder())
        ref = dict(sensor=np.ones(93, np.float32), goal=np.zeros(640, np.float32),
                   action=np.ones(29, np.float32), joint_names=[f"j{i}" for i in range(29)],
                   scale=np.ones(29), offset=np.zeros(29))
        (self.root / "evaluations").mkdir()
        folder = self.root / "test"
        folder.mkdir()
        np.savez(folder / "reference.npz", **ref)
        ev.write_json(folder / "config.json", {})
        (folder / "model.mjb").write_bytes(b"fixture")
        data = {"x": torch.ones(1)}
        torch.save(dict(actor=data, critic=data, world_model=dict(dynamics=data, sim_context=data)),
                   folder / "snapshot.pt")
        summary = dict(mode="clean", split="full", training_list_checked=True, step=40000,
                       evaluation_id="test", dataset_sha256="a"*64,
                       snapshot_sha256=ev.checksum(folder / "snapshot.pt"))
        folder = ev.publish(self.root, folder, summary)
        args = SimpleNamespace(run_dir=self.root, evaluation="best")

        def fixed_action(_, history, goal):
            return history[:, -1, -29:] + torch.tanh(goal[:, :29])

        with (torch.inference_mode(), patch.object(ev, "load_actor", return_value=actor),
              patch.object(ev, "actor_action", fixed_action), patch.dict(ev.os.environ)):
            ev.export(args)
            out = folder / "export"
            report = ev.read_json(out / "contract.json")
            self.assertLess(report["max_abs_export_error"], 1e-4)
            self.assertTrue(report["verification"]["weights_exact"])
            self.assertEqual(report["verification"]["cases"], 4)
            for name in ("actor.pt", "critic.pt", "world_model.pt", "policy.pt", "policy.onnx"):
                self.assertEqual(ev.checksum(out / name), report["sha256"][name])
            for backend in ("onnx", "torch"):
                fn = ev.native_policy(out, backend)
                np.testing.assert_allclose(fn(np.ones((1, 10, 93), np.float32),
                                              ref["goal"][None]), ref["action"])
            with self.assertRaises(FileExistsError):
                ev.export(args)


if __name__ == "__main__":
    unittest.main()
