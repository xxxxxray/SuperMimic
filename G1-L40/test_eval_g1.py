"""Small file-format and inference-only checks. No simulator or trainer starts."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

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

        # Fixed functions, no checkpoints, optimizer, environment or data collection.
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
                   action=np.ones(29, np.float32))
        with torch.inference_mode():
            self.assertLess(ev.export_graphs(actor, ref, self.root), 1e-4)
            for backend in ("onnx", "torch"):
                fn = ev.native_policy(self.root, backend)
                np.testing.assert_allclose(fn(np.ones((1, 10, 93), np.float32),
                                              ref["goal"][None]), ref["action"])


if __name__ == "__main__":
    unittest.main()
