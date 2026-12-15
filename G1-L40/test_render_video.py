"""Offline G1 trace, comparison and encoding tests. No policy or learner."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from eval_g1 import reference_poses


class PoseMappingTests(unittest.TestCase):
    def test_reference_frame_and_joint_order(self):
        names = [f"joint{i}" for i in range(29)]
        model = SimpleNamespace(nq=36, njnt=30, jnt_qposadr=[0] + list(range(7, 36)),
                                joint=lambda i: SimpleNamespace(name="robot/" + names[-i]))
        clip = dict(root_pos_w=np.arange(12).reshape(4, 3),
                    root_quat_w=np.tile([1., 0., 0., 0.], (4, 1)),
                    joint_pos=np.arange(116).reshape(4, 29))
        output = reference_poses(model, names, clip, 3, np.ones(3))
        np.testing.assert_equal(output[:, :3], clip["root_pos_w"][1:] + 1)
        np.testing.assert_equal(output[:, 7:], clip["joint_pos"][1:, ::-1])
        with self.assertRaises(ValueError):
            reference_poses(model, names[:-1] + ["bad"], clip, 3, np.ones(3))


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("mujoco", "PIL")),
                     "Requires MuJoCo and Pillow")
class RenderTests(unittest.TestCase):
    def setUp(self):
        import render_video
        self.rv = render_video
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.pose = np.tile([0., 0., .7, 1., 0., 0., 0.], (8, 1))
        self.fields = dict(qpos=self.pose, robot="G1", fps=50, reset=np.arange(8) == 2,
                           steps=np.arange(8) + 4000)

    def test_metadata_and_legacy(self):
        path = self.folder / "reference.npz"
        np.savez(path, **self.fields)
        self.assertEqual(self.rv.load_trace(path, 7)[4], "reference")
        for kind in ("training", "eval", "reference"):
            np.savez(path, **self.fields, kind=kind, motion_name="中文动作", reference_qpos=self.pose)
            _, _, _, other, mode, labels = self.rv.load_trace(path, 7)
            self.assertEqual(mode, kind)
            self.assertEqual(labels, ["中文动作"] * 8)
            np.testing.assert_equal(other, self.pose)
        np.savez(path, **self.fields, motion_name=np.array([b"walk", b"run"] * 4))
        self.assertEqual(self.rv.load_trace(path, 7)[-1], ["walk", "run"] * 4)
        for extra in (dict(kind="invalid"), dict(reference_qpos=self.pose[:2]),
                      dict(motion_name=["a", "b"]), dict(motion_name=np.arange(8))):
            np.savez(path, **self.fields, **extra)
            with self.assertRaises(ValueError):
                self.rv.load_trace(path, 7)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe") and
                         os.getenv("MUJOCO_GL") != "disable" and
                         (os.name == "nt" or os.getenv("DISPLAY") or
                          os.getenv("MUJOCO_GL") in ("egl", "osmesa")), "Needs offscreen rendering and FFmpeg")
    def test_encode_split_and_refuse_overwrite(self):
        import mujoco as mj
        model = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".15"/>'
            '</body></worldbody></mujoco>')
        binary = self.folder / "demo model.mjb"
        mj.mj_saveModel(model, str(binary))
        trace = self.folder / "trace.npz"
        np.savez(trace, **self.fields, motion_name="walk", kind="eval", reference_qpos=self.pose)
        path = self.folder / "video.mp4"
        self.rv.render(binary, trace, path)
        info = subprocess.check_output(["ffprobe", "-v", "error", "-of", "json",
                                        "-show_streams", str(path)])
        stream = json.loads(info)["streams"][0]
        self.assertEqual([stream[k] for k in ("codec_name", "width", "height", "pix_fmt",
                                              "r_frame_rate", "nb_frames")],
                         ["h264", 960, 540, "yuv420p", "25/1", "4"])
        with self.assertRaises(FileExistsError):
            self.rv.render(binary, trace, path)


if __name__ == "__main__":
    unittest.main()
