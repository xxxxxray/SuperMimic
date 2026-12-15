"""合成小文件验收测试，不导入训练器或反序列化模型。"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_archive_g1 as va


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.out = self.root.parent / "SHA256SUMS"
        self.joints = [f"joint{i}" for i in range(29)]
        self.config = dict(
            local=dict(world_size=4, gpus="0,1,2,3", num_envs=2048, max_rounds=60000,
                       milestones=va.STAGES, video_first=1000, video_every=4000,
                       video_seconds=10, evaluation_sample=64, solver_iterations=20,
                       motion_sha256=va.MOTION_SHA256),
            runner_cfg=dict(rank=0, world_size=4, max_iterations=60000, representation="gencoord",
                            actor_obs="proprio", save_interval=4000),
            env_cfg=dict(seed=0, decimation=4, scene=dict(num_envs=2048),
                         sim=dict(mujoco=dict(iterations=20, timestep=.005)),
                         commands=dict(motion=dict(body_names=["pelvis"]))))
        put(self.root / "run_config.json", self.config)
        self.first = self.add(1000)
        probe = patch.object(va.subprocess, "run", side_effect=self.ffprobe)
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    @staticmethod
    def ffprobe(args, **kwargs):
        seconds = 16 if Path(args[-1]).name == "clip.mp4" else 10
        stream = dict(codec_name="h264", pix_fmt="yuv420p", width=960, height=540,
                      avg_frame_rate="25/1", duration=str(seconds), nb_read_frames=str(seconds*25))
        data = dict(streams=[stream], format=dict(format_name="mov,mp4"))
        return va.subprocess.CompletedProcess(args, 0, json.dumps(data).encode(), b"")

    def add(self, step, evaluate=True):
        tag = f"it{step:07d}"
        snapshot = tag.encode()
        put(self.root / "snapshots" / (tag + ".pt"), snapshot)
        put(self.root / "videos" / f"G1_{tag}.mp4", b"training")
        if not evaluate:
            return
        full = step in (40000, 60000)
        split = "full" if full else "sample"
        folder = self.root / "evaluations" / f"{tag}-{split}-clean-abc123def0"
        summary = dict(step=step, evaluation_id=folder.name, robot="G1", mode="clean",
                       snapshot=tag+".pt", snapshot_sha256=sha(snapshot),
                       dataset_sha256=sha(split.encode()), split=split, solver_iterations=20,
                       clips=129543 if full else 64, training_list_checked=full)
        if step in va.STAGES:
            state = self.root / "state" / tag
            fp = dict(version=va.VERSION, task="SuperMimic-GenCoord-G1", num_envs=2048,
                      config=dict(world_size=4, representation="gencoord", actor_obs="proprio"),
                      solver_iterations=20, motion_sha256=va.MOTION_SHA256, dt=.02,
                      decimation=4, joints=self.joints, base_seed=0, bodies=["pelvis"])
            files = {}
            for name in va.SHARDS:
                data = (name + tag).encode()
                put(state / name, data)
                files[name] = dict(size=len(data), sha256=sha(data))
            put(state / "manifest.json", dict(format=va.VERSION, iteration=step,
                                              run="/private/run", fingerprint=fp, files=files))
            spec = [[key, name, sha(key.encode()), 200] for key, name in va.SUITE]
            digest = sha(json.dumps([self.joints, spec]).encode())
            summary["video_suite_sha256"] = digest
            segments = [dict(category=k, clip=n, clip_sha256=d, frames=t, start_frame=i*t,
                             simulated_steps=150, frozen_frames=50, failed=True)
                        for i, (k, n, d, t) in enumerate(spec)]
            put(folder / "video_suite.json", dict(step=step, mode="clean", fps=50,
                                                   suite_sha256=digest, segments=segments))
            put(folder / "clip.mp4", b"eval")
        put(folder / "summary.json", summary)
        put(folder / "per_clip.json", [{"fixture": True}])
        return folder

    def cli(self, step=1000):
        with contextlib.redirect_stdout(io.StringIO()) as log, contextlib.redirect_stderr(log):
            code = va.main([str(self.root), "--through", str(step), "--sha256", str(self.out)])
        self.assertNotIn(str(self.root), log.getvalue())
        return code

    def test_through_and_nonoverwriting_checksums(self):
        self.add(4000)
        self.assertEqual(self.cli(), 0)
        original = self.out.read_bytes()
        lines = original.decode().splitlines()
        self.assertEqual(len(lines), 13)
        self.assertNotIn("it0004000", original.decode())
        for line in lines:
            digest, name = line.split("  ")
            self.assertFalse(Path(name).is_absolute())
            self.assertEqual(sha((self.root / name).read_bytes()), digest)
        self.assertEqual(self.cli(), 1)
        self.assertEqual(self.out.read_bytes(), original)

    def test_full_schedule_and_skipped_samples(self):
        for step in sorted(set(range(4000, 60001, 4000)) | {10000}):
            self.add(step, evaluate=step != 8000)
        archive = va.Archive(self.root)
        self.assertTrue(archive.verify(60000), archive.errors)
        self.assertEqual(archive.skipped, [8000])
        self.assertEqual(self.probe.call_count, 17 + 4)
        self.assertTrue(all("-count_frames" in c.args[0] for c in self.probe.call_args_list))
        (self.root / "snapshots/it0008000.pt").unlink()
        self.assertEqual(self.cli(10000), 1)
        self.assertFalse(self.out.exists())

    def test_state_corruption_missing_file_and_wrong_identity(self):
        folder = self.root / "state/it0001000"
        part = folder / "rank-1.pt"
        put(part, b"!" * part.stat().st_size)
        (folder / "rank-2.pt").unlink()
        archive = va.Archive(self.root)
        self.assertFalse(archive.verify(1000))
        self.assertIn("SHA-256", str(archive.errors))
        self.assertIn("rank-2.pt", str(archive.errors))
        meta = json.loads((folder / "manifest.json").read_bytes())
        meta["iteration"] = 4000
        put(folder / "manifest.json", meta)
        self.assertEqual(self.cli(), 1)
        self.assertFalse(self.out.exists())

    def test_mismatched_snapshot_and_missing_evidence(self):
        for path in (self.root / "snapshots/it0001000.pt", self.first / "per_clip.json",
                     self.first / "clip.mp4", self.first / "summary.json",
                     self.root / "videos/G1_it0001000.mp4"):
            with self.subTest(file=path.name):
                saved = path.read_bytes()
                if path.suffix == ".pt":
                    put(path, b"unrelated checkpoint")
                else:
                    path.unlink()
                self.assertEqual(self.cli(), 1)
                self.assertFalse(self.out.exists())
                put(path, saved)

    def test_mislabelled_fixed_motion(self):
        path = self.first / "video_suite.json"
        suite = json.loads(path.read_bytes())
        suite["segments"][1]["clip"] = "wrong"
        put(path, suite)
        self.assertEqual(self.cli(), 1)

    def test_truncated_video_and_missing_ffprobe(self):
        result = self.ffprobe(["clip.mp4"])
        result.stdout = result.stdout.replace(b'"400"', b'"399"')
        self.probe.side_effect = None
        self.probe.return_value = result
        self.assertEqual(self.cli(), 1)
        self.probe.side_effect = FileNotFoundError()
        self.assertEqual(self.cli(), 1)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
