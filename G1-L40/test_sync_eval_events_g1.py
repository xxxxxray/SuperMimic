"""仅读合成的评测摘要与事件。不会导入训练器、模型或模拟器。"""
from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sync_eval_events_g1 as sync


@unittest.skipUnless(find_spec("tensorboard"), "需要 TensorBoard")
class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve()

    def add(self, step, score=.8, failed=1, split="sample", mode="clean", *,
            best=False, checked=True, suffix="abc123def0"):
        name = f"it{step:07d}-{split}-{mode}-{suffix}"
        report = dict(evaluation_id=name, robot="G1", step=step, snapshot=f"it{step:07d}.pt",
                      snapshot_sha256="a"*64, dataset_sha256="b"*64, mode=mode, split=split,
                      normalized_return=score, body_pos=.06, joint_pos=.2, clips=100,
                      success_rate=1 - failed/100, failed=failed, wm_windows=0, wm_mse8=None,
                      best=best, training_list_checked=checked)
        folder = self.run / "evaluations" / name
        folder.mkdir(parents=True)
        data = json.dumps(report)
        (folder / "summary.json").write_text(data, encoding="utf-8")
        if best:
            (self.run / "best").mkdir(exist_ok=True)
            (self.run / "best" / ("b"*64 + ".json")).write_text(data, encoding="utf-8")

    def baseline(self, number=99.):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.record_writer import RecordWriter
        from tensorboard.util.tensor_util import make_tensor_proto
        path = self.run / "events.out.tfevents.2099999999.worker"
        with path.open("xb") as stream:
            writer = RecordWriter(stream)
            writer.write(Event(file_version="brain.Event:2", wall_time=2100000000.).SerializeToString())
            for step, value in (
                (40000, Summary.Value(tag="评测/抽样/无扰动/成功率百分比",
                                      tensor=make_tensor_proto(number))),
                (60000, Summary.Value(tag="训练/平均回合回报", simple_value=22.)),
                (60000, Summary.Value(tag="评测/抽样/无扰动/失败动作数", simple_value=1.))):
                writer.write(Event(wall_time=2100000100., step=step,
                                   summary=Summary(value=[value])).SerializeToString())
        return path

    def events(self):
        return sorted(self.run.glob("events.out.tfevents.*"))

    def test_incremental_preserves_later_points(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

        old = self.baseline()
        raw = old.read_bytes()
        self.add(60000, score=.75)
        self.add(40000)
        acc = EventAccumulator(str(self.run)).Reload()
        self.assertEqual(sync.sync(self.run, dry_run=True), 13)
        self.assertEqual(self.events(), [old])
        self.assertEqual(sync.sync(self.run), 13)
        self.assertEqual(old.read_bytes(), raw)
        self.assertEqual(len(self.events()), 2)
        new = self.events()[-1]
        events = list(LegacyEventFileLoader(str(new)).Load())
        self.assertEqual(events[0].file_version, "brain.Event:2")
        self.assertFalse(any(e.HasField("session_log") for e in events))
        self.assertEqual([e.step for e in events[1:]], [40000, 60000])
        self.assertGreater(events[0].wall_time, 2100000100.)
        self.assertTrue(all(a.wall_time < b.wall_time for a, b in zip(events, events[1:])))
        acc.Reload()
        self.assertEqual(acc.Scalars("训练/平均回合回报")[0].value, 22.)
        prefix = "评测/抽样/无扰动/"
        self.assertEqual(sorted(e.step for e in acc.Scalars(prefix + "失败动作数")), [40000, 60000])
        self.assertEqual([e.step for e in acc.Scalars(prefix + "成功率百分比")], [60000])
        self.assertNotIn(prefix + "世界模型第8步加权均方误差", acc.Tags()["scalars"])
        self.assertEqual(acc.Tensors(sync.ALERT)[0].step, 60000)
        self.assertEqual(sync.sync(self.run), 0)
        self.assertEqual(self.events(), [old, new])

    def test_full_history_is_ordered_by_step_not_publication(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        self.add(40000, .88, 3, "full", best=True)
        self.add(60000, .89, 2, "full", best=True)
        self.add(28000, .91, 4, "full")
        self.add(32000, .90, 3, "full")
        self.add(40000, .98, 0)
        self.add(60000, .92, 1, "full", "push")
        self.add(60000, .47, 53, "unseen")
        self.assertEqual(sync.main(["--run-dir", str(self.run)]), 0)
        acc = EventAccumulator(str(self.run)).Reload()
        chosen = acc.Scalars("历史最佳/入选轮次")
        self.assertEqual([int(e.value) for e in chosen], [28000, 32000, 60000])
        self.assertEqual([e.value for e in acc.Scalars("历史最佳/成功率百分比")], [96, 97, 98])
        self.assertAlmostEqual(acc.Scalars("评测/全量/无扰动/历次最高归一化回报")[-1].value, .91)
        self.assertAlmostEqual(acc.Scalars("历史最佳/归一化回报")[-1].value, .89)
        self.assertEqual(acc.Scalars("评测/抽样/无扰动/成功率百分比")[0].step, 40000)
        self.assertEqual(acc.Scalars("评测/全量/扰动/成功率百分比")[0].value, 99.)
        self.assertNotIn("评测/全量/扰动/历次最高归一化回报", acc.Tags()["scalars"])
        self.assertEqual(sync.sync(self.run), 0)

    def test_ambiguity_and_wrong_best_fail_closed(self):
        self.add(40000, .9, 2, "full", best=True)
        self.add(60000, .93, 1, "full")
        with self.assertRaisesRegex(ValueError, "索引"):
            sync.sync(self.run)
        self.add(60000, .92, 1, "full", suffix="0123456789")
        with self.assertRaisesRegex(ValueError, "多份评测"):
            sync.sync(self.run)
        self.assertFalse(self.events())

    def test_partial_record_or_disagreement_keeps_logs_unchanged(self):
        old = self.baseline(number=10.)
        self.add(40000)
        with self.assertRaisesRegex(ValueError, "已有值"):
            sync.sync(self.run)
        old.write_bytes(old.read_bytes()[:8])
        with self.assertRaisesRegex(ValueError, "不完整"):
            sync.sync(self.run)
        self.assertEqual(self.events(), [old])

    def test_unverified_and_in_progress_do_not_select(self):
        self.add(40000, split="full", checked=False)
        work = self.run / "evaluations" / ".work-staging"
        work.mkdir()
        (work / "summary.json").write_bytes(b"{")
        self.assertEqual(sync.sync(self.run), 7)
        self.assertEqual(sync.sync(self.run), 0)
        self.add(60000, split="validation")
        with patch.object(sync.os, "link", side_effect=FileExistsError):
            with self.assertRaises(FileExistsError):
                sync.sync(self.run)
        self.assertEqual(len(self.events()), 1)
        self.assertEqual(sync.sync(self.run), 7)
        self.assertEqual(len(self.events()), 2)


if __name__ == "__main__":
    unittest.main()
