"""四卡共用评测卡时的调度测试，不启动真实子进程。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assessment import Assessments


class AssessmentTests(unittest.TestCase):
    @patch.dict(os.environ, SM_GPU_LIST="0,1,2,3", EVAL_GPU="3", MOTION="test",
                EVAL_INTERVAL="4000", FULL_EVAL_INTERVAL="40000")
    @patch("assessment.subprocess.Popen")
    @patch("assessment.subprocess.check_output")
    def test_shared_device(self, query, launch):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            ev = Assessments(60000, 129543)
            query.return_value = "9000"
            ev.on_snapshot(run, Path("it0001000.pt"), 1000)
            ev.on_snapshot(run, Path("it0004000.pt"), 4000)
            launch.assert_not_called()
            self.assertEqual(len(ev.deferred), 1)
            query.side_effect = OSError("nvidia-smi unavailable")
            ev.poll()
            launch.assert_not_called()
            query.side_effect = None
            query.return_value = "10240"
            ev.poll()
            launch.assert_called_once()
            self.assertEqual(launch.call_args.kwargs["env"]["EVAL_CUDA_FRACTION"], "0.10")
            self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
            self.assertIn("it0001000.pt", launch.call_args.args[0])
            ev.on_snapshot(run, Path("it0060000.pt"), 60000)
            launch.return_value.wait.return_value = 0
            ev.finish(True)
            self.assertEqual(launch.call_count, 2)
            self.assertIn("full", launch.call_args.args[0])
            self.assertFalse(ev.deferred)
