"""CPU-only ordering checks. No trainer, PyTorch, process group or GPU required."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace as Box
import unittest
from unittest.mock import Mock

from ddp_cleanup_g1 import finish_distributed


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        self.actions = []

        def learner(label):
            graph = Box(reset=Mock(side_effect=lambda: self.actions.append(label)))
            return Box(_captured_update=Box(_graph=graph, _inputs=object(),
                                            _outputs={"stat": object()}, _identity=[123]))

        self.runner = Box(cfg=Box(world_size=4, rank=3), device="cuda:0",
                          policy_learner=learner("policy"), world_model_learner=learner("wm"))
        self.cuda = Box(is_available=Mock(return_value=True),
                        synchronize=Mock(side_effect=lambda device: self.actions.append(device)))
        self.dist = Box(is_available=Mock(return_value=True), is_initialized=Mock(return_value=True),
                        destroy_process_group=Mock(side_effect=lambda: self.actions.append("destroy")))
        self.api = Box(cuda=self.cuda, distributed=self.dist)

    def test_order_and_references(self):
        finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions, ["cuda:0", "policy", "wm", "destroy"])
        for learner in (self.runner.policy_learner, self.runner.world_model_learner):
            state = learner._captured_update
            self.assertIsNone(state._graph)
            self.assertIsNone(state._inputs)
            self.assertEqual(state._outputs, {})
            self.assertEqual(state._identity, [])
        self.assertIn("rank=3 进程组已销毁", self.output.getvalue())

    def test_single_rank_or_already_closed(self):
        self.runner.cfg.world_size = 1
        finish_distributed(self.runner, self.api)
        self.dist.is_available.assert_not_called()
        self.runner.cfg.world_size = 4
        self.dist.is_initialized.return_value = False
        finish_distributed(self.runner, self.api)
        self.dist.is_available.return_value = False
        finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions, [])
        self.cuda.is_available.assert_not_called()

    def test_cpu_and_unavailable_cuda(self):
        self.runner.device = "cpu"
        finish_distributed(self.runner, self.api)
        self.cuda.is_available.assert_not_called()
        self.runner.device = "cuda:0"
        self.cuda.is_available.return_value = False
        finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions, ["destroy", "destroy"])

    def test_no_capture_or_only_one_graph(self):
        self.runner.cfg.rank = 0
        self.runner.policy_learner._captured_update._graph = None
        finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions, ["cuda:0", "wm", "destroy"])
        self.assertIn("rank=0", self.output.getvalue())
        del self.runner.policy_learner._captured_update
        finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions[-2:], ["cuda:0", "destroy"])

    def test_graph_failure_propagates_before_destroy(self):
        graph = self.runner.policy_learner._captured_update._graph
        failure = RuntimeError("graph reset failed")
        graph.reset.side_effect = failure
        with self.assertRaises(RuntimeError) as exc:
            finish_distributed(self.runner, self.api)
        self.assertIs(exc.exception, failure)
        self.assertIs(self.runner.policy_learner._captured_update._graph, graph)
        self.assertEqual(self.actions, ["cuda:0"])
        self.assertNotIn("进程组已销毁", self.output.getvalue())

    def test_synchronization_and_destroy_failures_propagate(self):
        self.cuda.synchronize.side_effect = RuntimeError("synchronize failed")
        with self.assertRaisesRegex(RuntimeError, "synchronize failed"):
            finish_distributed(self.runner, self.api)
        self.dist.destroy_process_group.assert_not_called()
        self.cuda.synchronize.side_effect = None
        self.dist.destroy_process_group.side_effect = RuntimeError("destroy failed")
        with self.assertRaisesRegex(RuntimeError, "destroy failed"):
            finish_distributed(self.runner, self.api)
        self.assertEqual(self.actions, ["policy", "wm"])
        self.assertNotIn("进程组已销毁", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
