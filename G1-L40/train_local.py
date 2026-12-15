"""Start the pinned SuperMimic trainer without making W&B artifact requests."""
import os
import sys
from types import SimpleNamespace

# Import the train module first. It binds each torchrun rank to one GPU before
# loading CUDA, so this launcher must not import torch or mjlab ahead of it.
os.environ["WANDB_MODE"] = "disabled"
from supermimic.scripts import train
from supermimic.runners import supermimic_runner
from supermimic.utils import logger as log_module
from monitor import Capture, Monitor


class LocalRunner(supermimic_runner.SuperMimicRunner):
    monitor = None
    capture = None

    def _init_wandb(self, log_dir, name_suffix=""):
        # Called on rank 0 only after the run directory has been allocated.
        super()._init_wandb(log_dir, name_suffix)
        from torch.utils.tensorboard import SummaryWriter

        robot = self.task_id.rsplit("-", 1)[1]
        self.monitor = Monitor(log_dir, robot, SummaryWriter(str(log_dir), flush_secs=10))
        self.capture = Capture(log_dir, robot, 1.0/self.env.unwrapped.step_dt,
                               self.cfg.max_iterations - 1)
        log_module.wandb = SimpleNamespace(log=self._local_log)

    def _local_log(self, row, step):
        import torch
        peak = torch.cuda.max_memory_allocated(self.device) / 2**30
        self.monitor.write(row, self._iteration, peak)

    def step(self):
        collected = super().step()
        if self.capture:
            self.capture.take(self._iteration, self.env.unwrapped)
        return collected

    def run(self):
        old = log_module.wandb
        try:
            super().run()
        finally:
            log_module.wandb = old
            if self.monitor:
                self.monitor.close()
            if self.capture:
                self.capture.finish()


def keep_local(files):
    # The runner already saves the weights and snapshots before this callback.
    print(f"[local] kept {len(files)} files, no W&B upload", flush=True)


if __name__ == "__main__":
    if os.environ.get("ROBOT") == "PM01":
        from pm01_task import register_pm01
        register_pm01(os.environ["PM01_XML"])
    supermimic_runner.log_model_artifact = keep_local
    train.SuperMimicRunner = LocalRunner
    if sys.argv[1:2] == ["eval"]:
        from supermimic.evaluation.tracking import cli
        del sys.argv[1]
        cli()
    else:
        train.main()
