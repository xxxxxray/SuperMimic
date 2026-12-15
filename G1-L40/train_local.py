"""Start the pinned SuperMimic trainer without making W&B artifact requests."""
import os
import sys
from types import SimpleNamespace

if __name__ == "__main__" and os.getenv("SM_TRAIN_APPROVAL") != "开始训练":
    raise SystemExit("缺少本次训练授权，已退出。")

# Import the train module first. It binds each torchrun rank to one GPU before
# loading CUDA, so this launcher must not import torch or mjlab ahead of it.
os.environ["WANDB_MODE"] = "disabled"
from supermimic.scripts import train
from supermimic.runners import supermimic_runner
from supermimic.utils import logger as log_module
from monitor import Capture, Monitor
from assessment import Assessments


class LocalRunner(supermimic_runner.SuperMimicRunner):
    monitor = None
    capture = None
    assessments = None

    def _init_wandb(self, log_dir, name_suffix=""):
        # Called on rank 0 only after the run directory has been allocated.
        super()._init_wandb(log_dir, name_suffix)
        from torch.utils.tensorboard import SummaryWriter

        robot = self.task_id.rsplit("-", 1)[1]
        last = self.cfg.max_iterations
        self.monitor = Monitor(log_dir, robot, SummaryWriter(str(log_dir), flush_secs=10),
                               last, self.cfg.world_size)
        self.assessments = Assessments(last, len(self.motion.motion_names))
        self.capture = Capture(log_dir, robot, 1.0/self.env.unwrapped.step_dt, last)
        # The upstream console uses a zero-based index both in the heading
        # and to calculate ETA. Only change the heading, keeping the ETA intact.
        console = self.logger._build_console_log

        def format_round(it, total_it, *args, **kwargs):
            return console(it, total_it, *args, **kwargs).replace(
                f"Learning iteration {it}/{total_it}", f"已完成 {it+1}/{total_it} 轮", 1)

        self.logger._build_console_log = format_round
        log_module.wandb = SimpleNamespace(log=self._local_log)

    def _local_log(self, row, step):
        import torch
        peak = torch.cuda.max_memory_allocated(self.device) / 2**30
        self.assessments.poll()
        self.monitor.write(row, self._iteration + 1, peak)

    def step(self):
        collected = super().step()
        if self.capture:
            self.capture.take(self._iteration + 1, self.env.unwrapped, self.motion_cmd)
        return collected

    def on_snapshot(self, run, snapshot, step):
        self.assessments.on_snapshot(run, snapshot, step)

    def run(self):
        from ddp_cleanup_g1 import finish_distributed
        from reliability import run_reliable
        if os.getenv("SM_TRAIN_APPROVAL") != "开始训练":
            raise RuntimeError("缺少本次训练授权")
        old = log_module.wandb
        complete = False
        try:
            run_reliable(self)
            finish_distributed(self)
            complete = True
        finally:
            log_module.wandb = old
            if self.assessments:
                print(f"[分布式收尾] rank={self.cfg.rank} 开始独立评测收尾，正常完成={complete}", flush=True)
                self.assessments.finish(complete)
                print(f"[分布式收尾] rank={self.cfg.rank} 独立评测收尾已返回", flush=True)
            if self.capture:
                self.capture.finish()
            if self.monitor:
                self.monitor.close()


def keep_local(files):
    # The runner already saves the weights and snapshots before this callback.
    print(f"[local] kept {len(files)} files, no W&B upload", flush=True)


if __name__ == "__main__":
    if os.environ.get("ROBOT", "G1") != "G1":
        raise SystemExit("Only Unitree G1 is supported")
    supermimic_runner.log_model_artifact = keep_local
    train.SuperMimicRunner = LocalRunner
    train.main()
