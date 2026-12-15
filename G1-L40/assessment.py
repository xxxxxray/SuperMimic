"""仅供已经授权的训练在发布模型后触发独立、无探索噪声的评测。"""
from pathlib import Path
import os
import subprocess
import sys
import time


class Assessments:
    def __init__(self, last, count):
        self.last, self.count = last, count
        self.period = int(os.getenv("EVAL_INTERVAL", "4000"))
        self.full_period = int(os.getenv("FULL_EVAL_INTERVAL", "40000"))
        self.limit = int(os.getenv("EVAL_SAMPLE", "64"))
        self.envs = int(os.getenv("EVAL_ENVS", "256"))
        if min(self.period, self.full_period) < 0 or min(self.limit, self.envs) < 1:
            raise ValueError("检查评测间隔、抽样量和评测环境数")
        if self.period and self.full_period % self.period:
            raise ValueError("全量评测间隔应为常规评测间隔的整数倍，设为 0 则仅在末轮做全量")
        self.gpu = os.environ["EVAL_GPU"]
        self.active = self.final = None

    def on_snapshot(self, run, snapshot, step):
        if not self.period:
            return
        full = (step == self.last or self.count <= self.limit or
                (self.full_period and step % self.full_period == 0))
        if step == self.last:
            # Run after the distributed loop, outside any barrier.
            self.final = (run, snapshot, True)
            return
        if not step or (step % self.period and not (self.full_period and step % self.full_period == 0)):
            return
        self.poll()
        if self.active:
            self.log(run, f"第 {step} 轮跳过独立评测，上一次评测仍在运行。可对保留的快照补测。")
            return
        self.launch(run, snapshot, bool(full))

    @staticmethod
    def log(run, text):
        print("[独立评测] " + text, flush=True)
        with (run/"assessment.log").open("a", encoding="utf-8") as f:
            print(time.strftime("%F %T"), text, file=f)

    def launch(self, run, snapshot, full):
        folder = run/"evaluation-logs"
        folder.mkdir(exist_ok=True)
        path = folder / (snapshot.stem + ".log")
        motion = os.environ["MOTION"]
        cmd = [sys.executable, str(Path(__file__).with_name("eval_g1.py")), "eval",
               "--run-dir", str(run), "--snapshot", snapshot.name, "--motion-file", motion,
               "--max-envs", str(self.envs), "--mode", "clean", "--video",
               "--video-seconds", os.getenv("VIDEO_SECONDS", "10")]
        if full:
            cmd += ["--split", "full", "--train-motion-file", motion]
        else:
            cmd += ["--split", "sample", "--limit", str(self.limit)]
        child = {k: v for k, v in os.environ.items()
                 if not k.startswith(("TORCHELASTIC_", "MASTER_", "GROUP_", "ROLE_"))
                 and k not in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE",
                               "SM_TRAIN_APPROVAL", "RESUME")}
        child.update(CUDA_VISIBLE_DEVICES=self.gpu, MUJOCO_EGL_DEVICE_ID=self.gpu)
        try:
            with path.open("w") as f:
                proc = subprocess.Popen(cmd, env=child, stdout=f, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.log(run, f"未启动 {snapshot.name} 评测，{exc}")
            return
        self.active = (proc, run, path)
        self.log(run, f"开始{'全量' if full else '抽样'}评测 {snapshot.name}，GPU {self.gpu}")

    def poll(self, wait=False):
        if self.active:
            proc, run, path = self.active
            code = proc.wait() if wait else proc.poll()
            if code is not None:
                self.active = None
                self.log(run, f"评测退出码 {code}，详见 {path.name}")

    def finish(self, complete):
        if not complete and self.active:
            self.active[0].terminate()
        self.poll(wait=True)
        if complete and self.final:
            self.launch(*self.final)
            self.poll(wait=True)
