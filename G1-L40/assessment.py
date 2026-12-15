"""仅供已经授权的训练在发布模型后触发独立、无探索噪声的评测。"""
from pathlib import Path
import os
import subprocess
import sys
import time
from schedule_g1 import FULL_EVAL_STAGES, MILESTONES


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
        self.shared = self.gpu in os.getenv("SM_GPU_LIST", "").split(",")
        self.active = self.final = None
        self.deferred = []

    def available(self):
        if not self.shared:
            return True
        try:
            free = subprocess.check_output(
                ["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"], text=True, timeout=3)
            return int(free.strip()) >= 10240
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

    def on_snapshot(self, run, snapshot, step):
        if not self.period:
            return
        milestone = step in MILESTONES
        full = (step in FULL_EVAL_STAGES or (step == self.last and not milestone)
                or self.count <= self.limit or
                (self.full_period and step % self.full_period == 0))
        if step == self.last:
            # Run after the distributed loop, outside any barrier.
            self.final = (run, snapshot, bool(full))
            return
        if not step or (not milestone and step % self.period):
            return
        self.poll()
        if self.active or self.deferred or not self.available():
            if milestone:
                self.deferred.append((run, snapshot, bool(full)))
                self.log(run, f"保留第 {step} 轮评测，等待评测空闲且显存充足。")
                return
            self.log(run, f"第 {step} 轮评测忙或可用显存不足，跳过普通抽样，可对保留的快照补测。")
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
        suite = Path(__file__).with_name("video_suite_g1.json")
        if self.count == 129543 and suite.exists() and int(snapshot.stem[2:]) in MILESTONES:
            cmd += ["--video-suite", str(suite)]
            cmd[cmd.index("--video-seconds")+1] = "16"
        child = {k: v for k, v in os.environ.items()
                 if not k.startswith(("TORCHELASTIC_", "MASTER_", "GROUP_", "ROLE_"))
                 and k not in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE",
                               "SM_TRAIN_APPROVAL", "RESUME")}
        child.update(CUDA_VISIBLE_DEVICES=self.gpu, MUJOCO_EGL_DEVICE_ID=self.gpu)
        if self.shared:
            child["EVAL_CUDA_FRACTION"] = "0.10"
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
        if not self.active and self.deferred:
            if not self.available():
                if not wait:
                    return
                # Training ranks have destroyed their process group. Give the
                # nonzero ranks time to exit and release their GPU contexts.
                for _ in range(60):
                    time.sleep(1)
                    if self.available():
                        break
                else:
                    run, snapshot, _ = self.deferred.pop(0)
                    self.log(run, f"{snapshot.name} 未评测，显存不足或查询失败，需离线补测。")
                    return
            self.launch(*self.deferred.pop(0))

    def finish(self, complete):
        if not complete:
            self.deferred.clear()
            if self.active:
                self.active[0].terminate()
        elif self.final:
            self.deferred.append(self.final)
            self.final = None
        while self.active or self.deferred:
            self.poll(wait=True)
