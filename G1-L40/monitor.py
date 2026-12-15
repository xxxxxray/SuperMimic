"""Rank-zero TensorBoard summaries and non-blocking training video capture."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

# Field on the Chinese page, source key, TensorBoard tag.
METRICS = (
    ("reward", "Train/mean_reward", "训练/平均回合回报"),
    ("episode_length", "Train/mean_episode_length", "训练/平均回合长度_步"),
    ("policy_reward", "Policy/reward", "训练/想象轨迹回报率"),
    ("wm_loss", "Loss/state", "世界模型/加权状态损失"),
    ("value_loss", "Policy/value_function", "策略/价值函数损失"),
    ("grad_norm", "Policy/grad_norm", "策略/梯度范数"),
    ("body_pos", "error_body_pos", "跟踪/身体位置误差_米"),
    ("joint_pos", "error_joint_pos", "跟踪/关节角误差范数_弧度"),
    ("fps", "Perf/total_fps", "性能/主进程每秒采样步数"),
    ("gpu_gib", "gpu_gib", "性能/主进程峰值显存_GiB"),
    ("elapsed_s", "elapsed_s", "性能/已用时间_秒"),
)


class Monitor:
    def __init__(self, folder, robot, writer):
        self.folder = Path(folder)
        self.robot = robot
        self.writer = writer
        self.start = time.monotonic()
        self.stream = (self.folder / "metrics.jsonl").open("a", encoding="utf-8")
        writer.add_text("使用说明", f"**{robot}**　横轴为训练循环轮次。回报按最近完成的回合统计。"
                        "身体误差为跟踪刚体的相对位置误差均值，关节角误差为向量范数。"
                        "性能仅统计主进程，显存为 PyTorch 分配峰值。日志不能替代独立评测。", 0)
        writer.add_custom_scalars({
            "训练进展": {"回合回报": ["Multiline", [METRICS[0][2]]],
                         "回合长度": ["Multiline", [METRICS[1][2]]]},
            "跟踪质量": {"身体位置": ["Multiline", [METRICS[6][2]]],
                         "关节角度": ["Multiline", [METRICS[7][2]]]},
        })

    def write(self, row, step, peak):
        values = dict(row, elapsed_s=time.monotonic()-self.start, gpu_gib=peak)
        entry = dict(step=step, robot=self.robot, run=self.folder.name)
        for name, key, tag in METRICS:
            x = next((v for k, v in values.items() if k == key or k.endswith("/" + key)), None)
            if x is None:
                continue
            x = float(x)
            self.writer.add_scalar(tag, x, step)
            entry[name] = x if math.isfinite(x) else None
        self.stream.write(json.dumps(entry, allow_nan=False, ensure_ascii=False) + "\n")
        self.stream.flush()
        if step % 100 == 0:
            self.writer.flush()

    def close(self):
        self.stream.close()
        self.writer.close()


class Capture:
    """Keep only the final seconds before each marker. Never run a second policy."""
    def __init__(self, folder, robot, fps, last):
        self.output = Path(folder) / "videos"
        self.robot, self.fps = robot, fps
        self.first = int(os.getenv("VIDEO_FIRST", "1000"))
        self.every = int(os.getenv("VIDEO_EVERY", "4000"))
        self.length = round(float(os.getenv("VIDEO_SECONDS", "10")) * fps)
        if self.length < 1 or self.first <= 0 or self.every < 0:
            raise ValueError("Check VIDEO_FIRST, VIDEO_EVERY and VIDEO_SECONDS")
        self.markers = set()
        if self.every and last >= self.first:
            self.markers.update(range(self.every, last + 1, self.every))
            self.markers = {k for k in self.markers if k >= self.first}
            self.markers.update((self.first, last))
        self.frames = []
        self.pending = []

    def take(self, step, env):
        if not self.markers or min(self.markers) - step >= self.length:
            return
        import torch
        with torch.no_grad():
            self.frames.append((step, env.sim.data.qpos[0].detach().clone(),
                                env.reset_buf[0].detach().clone()))
        if step not in self.markers:
            return
        self.markers.remove(step)
        import mujoco
        self.output.mkdir(exist_ok=True)
        model = self.output / "model.mjb"
        if not model.exists():
            mujoco.mj_saveModel(env.sim.mj_model, str(model), None)
        base = self.output / f"{self.robot}_it{step:07d}"
        steps, poses, resets = zip(*self.frames[-self.length:])
        np.savez_compressed(base.with_suffix(".npz"), steps=steps, robot=self.robot,
                            fps=self.fps, qpos=torch.stack(poses).cpu().numpy(),
                            reset=torch.stack(resets).cpu().numpy().astype(bool))
        # Retain only a possible overlap with the next requested window.
        cutoff = min(self.markers, default=step+self.length) - self.length
        self.frames = [f for f in self.frames if f[0] > cutoff]
        cli = [sys.executable, str(Path(__file__).with_name("render_video.py")),
               str(model), str(base.with_suffix(".npz")), str(base.with_suffix(".mp4"))]
        child = dict(os.environ, MUJOCO_GL=os.getenv("VIDEO_GL", "egl"))
        if child["MUJOCO_GL"] == "egl":
            device = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            child.setdefault("MUJOCO_EGL_DEVICE_ID", device)
        with base.with_suffix(".log").open("w") as log:
            p = subprocess.Popen(cli, env=child, stdout=log, stderr=subprocess.STDOUT)
        self.pending.append((base, p))
        self.finish(wait=False)

    def finish(self, wait=True):
        keep = []
        for base, p in self.pending:
            status = p.wait() if wait else p.poll()
            if status is None:
                keep.append((base, p))
            elif status:
                print(f"[录像失败] 轨迹已保留，可重新渲染，详见 {base}.log", flush=True)
            else:
                print(f"[录像已保存] {base}.mp4", flush=True)
        self.pending = keep
