"""Rank-zero TensorBoard summaries and non-blocking training video capture."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import resources_g1
from schedule_g1 import MILESTONES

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
    ("policy_loss", "Policy/loss", "策略/优化损失"),
    ("wm_grad_norm", "Loss/wm_grad_norm", "世界模型/梯度范数"),
    ("critic_grad_norm", "Policy/critic_grad_norm", "价值网络/梯度范数"),
    ("lr", "Perf/actor_lr", "学习率/策略"),
    ("critic_lr", "Perf/critic_lr", "学习率/价值网络"),
    ("wm_lr", "Perf/wm_lr", "学习率/世界模型"),
    ("state_free_gib", "System/state_free_gib", "资源/续训目录剩余_GiB"),
    *[(k, k, tag) for k, tag in (
        ("step", "进度/当前轮次"), ("total_steps", "进度/目标轮数"),
        ("progress", "进度/完成百分比"), ("eta_s", "进度/预计剩余_秒"),
        ("iter_s", "性能/每轮耗时_秒"), ("gpu_hours", "性能/累计训练卡时"),
        ("cpu_percent", "资源/CPU使用率"), ("ram_gib", "资源/已用内存_GiB"),
        ("ram_total_gib", "资源/内存限额_GiB"), ("disk_free_gib", "资源/磁盘剩余_GiB"),
        ("disk_total_gib", "资源/磁盘容量_GiB"))],
    *[(f"gpu{i}_{k}", f"gpu{i}_{k}", f"显卡{i}/{v}") for i in range(4)
      for k, v in (("util", "利用率"), ("mem_gib", "已用显存_GiB"), ("total_gib", "总显存_GiB"),
                   ("power_w", "功耗_瓦"), ("temp_c", "温度_摄氏度"))],
)


class Monitor:
    def __init__(self, folder, robot, writer, last=None, world_size=1):
        self.folder = Path(folder)
        self.robot = robot
        self.writer = writer
        self.start = time.monotonic()
        self.last, self.world_size = last, world_size
        self.elapsed_base = 0.0
        self.previous = None
        self.reports, self.highs = set(), {}
        self.stream = (self.folder / "metrics.jsonl").open("a", encoding="utf-8")
        writer.add_text("使用说明", f"**{robot}**　横轴为训练循环轮次。回报按最近完成的回合统计。"
                        "身体误差为跟踪刚体的相对位置误差均值，关节角误差为向量范数。"
                        "主进程峰值只计 PyTorch 分配，整卡数据另列。独立评测按抽样、全量和扰动分组。", 0)
        writer.add_custom_scalars({
            "训练进展": {"回合回报": ["Multiline", [METRICS[0][2]]],
                         "回合长度": ["Multiline", [METRICS[1][2]]]},
            "跟踪质量": {"身体位置": ["Multiline", [METRICS[6][2]]],
                         "关节角度": ["Multiline", [METRICS[7][2]]]},
        })

    def evaluations(self):
        for path in sorted((self.folder / "evaluations").glob("it*/summary.json")):
            if path in self.reports:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                step = int(data["step"])
                key = data["split"], data["mode"], data["dataset_sha256"]
                split = {"sample":"抽样", "full":"全量", "validation":"验证", "unseen":"未见"}[key[0]]
                prefix = f"评测/{split}/" + ("无扰动" if key[1] == "clean" else "扰动")
                score = float(data["normalized_return"])
                for name, tag in (("success_rate", "成功率百分比"), ("failed", "失败动作数"),
                                  ("normalized_return", "归一化回报"), ("body_pos", "身体误差_米"),
                                  ("joint_pos", "关节角误差_弧度"), ("wm_mse8", "世界模型第8步加权均方误差"),
                                  ("wm_windows", "世界模型有效窗口数")):
                    if data.get(name) is None:
                        continue
                    x = float(data[name]) * (100 if name == "success_rate" else 1)
                    self.writer.add_scalar(f"{prefix}/{tag}", x, step)
                if key[1] == "clean":
                    best = self.highs.get(key, score)
                    self.highs[key] = max(best, score)
                    if best - score > 0.02:
                        msg = f"{prefix}第 {step} 轮归一化回报 {score:.4f}，低于先前最高 {best:.4f}"
                        self.writer.add_text("警报/回报下降", msg, step)
                        print(f"[监控] {msg}", flush=True)
                self.reports.add(path)
            except (KeyError, ValueError, OSError, TypeError):
                continue

    def write(self, row, step, peak):
        now = time.monotonic()
        elapsed = self.elapsed_base + now - self.start
        values = dict(row, elapsed_s=elapsed, step=step, gpu_gib=peak,
                      gpu_hours=self.world_size*elapsed/3600, **resources_g1.sample())
        if self.last is not None:
            values.update(total_steps=self.last, progress=100*step/self.last)
        if self.previous and step > self.previous[0]:
            values["iter_s"] = (now-self.previous[1])/(step-self.previous[0])
            if self.last is not None:
                values["eta_s"] = max(0, self.last-step)*values["iter_s"]
        self.previous = (step, now)
        self.evaluations()
        entry = dict(step=step, robot=self.robot, run=self.folder.name)
        for name, key, tag in METRICS:
            x = next((v for k, v in values.items() if k == key or k.endswith("/" + key)), None)
            if x is None:
                continue
            x = float(x)
            if math.isfinite(x):
                self.writer.add_scalar(tag, x, step)
            if name != "step":
                entry[name] = x if math.isfinite(x) else None
        self.stream.write(json.dumps(entry, allow_nan=False, ensure_ascii=False) + "\n")
        self.stream.flush()
        if step % 100 == 0:
            self.writer.flush()

    def close(self):
        self.evaluations()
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
        if not (10*fps <= self.length <= 20*fps) or self.first <= 0 or self.every < 0:
            raise ValueError("Check VIDEO_FIRST, VIDEO_EVERY and VIDEO_SECONDS")
        self.markers = set()
        if self.every:
            self.markers.add(last)
            self.markers.update(k for k in MILESTONES if self.first <= k <= last)
        if self.every and last >= self.first:
            self.markers.update(range(self.every, last + 1, self.every))
            self.markers = {k for k in self.markers if k >= self.first}
            self.markers.update((self.first, last))
        self.frames = []
        self.pending = []

    def take(self, step, env, command=None):
        if not self.markers or min(self.markers) - step >= self.length:
            return
        import torch
        with torch.no_grad():
            index = command.time_steps[0].detach().clone() if command is not None else None
            self.frames.append((step, env.sim.data.qpos[0].detach().clone(),
                                env.reset_buf[0].detach().clone(), index))
        if step not in self.markers:
            return
        self.markers.remove(step)
        import mujoco
        self.output.mkdir(exist_ok=True)
        model = self.output / "model.mjb"
        if not model.exists():
            mujoco.mj_saveModel(env.sim.mj_model, str(model), None)
        base = self.output / f"{self.robot}_it{step:07d}"
        steps, poses, resets, indices = zip(*self.frames[-self.length:])
        extra = {}
        if command is not None:
            motion = command.motion
            ids = torch.stack(indices)
            columns = {env.sim.mj_model.joint(i).name.split("/")[-1]:
                       int(env.sim.mj_model.jnt_qposadr[i]) for i in range(env.sim.mj_model.njnt)}
            address = [columns[j] for j in motion.fk.joint_names]
            if sorted(address) != list(range(7, 36)):
                raise ValueError("G1 参考关节与仿真关节不匹配")
            ref = np.empty((len(steps), 36), dtype=np.float32)
            ref[:, :3] = (motion.root_pos_w[ids]+env.scene.env_origins[0]).cpu().numpy()
            ref[:, 3:7] = motion.root_quat_w[ids].cpu().numpy()
            ref[:, address] = motion.joint_pos[ids].cpu().numpy()
            clip_ids = torch.searchsorted(motion.motion_ends, ids, right=True).cpu().tolist()
            extra.update(reference_qpos=ref, motion_name=[motion.motion_names[i] for i in clip_ids])
        np.savez_compressed(base.with_suffix(".npz"), steps=steps, robot=self.robot,
                            fps=self.fps, qpos=torch.stack(poses).cpu().numpy(),
                            reset=torch.stack(resets).cpu().numpy().astype(bool),
                            kind="training", **extra)
        # Retain only a possible overlap with the next requested window.
        cutoff = min(self.markers, default=step+self.length) - self.length
        self.frames = [f for f in self.frames if f[0] > cutoff]
        cli = [sys.executable, str(Path(__file__).with_name("render_video.py")),
               str(model), str(base.with_suffix(".npz")), str(base.with_suffix(".mp4"))]
        child = dict(os.environ, MUJOCO_GL=os.getenv("VIDEO_GL", "egl"))
        child.pop("SM_TRAIN_APPROVAL", None)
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
