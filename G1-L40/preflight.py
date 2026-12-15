"""Only load/reset G1 scenes and inspect networks. No optimizer, runner or rollout."""
import glob
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

import mjlab.tasks
import supermimic.tasks
from mjlab.tasks.registry import load_env_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.models import build_mlp
from supermimic.scripts.train_utils import create_env, setup_device

from monitor import Monitor
from eval_g1 import Library
from reliability import motion_digest


@torch.no_grad()
def main(source):
    robot = "G1"
    directory = Path(".runtime") / "checks"
    directory.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=robot+"-", dir=directory))
    device = setup_device()
    if not device.startswith("cuda"):
        raise RuntimeError("CUDA unavailable")
    cfg = load_env_cfg("SuperMimic-GenCoord-" + robot, play=False)
    cfg.seed = int(os.getenv("SEED", "0"))
    cfg.sim.mujoco.iterations = int(os.getenv("SOLVER_ITERS", str(cfg.sim.mujoco.iterations)))
    if cfg.sim.mujoco.iterations < 1:
        raise ValueError("求解器迭代上限须为正整数")
    print("PREFLIGHT seed", cfg.seed, "solver limit", cfg.sim.mujoco.iterations)
    count = int(os.getenv("CHECK_ENVS", "2"))
    if not 1 <= count <= 4096:
        raise ValueError("预检规模须为 1 至 4096")
    path = Path(source).resolve(strict=not glob.has_magic(source))
    cfg.commands["motion"].motion_file = str(path)
    cfg.commands["motion"].sampling_mode = "external"
    env = create_env(cfg, count, device)
    try:
        runner_cfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10)
        wm = build_world_model(runner_cfg, env, device)
        actor = build_actor(runner_cfg, wm, device)
        actor.eval()
        n = wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim
        critic = build_mlp(n, runner_cfg.critic_hidden_dims, output_dim=1).to(device).eval()
        assert critic(torch.zeros(2, n, device=device)).shape == (2, 1)
        for label, network in (("dynamics", wm.dynamics), ("actor+encoder", actor), ("critic", critic)):
            assert all(torch.isfinite(p).all() for p in network.parameters())
            print("NETWORK", label, sum(p.numel() for p in network.parameters()))
        obs = env.get_observations()
        dim = 29
        assert env.num_actions == dim and obs["actor"].shape == (count, 6+dim*3)
        assert obs["full_state"].shape == (count, 71) and obs["goal"].shape == (count, 670)
        assert [(t.name, t.goal_dim) for t in actor.task_specs] == [("motion",640), ("velocity",3)]
        assert all(torch.isfinite(obs[k]).all() for k in ("full_state", "actor", "goal"))
        assert abs(env.unwrapped.step_dt - 0.02) < 1e-6
        model = env.unwrapped.sim.mj_model
        print("CHECK", robot, "nq", model.nq, "actions", dim, "sensors", tuple(obs["actor"].shape))
        assert model.nq == 7 + dim
        motion = env.unwrapped.command_manager.get_term("motion").motion
        library = Library(path)
        digest = motion_digest(motion)
        assert digest == library.motion_sha256() and motion.motion_names == library.names
        print("G1 ordered tensors SHA256", digest)
        if path.is_file():
            with np.load(path, allow_pickle=False) as clip:
                assert clip["fps"].item() == 50
        ends = motion.motion_ends.cpu().numpy()
        assert len(ends) == len(motion.motion_names) and ends[-1] == motion.time_step_total
        assert np.all(np.diff(ends) > 0)
        print("LIBRARY", len(ends), "clips", int(ends[-1]), "frames",
              "CUDA peak GiB", round(torch.cuda.max_memory_allocated(device)/2**30, 3))
        # Pick the longest clip for an uninterrupted 10 s preview.
        idx = int(np.diff(ends, prepend=0).argmax())
        start = int(ends[idx-1]) if idx else 0
        frames = min(500, int(ends[idx])-start)
        rows = slice(start, start+frames)
        columns = {model.joint(i).name.split("/")[-1]: int(model.jnt_qposadr[i])
                   for i in range(model.njnt)}
        addr = [columns[name] for name in motion.fk.joint_names]
        assert sorted(addr) == list(range(7, model.nq))
        qpos = np.empty((frames, model.nq), dtype=np.float32)
        qpos[:, :3] = motion.root_pos_w[rows].cpu().numpy()
        qpos[:, 3:7] = motion.root_quat_w[rows].cpu().numpy()
        qpos[:, addr] = motion.joint_pos[rows].cpu().numpy()
        mujoco.mj_saveModel(model, str(work/"preview.mjb"), None)
        np.savez(work/"reference.npz", qpos=qpos, reset=np.zeros(frames, dtype=bool),
                 steps=np.arange(frames), fps=50, robot=robot, kind="reference",
                 motion_name=motion.motion_names[idx])
    finally:
        env.close()
    # Test data stays outside logs so it cannot appear in real training curves.
    mon = Monitor(work, robot, SummaryWriter(str(work)))
    mon.write({"Loss/state": 0.125, "Metrics/motion/error_body_pos": 0.123}, 0, 0.0)
    mon.close()
    acc = EventAccumulator(str(work)).Reload()
    assert "跟踪/身体位置误差_米" in acc.Tags()["scalars"]
    child = dict(os.environ, MUJOCO_GL=os.getenv("VIDEO_GL", "egl"))
    if child["MUJOCO_GL"] == "egl":
        child.setdefault("MUJOCO_EGL_DEVICE_ID", os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    subprocess.run([sys.executable, "render_video.py", str(work/"preview.mjb"),
                    str(work/"reference.npz"), str(work/"reference.mp4")], check=True, env=child)
    if os.environ.get("PUBLISH_PREVIEW", "1") == "1":
        previews = Path("logs/previews")
        previews.mkdir(exist_ok=True, parents=True)
        tmp = previews / f".{work.name}.tmp"
        shutil.copyfile(work / "reference.mp4", tmp)
        tmp.replace(previews / f"{robot}.mp4")
    print("CHECK OK", robot, work, "reference only, no training")


if __name__ == "__main__":
    main(sys.argv[1])
