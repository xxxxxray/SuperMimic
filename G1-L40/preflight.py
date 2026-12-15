"""Only load/reset a two-environment scene. No optimizer, runner or rollout."""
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
from supermimic.scripts.train_utils import create_env, setup_device

from monitor import Monitor


def main(source):
    robot = os.environ["ROBOT"]
    if robot == "PM01":
        from pm01_task import register_pm01
        register_pm01(os.environ["PM01_XML"])
    directory = Path(".runtime") / "checks"
    directory.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=robot+"-", dir=directory))
    device = setup_device()
    if not device.startswith("cuda"):
        raise RuntimeError("CUDA unavailable")
    cfg = load_env_cfg("SuperMimic-GenCoord-" + robot, play=False)
    cfg.commands["motion"].motion_file = str(Path(source).resolve(strict=True))
    cfg.commands["motion"].sampling_mode = "external"
    env = create_env(cfg, 2, device)
    try:
        runner_cfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10)
        wm = build_world_model(runner_cfg, env, device)
        actor = build_actor(runner_cfg, wm, device)
        actor.eval()
        obs = env.get_observations()
        dim = {"G1": 29, "PM01": 24}[robot]
        assert env.num_actions == dim and obs["actor"].shape == (2, 6+dim*3)
        assert all(torch.isfinite(obs[k]).all() for k in ("full_state", "actor", "goal"))
        assert abs(env.unwrapped.step_dt - 0.02) < 1e-6
        model = env.unwrapped.sim.mj_model
        print("CHECK", robot, "nq", model.nq, "actions", dim, "sensors", tuple(obs["actor"].shape))
        assert model.nq == 7 + dim
        with np.load(source, allow_pickle=False) as clip:
            assert clip["fps"].item() == 50
            frames = min(100, len(clip["joint_pos"]))
            qpos = np.concatenate([clip[k][:frames] for k in ("root_pos_w", "root_quat_w", "joint_pos")], axis=1)
        mujoco.mj_saveModel(model, str(work/"preview.mjb"), None)
        np.savez(work/"reference.npz", qpos=qpos, reset=np.zeros(frames, dtype=bool),
                 steps=np.arange(frames), fps=50, robot=robot)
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
    previews = Path("logs/previews")
    previews.mkdir(exist_ok=True, parents=True)
    tmp = previews / f".{work.name}.tmp"
    shutil.copyfile(work / "reference.mp4", tmp)
    tmp.replace(previews / f"{robot}.mp4")
    print("CHECK OK", robot, work, "reference only, no training")


if __name__ == "__main__":
    main(sys.argv[1])
