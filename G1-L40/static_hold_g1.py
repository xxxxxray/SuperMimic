"""使用固定参考姿态，对同一快照成对评测无扰动保持能力和水平推扰恢复能力。"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from eval_g1 import (Library, checksum, limit_cuda, load_actor, pin,
                     policy_step, read_json, snapshot_path, write_json)

SPEEDS = (0.5, 1., 2., 3., 4.)
COUNT, STEPS, KICK = 40, 600, 150


def summarize(trace, pushed):
    """各行是一个环境，列依次为根部 XY、水平速度、关节 RMS、高度和投影重力 z。"""
    if trace.shape != (COUNT, STEPS, 6) or not np.isfinite(trace).all():
        raise ValueError("轨迹长度或数值异常")
    pre = trace[:, 100:KICK]
    end = trace[:, -50:]
    post = trace[:, KICK:]
    fell = (trace[:, :, 4] < .35) | (1 + trace[:, :, 5] > .7)
    base = pre[:, :, 3].mean(1, keepdims=True)
    ok = (post[:, :, 2] < .1) & (post[:, :, 3] < base + .03)
    # 与固定版 sm-push-test 一致，使用最后一次超标后的持续稳定区间。
    offset = np.where(ok, 0, np.arange(1, post.shape[1]+1)).max(axis=1)
    settled = (offset < post.shape[1]) & ~fell.any(axis=1)
    displacement = np.linalg.norm(trace[:, -1, :2]-trace[:, 0, :2], axis=1)
    path = np.linalg.norm(np.diff(trace[:, :, :2], axis=1), axis=2).sum(axis=1)
    rows = []
    for i in range(COUNT):
        first = np.flatnonzero(fell[i])
        rows.append(dict(env=i, speed=SPEEDS[i // 8] if pushed else 0.,
                         direction_deg=(i % 8)*45 if pushed else None,
                         fell=bool(first.size), fall_step=int(first[0])+1 if first.size else None,
                         settled=bool(settled[i]),
                         settle_s=float(offset[i]/50) if pushed and settled[i] else None,
                         displacement_m=float(displacement[i]), path_m=float(path[i]),
                         pre_speed_median=float(np.median(pre[i, :, 2])),
                         final_speed_median=float(np.median(end[i, :, 2]))))
    return dict(pushed=pushed, count=COUNT, fell=int(fell.any(axis=1).sum()),
                settled=int(settled.sum()), fell_before_kick=int(fell[:, :KICK].any(axis=1).sum()),
                pre_speed_median=float(np.median(pre[:, :, 2])),
                pre_joint_rms_median=float(np.median(pre[:, :, 3])),
                final_speed_median=float(np.median(end[:, :, 2])),
                displacement_median_m=float(np.median(displacement)),
                path_median_m=float(np.median(path)), rows=rows)


def validate_reference(lib):
    if len(lib.names) != 1:
        raise ValueError("只接受一个静态参考动作")
    clip = lib.clip(0)
    if len(clip["joint_pos"]) < STEPS + 50:
        raise ValueError("静态参考长度不足 13 秒")
    for k, v in clip.items():
        if not np.all(v == v[0]) or ("vel" in k and np.any(v != 0)):
            raise ValueError(f"参考动作未保持静态，检查 {k}")


def run(args):
    os.environ.setdefault("MUJOCO_GL", "disable")
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.evaluation.tracking import _eval_env_cfg

    source = snapshot_path(args.run_dir, args.snapshot)
    step = int(source.stem[2:])
    config = read_json(args.run_dir / "run_config.json")
    solver = args.iterations or config["local"]["solver_iterations"]
    lib = Library(str(args.reference))
    validate_reference(lib)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    key = f"{source.stem}-solver{solver}-{'push' if args.push else 'control'}"
    if any((out / (key + ext)).exists() for ext in (".json", ".npz")):
        raise FileExistsError(key)
    device = "cuda:0"
    limit_cuda(torch, device)
    configure_torch_backends()
    torch.manual_seed(0)
    np.random.seed(0)
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state.get("motion_sha256") != config["local"]["motion_sha256"]:
        raise ValueError("快照与运行数据不一致")
    actor = load_actor(config, state, step, device)
    cfg = _eval_env_cfg("SuperMimic-GenCoord-G1", [str(args.reference)] * COUNT)
    cfg.seed = 0
    cfg.scene.num_envs = COUNT
    cfg.sim.mujoco.iterations = solver
    for name in ("anchor_pos", "anchor_ori"):
        cfg.terminations.pop(name, None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    try:
        uw = env.unwrapped
        cmd = uw.command_manager.get_term("motion")
        if (uw.sim.mj_model.opt.iterations != solver or not np.isclose(uw.step_dt, .02)
                or list(cmd.motion.fk.joint_names) != list(lib.joints)):
            raise RuntimeError("仿真配置或关节顺序不匹配")
        ends = cmd.motion.motion_ends
        if len(ends) != COUNT:
            raise RuntimeError("静态参考副本数不一致")
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        cmd._external_sampling = lambda ids: starts[ids]
        robot = uw.scene["robot"]
        target = torch.as_tensor(lib.clip(0)["joint_pos"][0], device=device)
        angles = (torch.arange(8, device=device) * (2*torch.pi/8)).repeat(5)
        mag = torch.tensor(SPEEDS, device=device).repeat_interleave(8)
        kick = torch.stack([mag*torch.cos(angles), mag*torch.sin(angles)], -1)
        trace, resets, history = [], [], None
        with torch.inference_mode():
            obs, _ = env.reset()
            for t in range(STEPS):
                history, _, action = policy_step(actor, obs, history)
                obs, _, done, _ = env.step(action)
                resets.append(done.clone())
                data = robot.data
                if args.push and t == KICK:
                    velocity = data.root_link_vel_w.clone()
                    velocity[:, :2] += kick
                    robot.write_root_link_velocity_to_sim(velocity)
                trace.append(torch.cat((data.root_link_pos_w[:, :2],
                    data.root_link_lin_vel_w[:, :2].norm(dim=1, keepdim=True),
                    (data.joint_pos-target).square().mean(dim=1, keepdim=True).sqrt(),
                    data.root_link_pos_w[:, 2:3], data.projected_gravity_b[:, 2:3]), dim=1))
            if torch.stack(resets).any():
                raise RuntimeError("发生提前重置，不得拼接重试")
            values = torch.stack(trace, 1).cpu().numpy()
    finally:
        env.close()
    report = summarize(values, args.push)
    report.update(step=step, snapshot_sha256=checksum(source), solver_iterations=solver,
                  reference_sha256=checksum(args.reference), seed=0, frequency=50)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base = Path(tmp) / key
        np.savez_compressed(base.with_suffix(".npz"), data=values)
        write_json(base.with_suffix(".json"), report)
        for ext in (".npz", ".json"):
            pin(base.with_suffix(ext), out / (key + ext))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--snapshot", required=True)
    cli.add_argument("--reference", type=Path, required=True, help="sm-push-test 生成的静态参考 NPZ")
    cli.add_argument("--iterations", type=int, choices=[10, 20], help="默认采用快照运行配置")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--push", action="store_true", help="加入推扰，默认全程无扰动")
    run(cli.parse_args())
