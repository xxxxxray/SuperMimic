"""只用固定版 SuperMimic 的配置解析器核对四卡 G1 计划。"""
import os
from pathlib import Path
import sys

from schedule_g1 import planned_rounds


TASK = "SuperMimic-GenCoord-G1"
DATA = Path("data/bones_seed/packed_final")


def check(argv):
    if not argv or argv[0] != TASK:
        raise ValueError(f"首个参数必须为 {TASK}")
    # 上游配置模块在 torchrun 内导入时会将可见卡缩减为单卡。
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("请在 torchrun 之前单独核对四卡计划")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible != "0,1,2,3":
        raise ValueError(f"CUDA_VISIBLE_DEVICES 应为 0,1,2,3，收到 {visible!r}")

    from supermimic.scripts.train import TrainConfig, mjlab, tyro
    from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES

    cfg = tyro.cli(
        TrainConfig,
        args=argv[1:],
        default=TrainConfig.from_task(argv[0]),
        config=mjlab.TYRO_FLAGS,
        add_help=False,
    )
    r, env = cfg.runner, cfg.env
    rounds = planned_rounds(r.max_iterations)
    motion = cfg.motion_file or ""
    if "," in motion or Path(motion).parts[-3:] != DATA.parts:
        raise ValueError(f"动作库应为单个以 {DATA} 结尾的目录，收到 {motion!r}")
    fields = (
        ("num_envs", cfg.num_envs, 2048),
        ("env.seed", env.seed, 0),
        ("env.sim.mujoco.timestep", env.sim.mujoco.timestep, 0.005),
        ("env.decimation", env.decimation, 4),
        ("env.sim.mujoco.iterations", env.sim.mujoco.iterations, 20),
        ("runner.representation", r.representation, "gencoord"),
        ("runner.actor_obs", r.actor_obs, "proprio"),
        ("runner.use_critic", r.use_critic, True),
        ("runner.buffer_size", r.buffer_size, 1000),
        ("runner.history_length", r.history_length, 10),
        ("NUM_GOAL_FRAMES", NUM_GOAL_FRAMES, 10),
        ("GOAL_FRAME_STRIDE", GOAL_FRAME_STRIDE, 5),
        ("runner.latent_dim", r.latent_dim, 32),
        ("runner.wm.batch_size", r.wm.batch_size, 1024),
        ("runner.wm.horizon", r.wm.horizon, 8),
        ("runner.wm.lr", r.wm.lr, 0.0004),
        ("runner.policy.batch_size", r.policy.batch_size, 2048),
        ("runner.policy.horizon", r.policy.horizon, 32),
        ("runner.policy.lr", r.policy.lr, 0.0004),
        ("runner.policy.noise", r.policy.noise, 0.1),
        ("runner.policy.gamma", r.policy.gamma, 0.99),
        ("runner.policy.lam", getattr(r.policy, "lam", None), 0.95),
        ("runner.noise_final", r.noise_final, None),
        ("runner.clean_action_frac", r.clean_action_frac, 0.0),
        ("runner.lr_schedule", r.lr_schedule, "cosine"),
        ("runner.lr_decay_iters", r.lr_decay_iters, 250000),
        ("runner.lr_final_ratio", r.lr_final_ratio, 0.03),
    )
    errors = [f"{name} 应为 {expected!r}，收到 {actual!r}"
              for name, actual, expected in fields if actual != expected]
    if errors:
        raise ValueError("四卡 G1 计划不符\n" + "\n".join(errors))
    print(f"配置解析通过　{TASK}　GPU {visible}　累计目标 {rounds.stop - 1:,} 轮")
    print(f"动作库 {motion}")
    print(f"每卡 {cfg.num_envs:,} 个环境　四卡合计 {cfg.num_envs * 4:,} 个环境")
    hz = 1.0 / env.sim.mujoco.timestep
    print(f"仿真 {hz:g} Hz　控制 {hz / env.decimation:g} Hz")
    for name, value, _ in fields:
        print(f"  {name} = {value}")
    print("仅核对解析出的配置。未加载动作库、构建环境、启动进程组或训练。")


if __name__ == "__main__":
    check(sys.argv[1:])
