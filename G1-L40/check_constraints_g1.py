"""对有约束容量告警的 G1 全量评测批次作独立复查，永不参与选优。"""
import argparse
from collections import Counter
from pathlib import Path
import json
import re
import tempfile

import numpy as np

import eval_g1 as ev

BATCH = 256
CLIPS = 129543


def warning_batches(lines):
    """根据两个相邻进度标记定位可能受影响的批次，不能定位到某一条动作。"""
    completed = 0
    warnings = Counter()
    for line in lines:
        match = re.search(r"\[eval\] (\d+)/(\d+) clips", line)
        if match:
            count, total = map(int, match.groups())
            if (total != CLIPS or completed >= CLIPS or count != min(CLIPS, completed + BATCH)):
                raise ValueError("全量评测进度标记不连续或评测批量不符")
            completed = count
        if "nefc overflow" in line and completed < CLIPS:
            warnings[completed] += 1
    if completed != CLIPS:
        raise ValueError("全量评测尚未完成")
    return warnings


def difference(original, repeat):
    if len(original) != len(repeat) or not original:
        raise ValueError("对照批次长度不一致")
    changed = []
    errors = []
    for a, b in zip(original, repeat, strict=True):
        if a["clip"] != b["clip"] or a["frames"] != b["frames"]:
            raise ValueError("对照动作或帧数不一致")
        if a["failed"] != b["failed"]:
            changed.append(a["clip"])
        errors.append(abs(a["normalized_return"] - b["normalized_return"]))
    return dict(changed=changed, mean_abs=float(np.mean(errors)), max_abs=max(errors))


def run(args):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.evaluation.tracking import _eval_env_cfg
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_world_model

    out = args.output
    if out.exists():
        raise FileExistsError(out)
    folder = args.evaluation.resolve()
    summary = ev.read_json(folder / "summary.json")
    if (summary["evaluation_id"] != folder.name or summary["split"] != "full"
            or summary["mode"] != "clean" or not summary["training_list_checked"]
            or summary["clips"] != CLIPS or summary["solver_iterations"] != 20):
        raise ValueError("需要本项目全量无扰动评测")
    step = summary["step"]
    with args.log.open(encoding="utf-8", errors="replace") as stream:
        warnings = warning_batches(stream)
        stream.seek(0)
        if not any(folder.name in line for line in stream):
            raise ValueError("日志与评测目录不符")
    if not warnings:
        raise ValueError("没有在评分期间发现约束容量告警")
    source = ev.snapshot_path(folder.parent.parent, summary["snapshot"])
    if ev.checksum(source) != summary["snapshot_sha256"]:
        raise ValueError("快照已变化")
    config = ev.read_json(folder / "config.json")
    lib = ev.Library(args.motion_file)
    ids = lib.indices(0)
    original = ev.read_json(folder / "per_clip.json")
    if len(original) != CLIPS or len(ids) != CLIPS:
        raise ValueError("动作总数错误")
    device = "cuda:0"
    ev.limit_cuda(torch, device)
    configure_torch_backends()
    state = torch.load(source, weights_only=True, map_location="cpu")
    if state["motion_sha256"] != lib.motion_sha256():
        raise ValueError("训练库指纹不同")
    runner = load_runner_cfg(config)
    actor = ev.load_actor(config, state, step, device)
    batches = {i: dict(warnings=num, original=original[i:i+BATCH]) for i, num in warnings.items()}
    options = argparse.Namespace(mode="clean", video=False)
    with tempfile.TemporaryDirectory() as tmp:
        seed = Path(tmp) / "seed.npz"
        np.savez(seed, joint_names=lib.joints, fps=[50.], **lib.clip(ids[0]))
        for capacity in (250, 500):
            np.random.seed(0)
            torch.manual_seed(0)
            cfg = _eval_env_cfg(ev.TASK, [str(seed)])
            if cfg.sim.njmax != 250 or ev.configure_solver(cfg, config) != 20:
                raise ValueError("默认约束容量或求解器上限发生变化")
            cfg.seed, cfg.scene.num_envs, cfg.sim.njmax = 0, BATCH, capacity
            env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
            try:
                wm = build_world_model(runner, env, device)
                wm.load_bundle(state["world_model"])
                wm.dynamics.eval().requires_grad_(False)
                wm.representation.eval().requires_grad_(False)
                cmd = env.unwrapped.command_manager.get_term("motion")
                with torch.inference_mode():
                    for lo, item in batches.items():
                        parts = ids[lo:lo+BATCH]
                        print(f"njmax={capacity} offset={lo}", flush=True)
                        rows = ev.rollout(env, actor, cmd, [lib.clip(k) for k in parts],
                                          [lib.names[k] for k in parts], options, None, step, wm, runner.wm)
                        item[str(capacity)] = rows
                        item[f"original_vs_{capacity}"] = difference(item["original"], rows)
                        if capacity == 500:
                            item["250_vs_500"] = difference(item["250"], rows)
            finally:
                env.close()
    report = dict(step=step, evaluation_id=folder.name, snapshot_sha256=summary["snapshot_sha256"],
                  log_sha256=ev.checksum(args.log), batch_size=BATCH, batches=batches)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", required=True, type=Path)
    cli.add_argument("--log", required=True, type=Path)
    cli.add_argument("--motion-file", required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
