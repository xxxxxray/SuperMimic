"""Evaluate an existing G1 policy, export it, or replay it in native MuJoCo.

No training entry point is imported. The MJLab evaluation runs in its own
process. Native replay requires only NumPy, MuJoCo and the chosen inference
runtime (ONNX Runtime or PyTorch).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

import numpy as np


TASK = "SuperMimic-GenCoord-G1"
WIDTHS = dict(joint_pos=29, joint_vel=29, root_pos_w=3, root_quat_w=4,
              root_lin_vel_w=3, root_ang_vel_w=3)
SNAPSHOT = re.compile(r"it(\d+)\.pt")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def checksum(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def pin(source, target):
    try:
        os.link(source, target)
    except OSError:
        with source.open("rb") as src, target.open("xb") as dest:
            shutil.copyfileobj(src, dest)


class Library:
    """Read packed arrays by slice, or load ordinary clips one batch at a time."""

    def __init__(self, spec):
        path = Path(spec).expanduser()
        self.packed = path.is_dir() and (path / "motion_ends.npy").is_file()
        if self.packed:
            self.names = read_json(path / "motion_names.json")
            self.joints = read_json(path / "joint_names.json")
            ends = np.load(path / "motion_ends.npy", allow_pickle=False)
            if (ends.shape != (len(self.names),) or not len(ends)
                    or not np.issubdtype(ends.dtype, np.integer)):
                raise ValueError("Invalid packed motion offsets")
            self.offsets = np.r_[0, ends]
            self.lengths = np.diff(self.offsets)
            if np.any(self.lengths < 2):
                raise ValueError("All clips need at least two frames")
            self.fields = {k: np.load(path / f"{k}.npy", mmap_mode="r", allow_pickle=False)
                           for k in WIDTHS}
            if any(self.fields[k].shape != (ends[-1], width) for k, width in WIDTHS.items()):
                raise ValueError("Packed fields disagree with G1 motion offsets")
            if (path / "fps.npy").exists() and np.load(path / "fps.npy").item() != 50:
                raise ValueError("Expected 50 Hz motions")
        else:
            if path.is_file() and path.suffix == ".txt":
                entries = path.read_text(encoding="utf-8").splitlines()
                self.paths = [path.parent / line.strip() for line in entries
                              if line.strip() and not line.lstrip().startswith("#")]
            elif path.is_dir():
                self.paths = sorted(path.glob("*.npz"))
            else:
                self.paths = []
                for part in str(spec).split(","):
                    found = sorted(glob.glob(os.path.expanduser(part.strip())))
                    if not found:
                        raise FileNotFoundError(part)
                    self.paths.extend(map(Path, found))
            if not self.paths or any(p.suffix != ".npz" or not p.is_file() for p in self.paths):
                raise ValueError("Expected an NPZ, quoted glob, list of NPZ paths or packed directory")
            self.names = [p.stem for p in self.paths]
            with np.load(self.paths[0], allow_pickle=False) as z:
                self.joints = z["joint_names"].tolist()
        if len(set(self.names)) != len(self.names) or not all(self.names):
            raise ValueError("Duplicate or empty clip names")
        if len(self.joints) != 29 or len(set(self.joints)) != 29:
            raise ValueError("Expected 29 unique G1 joints")

    def clip(self, i):
        if self.packed:
            lo, hi = self.offsets[i:i + 2]
            data = {k: field[lo:hi] for k, field in self.fields.items()}
        else:
            with np.load(self.paths[i], allow_pickle=False) as z:
                if z["fps"].item() != 50 or z["joint_names"].tolist() != self.joints:
                    raise ValueError(f"Wrong FPS or joint order in {self.paths[i]}")
                data = {k: z[k] for k in WIDTHS}
        n = len(data["joint_pos"])
        for k, width in WIDTHS.items():
            x = np.ascontiguousarray(data[k], dtype=np.float32)
            if n < 2 or x.shape != (n, width) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {k} in {self.names[i]}")
            data[k] = x
        if not np.allclose(np.linalg.norm(data["root_quat_w"], axis=1), 1, atol=1e-3):
            raise ValueError(f"Invalid root quaternion in {self.names[i]}")
        return data

    def indices(self, limit, first=None):
        ids = np.arange(len(self.names))
        if limit and limit < len(ids):
            ids = np.linspace(0, len(ids) - 1, limit, dtype=np.int64)
        if self.packed:
            ids = ids[np.argsort(self.lengths[ids], kind="stable")]
        result = ids.tolist()
        if first is not None:
            chosen = self.names.index(first)
            if chosen in result:
                result.remove(chosen)
            else:
                result.pop()
            result.insert(0, chosen)
        return result

    def motion_sha256(self):
        """Match the actual ordered, typed simulation tensors in reliability._fingerprint."""
        h = hashlib.sha256()
        if self.packed:
            ends = self.offsets[1:].astype(np.int64, copy=False)
        else:
            ends = np.cumsum([len(self.clip(i)["joint_pos"]) for i in range(len(self.names))],
                             dtype=np.int64)
        h.update(f"('motion_ends', {tuple(ends.shape)}, torch.int64)".encode())
        h.update(ends.data)
        for k in ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
                  "joint_pos", "joint_vel"):
            shape = (int(ends[-1]), WIDTHS[k])
            h.update(f"('{k}', {shape}, torch.float32)".encode())
            if self.packed:
                for i in range(0, shape[0], 131072):
                    h.update(np.ascontiguousarray(self.fields[k][i:i+131072], dtype=np.float32).data)
            else:
                for i in range(len(self.names)):
                    h.update(np.ascontiguousarray(self.clip(i)[k], dtype=np.float32).data)
        return h.hexdigest()


def check_split(split, limit, names, training):
    if limit < 0 or (limit and split != "sample"):
        raise ValueError("--limit applies only to the sample split")
    if split in ("validation", "unseen"):
        if training is None:
            raise ValueError("Supply --train-motion-file to check held-out clips")
        overlap = set(names).intersection(training)
        if overlap:
            raise ValueError(f"Overlapping training clips: {sorted(overlap)[:5]}")
    if split == "full" and training is not None and set(names) != set(training):
        raise ValueError("The full evaluation list must match the training list")


def clip_digest(clip):
    digest = hashlib.sha256()
    for field in WIDTHS:
        digest.update(clip[field])
    return digest.hexdigest()


def training_library(config, spec, evaluation_spec, lib):
    """Resolve against the actual run rather than trusting a split label."""
    recorded = config.get("env_cfg", {}).get("commands", {}).get("motion", {}).get("motion_file")
    if isinstance(recorded, list):
        recorded = ",".join(recorded)
    if not recorded:
        raise ValueError("No training motion_file recorded in run_config.json")
    training = lib if spec == evaluation_spec else Library(spec)
    if recorded != spec:
        original = lib if recorded == evaluation_spec else Library(recorded)
        if set(training.names) != set(original.names):
            raise ValueError("--train-motion-file disagrees with run_config.json")
        training = original
    return training


def summarize(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    failed = sum(r["failed"] for r in rows)
    windows = sum(r["wm_windows"] for r in rows)
    total = sum(r["wm_mse8"] * r["wm_windows"] for r in rows if r["wm_windows"])
    return dict(clips=len(rows), failed=failed, success_rate=1 - failed / len(rows),
                wm_windows=windows, wm_mse8=total / windows if windows else None,
                normalized_return=float(np.mean([r["normalized_return"] for r in rows])),
                body_pos=float(np.mean([r["body_pos"] for r in rows])),
                joint_pos=float(np.mean([r["joint_pos"] for r in rows])))


def rank(summary):
    return (summary["success_rate"], summary["normalized_return"],
            -summary["body_pos"], -summary["joint_pos"])


def publish(run, folder, summary):
    """An immutable directory per result. Only the best index may advance."""
    from filelock import FileLock

    best = run / "best"
    best.mkdir(exist_ok=True)
    index = best / (summary["dataset_sha256"] + ".json")
    final = run / "evaluations" / summary["evaluation_id"]
    with FileLock(str(best / ".publish.lock"), timeout=60):
        eligible = (summary["split"] == "full" and summary["mode"] == "clean"
                    and summary["training_list_checked"])
        winner = eligible and (not index.exists() or rank(summary) > rank(read_json(index)))
        summary["best"] = winner
        if not winner:
            (folder / "snapshot.pt").unlink()
        write_json(folder / "summary.json", summary)
        folder.rename(final)
        if winner:
            tmp = best / f".{uuid4().hex}.tmp"
            write_json(tmp, summary)
            os.replace(tmp, index)
    return final


def snapshot_path(run, name):
    if name is None:
        files = [p for p in (run / "snapshots").glob("it*.pt") if SNAPSHOT.fullmatch(p.name)]
        if not files:
            raise FileNotFoundError("No completed snapshots/it*.pt found")
        name = max(files, key=lambda p: int(SNAPSHOT.fullmatch(p.name)[1])).name
    if not SNAPSHOT.fullmatch(name):
        raise ValueError("Use a snapshot basename such as it0004000.pt")
    return run / "snapshots" / name


def load_actor(config, checkpoint, step, device):
    import torch
    from supermimic.models import MultiEncoderAE
    from supermimic.tasks.task_spec import TaskSpec

    cfg = config["runner_cfg"]
    if cfg["representation"] != "gencoord" or cfg["actor_obs"] != "proprio":
        raise ValueError("This evaluator requires a GenCoord proprio policy")
    state = (checkpoint if isinstance(checkpoint, dict)
             else torch.load(checkpoint, map_location="cpu", weights_only=True))
    if state["iteration"] != step:
        raise ValueError("Snapshot iteration does not match the filename")
    # The actor uses MJLab goals directly. Its export is independent of dynamics.
    specs = [TaskSpec(name, width, None) for name, width in (("motion", 640), ("velocity", 3))]
    actor = MultiEncoderAE(obs_dim=93, action_dim=29, task_specs=specs,
                           slot_mix={"motion": 1.0}, latent_dim=cfg["latent_dim"],
                           hidden_dims=tuple(cfg["actor_hidden_dims"]), latent_bc_weight=0.0,
                           history_length=cfg["history_length"])
    actor.load_state_dict(state["actor"], strict=True)
    return actor.to(device).eval().requires_grad_(False)


def install_batch(command, clips, labels, batch_size):
    """Keep one simulation and the FK binding. Only replace the six clip tensors."""
    import torch

    motion = command.motion
    end = np.cumsum([len(c["joint_pos"]) for c in clips])
    starts = np.zeros(batch_size, dtype=np.int64)
    starts[1:len(clips)] = end[:-1]
    starts = torch.as_tensor(starts, device=command.device)
    for name in WIDTHS:
        joined = np.concatenate([c[name] for c in clips])
        setattr(motion, name, torch.from_numpy(joined).to(command.device))
    motion.time_step_total = int(end[-1])
    motion.motion_names = labels
    motion.motion_ends = torch.as_tensor(end, device=command.device)
    command._external_sampling = lambda ids: starts[ids]
    return np.diff(np.r_[0, end]) - 1


def save_reference(folder, env, command, clip, label, obs, goal, action):
    import mujoco as mj
    from supermimic.utils.helpers import extract_action_scale_offset

    uw = env.unwrapped
    scale, offset = extract_action_scale_offset(env)
    term = uw.action_manager.get_term("joint_pos")
    if term.cfg.clip is not None or list(term.target_names) != list(command.motion.fk.joint_names):
        raise ValueError("Unexpected G1 action layout")
    if not np.isclose(uw.step_dt, 0.02):
        raise ValueError("The replay requires 50 Hz control")
    mj.mj_saveModel(uw.sim.mj_model, str(folder / "model.mjb"), None)
    np.savez_compressed(
        folder / "reference.npz", **clip, motion_name=label,
        joint_names=command.motion.fk.joint_names, decimation=uw.cfg.decimation,
        qpos=uw.sim.data.qpos[0].cpu().numpy(), qvel=uw.sim.data.qvel[0].cpu().numpy(),
        scale=scale.flatten().cpu().numpy(), offset=offset.flatten().cpu().numpy(),
        sensor=obs["actor"][0].cpu().numpy(), goal=goal[0].cpu().numpy(),
        action=action[0].cpu().numpy())


class WorldModelMetric:
    """Non-overlapping, open-loop predictions along executed simulator actions."""

    def __init__(self, wm, cfg, context):
        self.wm, self.context = wm, context
        self.weights = {k: 1. / getattr(cfg, attr) ** 2
                        for k, attr in wm.representation.LOSS_WEIGHT_CONFIG.items()}
        self.actions = []

    def record(self, full_state, action, pushed):
        if not self.actions:
            self.start = full_state.clone()
            # Each clip receives at most one kick, including on the first transition.
            self.previous_push = pushed.clone()
        self.actions.append(action.clone())

    def score(self, full_state, alive, pushed, totals):
        import torch

        if len(self.actions) < 8:
            return
        rep = self.wm.representation
        state, aux = rep.represent(self.start), rep.extract_aux_state(self.start)
        for action in self.actions:
            aux, state = self.wm.dynamics(state, action, aux, self.context)
        self.actions.clear()
        pred = rep.loss_blocks(state, aux)
        target = rep.loss_blocks(rep.represent(full_state), rep.extract_aux_state(full_state))
        error = sum((v - target[k]).square().sum(-1) * self.weights[k] for k, v in pred.items())
        error /= sum(v.shape[-1] for v in pred.values())
        # alive is monotone and already excludes terminal steps and batch padding.
        valid = alive & (pushed == self.previous_push)
        totals[:, 0] += torch.where(valid, error, 0.)
        totals[:, 1] += valid


def rollout(env, actor, command, clips, labels, args, folder, step, wm, wm_cfg):
    import torch
    from supermimic.representations import extract_actor_goal
    from supermimic.tasks.task_spec import build_actor_obs_td

    uw, size = env.unwrapped, env.num_envs
    lengths = install_batch(command, clips, labels, size)
    n, device = len(clips), command.device
    obs, _ = env.reset()
    maximum = uw.step_dt * sum(max(0, r.weight) for r in uw.cfg.rewards.values())
    sums = torch.zeros((size, 6), device=device)
    metric = WorldModelMetric(wm, wm_cfg, wm.sim_context.read(uw))
    alive = torch.arange(size, device=device) < n
    failed = torch.zeros_like(alive)
    pushed = torch.zeros_like(alive)
    push_at = torch.zeros(size, dtype=torch.long, device=device)
    push_at[:n] = torch.as_tensor(np.minimum(lengths // 2, 150), device=device)
    history = None
    frames = []
    prior_compute = uw.metrics_manager.compute

    def before_reset():
        # MJLab calls this after reward computation but before resetting done
        # environments. Include even a failing step, never the next episode.
        prior_compute()
        body = (command.body_pos_relative_w - command.robot_body_pos_w).norm(dim=-1).mean(-1)
        joint = (command.joint_pos - command.robot_joint_pos).norm(dim=-1)
        sums[:, 1] += alive
        sums[:, 2] += torch.where(alive, body, 0.)
        sums[:, 3] += torch.where(alive, joint, 0.)
        if folder and args.video and len(frames) < args.video_seconds * 50:
            frames.append(uw.sim.data.qpos[0].clone())

    uw.metrics_manager.compute = before_reset
    try:
        for t in range(int(lengths.max())):
            sensor = obs["actor"]
            history = (sensor[:, None].repeat(1, actor.history_length, 1)
                       if history is None else torch.cat((history[:, 1:], sensor[:, None]), 1))
            goal = extract_actor_goal(obs["goal"])
            action = actor(build_actor_obs_td({"motion": goal}, history))
            metric.record(obs["full_state"], action, pushed)
            if t == 0 and folder:
                save_reference(folder, env, command, clips[0], labels[0], obs, goal, action)
            if args.mode == "push" and t <= 150:
                # Instantaneous world +Y kick after sensing and before physics.
                mask = alive & (push_at == t)
                uw.sim.data.qvel[:, 1] += mask * args.push_speed
                pushed |= mask
            obs, rew, done, _ = env.step(action)
            tm = uw.termination_manager
            sums[:, 0] += torch.where(alive, rew, 0.)
            failed |= alive & tm.terminated.bool() & ~tm.time_outs.bool()
            alive &= ~done.bool()
            metric.score(obs["full_state"], alive, pushed, sums[:, 4:])
            if not alive.any():
                break
    finally:
        uw.metrics_manager.compute = prior_compute
    if alive.any() or not torch.isfinite(sums).all():
        raise RuntimeError("Incomplete or non-finite evaluation")
    data = sums[:n].cpu().numpy()
    flags = torch.stack((failed, pushed), dim=1)[:n].cpu().tolist()
    if frames:
        poses = torch.stack(frames[:int(data[0, 1])]).cpu().numpy()
        reference = reference_poses(uw.sim.mj_model, command.motion.fk.joint_names,
                                    clips[0], len(poses), uw.scene.env_origins[0].cpu().numpy())
        write_trace(folder / "clip.npz", poses, labels[0], step, reference)
    return [dict(clip=name, frames=int(length) + 1, evaluated_steps=int(row[1]),
                 normalized_return=min(1.0, float(row[0]) / (maximum * int(length))),
                 body_pos=float(row[2] / row[1]), joint_pos=float(row[3] / row[1]),
                 wm_windows=int(row[5]), wm_mse8=float(row[4] / row[5]) if row[5] else None,
                 failed=flag[0], pushed=flag[1])
            for name, length, row, flag in zip(labels, lengths, data, flags, strict=True)]


def reference_poses(model, names, clip, count, origin):
    """Policy step t tracks frame t+1. Resolve qpos columns from the MJCF names."""
    addresses = {model.joint(i).name.split("/")[-1]: int(model.jnt_qposadr[i])
                 for i in range(1, model.njnt)}
    if (model.nq != 36 or len(names) != 29 or set(names) != set(addresses)
            or sorted(addresses.values()) != list(range(7, 36))):
        raise ValueError("G1 reference joints do not match model qpos addresses")
    rows = slice(1, count + 1)
    result = np.empty((count, model.nq), np.float32)
    result[:, :3] = clip["root_pos_w"][rows] + origin
    result[:, 3:7] = clip["root_quat_w"][rows]
    result[:, [addresses[n] for n in names]] = clip["joint_pos"][rows]
    return result


def write_trace(path, poses, name, step, reference):
    np.savez_compressed(path, qpos=np.asarray(poses, dtype=np.float32), robot="G1", fps=50.,
                        reset=np.zeros(len(poses), bool), steps=np.full(len(poses), step, np.int64),
                        motion_name=name, kind="eval", reference_qpos=reference)


def render(folder, stem):
    child = dict(os.environ, MUJOCO_GL=os.getenv("VIDEO_GL", "egl" if os.name != "nt" else "glfw"))
    if child["MUJOCO_GL"] == "egl":
        child.setdefault("MUJOCO_EGL_DEVICE_ID", os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    subprocess.run([sys.executable, str(Path(__file__).with_name("render_video.py")),
                    str(folder / "model.mjb"), str(folder / (stem + ".npz")),
                    str(folder / (stem + ".mp4"))], env=child, check=True)


def evaluate(args):
    run = args.run_dir.resolve()
    source = snapshot_path(run, args.snapshot)
    step = int(SNAPSHOT.fullmatch(source.name)[1])
    destination = run / "evaluations"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination, prefix=".work-") as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        pin(source, folder / "snapshot.pt")
        config = read_json(run / "run_config.json")
        write_json(folder / "config.json", config)
        lib = Library(args.motion_file)
        training = None
        if args.train_motion_file:
            training = training_library(config, args.train_motion_file, args.motion_file, lib)
        check_split(args.split, args.limit, lib.names, training.names if training else None)
        ids = lib.indices(args.limit, args.clip)
        if args.max_envs <= 0 or args.video_seconds <= 0 or not 0 < args.push_speed <= 4:
            raise ValueError("Check --max-envs, --video-seconds and --push-speed (0,4]")
        batch_size = min(len(ids), args.max_envs)
        # MJLab's pinned loader reads even packed input into GPU RAM. Initialize
        # FK on one clip, then substitute only the current batch in install_batch.
        seed = Path(tmp) / "seed.npz"
        np.savez(seed, joint_names=lib.joints, fps=[50.], **lib.clip(ids[0]))
        os.environ.setdefault("MUJOCO_GL", "disable")
        import torch
        state = torch.load(folder / "snapshot.pt", map_location="cpu", weights_only=True)
        if training is not None:
            expected = state.get("motion_sha256")
            if not expected or expected != training.motion_sha256():
                raise ValueError("训练库与快照记录的有序张量 SHA-256 不一致，拒绝选优或标记未见集")
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.utils.torch import configure_torch_backends
        from supermimic.evaluation.tracking import _eval_env_cfg
        from supermimic.runners.run_config import load_runner_cfg
        from supermimic.runners.supermimic_runner import build_world_model

        configure_torch_backends()
        torch.manual_seed(0)
        np.random.seed(0)
        cfg = _eval_env_cfg(TASK, [str(seed)])
        cfg.seed = 0
        cfg.scene.num_envs = batch_size
        runner_cfg = load_runner_cfg(config)
        actor = load_actor(config, state, step, args.device)
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
        rows, digests = [], {}
        try:
            wm = build_world_model(runner_cfg, env, args.device)
            wm.load_bundle(state["world_model"])
            del state
            wm.dynamics.eval().requires_grad_(False)
            wm.representation.eval().requires_grad_(False)
            cmd = env.unwrapped.command_manager.get_term("motion")
            with torch.inference_mode():
                for lo in range(0, len(ids), batch_size):
                    batch = ids[lo:lo + batch_size]
                    clips = [lib.clip(i) for i in batch]
                    labels = [lib.names[i] for i in batch]
                    for name, clip in zip(labels, clips, strict=True):
                        digests[name] = clip_digest(clip)
                    rows.extend(rollout(env, actor, cmd, clips, labels, args,
                                        None if lo else folder, step, wm, runner_cfg.wm))
                    print(f"[eval] {len(rows)}/{len(ids)} clips", flush=True)
        finally:
            env.close()
        if training and training is not lib and args.split != "sample":
            seen = set(digests.values())
            for i, name in enumerate(training.names):
                digest = clip_digest(training.clip(i))
                if args.split == "full" and digests[name] != digest:
                    raise ValueError(f"Changed data for training clip {name}")
                if args.split in ("validation", "unseen") and digest in seen:
                    raise ValueError(f"Renamed copy of training clip {name} in held-out set")
        fingerprint = hashlib.sha256(json.dumps([lib.joints, digests], sort_keys=True).encode())
        evaluation_id = f"it{step:07d}-{args.split}-{args.mode}-{uuid4().hex[:10]}"
        summary = dict(evaluation_id=evaluation_id, robot="G1", step=step, snapshot=source.name,
                       snapshot_sha256=checksum(folder / "snapshot.pt"), split=args.split,
                       mode=args.mode, training_list_checked=training is not None,
                       dataset_sha256=fingerprint.hexdigest(), motion_name=rows[0]["clip"],
                       pushed=sum(r["pushed"] for r in rows),
                       push_speed=args.push_speed if args.mode == "push" else 0.,
                       **summarize(rows))
        write_json(folder / "per_clip.json", rows)
        final = publish(run, folder, summary)
        print(f"[eval] {final}\n{json.dumps(summary)}", flush=True)
        if args.video:
            render(final, "clip")


def result_dir(args):
    if args.evaluation != "best":
        folder = Path(args.evaluation).resolve()
    else:
        if not args.run_dir:
            raise ValueError("--evaluation best requires --run-dir")
        indices = list((args.run_dir / "best").glob("*.json"))
        if len(indices) != 1:
            raise ValueError("Need exactly one best result, otherwise select --evaluation PATH")
        folder = (args.run_dir / "evaluations" / read_json(indices[0])["evaluation_id"]).resolve()
    if args.run_dir and folder.parent != (args.run_dir / "evaluations").resolve():
        raise ValueError("Evaluation does not belong to this run")
    if folder.name != read_json(folder / "summary.json")["evaluation_id"]:
        raise ValueError("Mismatched result directory")
    return folder


def export_graphs(actor, reference, out):
    import onnx
    import onnxruntime as ort
    import torch

    class MotionPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.obs_norm = actor.obs_normalizer
            self.goal_norm = actor.goal_normalizers["motion"]
            self.encoder = actor.encoders["motion"]
            self.decoder = actor.decoder

        def forward(self, history, goal):
            z = torch.tanh(self.encoder(self.goal_norm(goal)))
            h = self.obs_norm(history).flatten(start_dim=1)
            return self.decoder(torch.cat((z, h), dim=1))

    model = MotionPolicy().eval().requires_grad_(False)
    inputs = (torch.from_numpy(reference["sensor"]).reshape(1, 1, 93).repeat(1, actor.history_length, 1),
              torch.from_numpy(reference["goal"]).reshape(1, 640))
    pt = out / "policy.pt"
    graph = out / "policy.onnx"
    with torch.no_grad():
        traced = torch.jit.trace(model, inputs)
        traced.save(str(pt))
        # The pinned torch supports the legacy exporter used by SuperMimic.
        opts = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(model, inputs, str(graph), input_names=["history", "goal"],
                          output_names=["action"], opset_version=17, **opts)
        onnx.checker.check_model(str(graph))
        session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        restored = torch.jit.load(str(pt), map_location="cpu").eval()
        largest = 0.
        for values in (inputs, tuple(x * 0.9 for x in inputs), tuple(torch.zeros_like(x) for x in inputs)):
            target = model(*values).numpy()
            if values is inputs:
                # GPU TF32 vs full precision CPU can differ slightly.
                np.testing.assert_allclose(target[0], reference["action"], atol=0.02, rtol=0.02)
            ort_action = session.run(None, {"history": values[0].numpy(), "goal": values[1].numpy()})[0]
            for actual in (restored(*values).numpy(), ort_action):
                if not np.isfinite(actual).all():
                    raise ValueError("Non-finite policy output")
                np.testing.assert_allclose(actual, target, atol=1e-4, rtol=1e-4)
                largest = max(largest, float(np.max(np.abs(actual - target))))
    return largest


def export(args):
    folder = result_dir(args)
    summary = read_json(folder / "summary.json")
    checkpoint = folder / "snapshot.pt"
    if not checkpoint.exists():
        checkpoint = snapshot_path(folder.parent.parent, summary["snapshot"])
    if (folder / "export").exists():
        raise FileExistsError(folder / "export")
    os.environ.setdefault("MUJOCO_GL", "disable")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".export-") as stage:
        tmp = Path(stage)
        pin(checkpoint, tmp / "checked.pt")
        if checksum(tmp / "checked.pt") != summary["snapshot_sha256"]:
            raise ValueError("Refusing to export changed weights")
        actor = load_actor(read_json(folder / "config.json"), tmp / "checked.pt", summary["step"], "cpu")
        out = tmp / "export"
        out.mkdir()
        with np.load(folder / "reference.npz", allow_pickle=False) as ref:
            error = export_graphs(actor, ref, out)
            contract = dict(task=TASK, step=summary["step"], snapshot_sha256=summary["snapshot_sha256"],
                            joint_names=ref["joint_names"].tolist(), scale=ref["scale"].tolist(),
                            offset=ref["offset"].tolist(), control_hz=50, quaternion="wxyz",
                            history=[1, actor.history_length, 93], goal=[1, 640], action=[1, 29],
                            observation=["projected_gravity", "gyro", "joint_pos_rel",
                                         "joint_vel", "previous_raw_action"],
                            goal_frame_stride=5, goal_frames=10, first_target_offset=1,
                            max_abs_export_error=error, sha256={p.name: checksum(p) for p in
                            (out / "policy.pt", out / "policy.onnx", folder / "reference.npz",
                             folder / "model.mjb")})
        write_json(out / "contract.json", contract)
        out.rename(folder / "export")
    print(f"[export] {folder / 'export'} max_abs_error={error:.3g}")


def rotation_matrix(q):
    """Batched unit WXYZ quaternions to world-from-local rotation matrices."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                     2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                     2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
                    axis=-1).reshape(q.shape[:-1] + (3, 3))


def replay_features(qpos, qvel, action, offset, command, rotations, frame):
    root = rotation_matrix(qpos[3:7])
    sensor = np.concatenate((-root[2], qvel[3:6], qpos[7:] - offset, qvel[6:], action))
    indices = np.minimum(frame + 1 + 5 * np.arange(10), len(command) - 1)
    rel = root.T @ rotations[indices]
    goal = np.concatenate((command[indices].ravel(), rel[:, :, :2].ravel()))
    return sensor.astype(np.float32), goal.astype(np.float32)


def native_policy(folder, backend):
    if backend == "torch":
        import torch
        policy = torch.jit.load(str(folder / "policy.pt"), map_location="cpu").eval()

        @torch.inference_mode()
        def act(history, goal):
            return policy(torch.from_numpy(history), torch.from_numpy(goal)).numpy()[0]
    else:
        import onnxruntime as ort
        policy = ort.InferenceSession(str(folder / "policy.onnx"), providers=["CPUExecutionProvider"])

        def act(history, goal):
            return policy.run(None, dict(history=history, goal=goal))[0][0]
    return act


def replay(args):
    import mujoco as mj

    folder = result_dir(args)
    out = folder / "export"
    contract = read_json(out / "contract.json")
    if any((folder / f"replay.{ext}").exists() for ext in ("npz", "mp4", "json")):
        raise FileExistsError("Replay already exists, original will not be overwritten")
    policy = out / ("policy.pt" if args.backend == "torch" else "policy.onnx")
    model_path, reference = folder / "model.mjb", folder / "reference.npz"
    for path in (policy, model_path, reference):
        if checksum(path) != contract["sha256"][path.name]:
            raise ValueError(f"Replay component changed: {path}")
    model = mj.MjModel.from_binary_path(str(model_path))
    with np.load(reference, allow_pickle=False) as archive:
        ref = dict(archive)
    names = [model.joint(i).name.split("/")[-1] for i in range(1, model.njnt)]
    if ((model.nq, model.nv, model.nu) != (36, 35, 29)
            or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or names != contract["joint_names"]
            or sorted(model.actuator_trnid[:, 0].tolist()) != list(range(1, 30))
            or not np.isclose(model.opt.timestep * ref["decimation"].item(), .02)):
        raise ValueError("Unexpected G1 model, actuator mapping or control period")
    # The CPU model stored in the MJB predates Warp's per-environment startup event.
    for i in range(model.ngeom):
        if re.fullmatch(r"(left|right)_foot[1-7]_collision", model.geom(i).name.split("/")[-1]):
            model.geom_friction[i, 0] = 1.
    data = mj.MjData(model)
    data.qpos[:] = ref["qpos"]
    data.qvel[:] = ref["qvel"]
    mj.mj_forward(model, data)
    policy_fn = native_policy(out, args.backend)
    command = np.column_stack((ref["joint_pos"], ref["joint_vel"]))
    rotations = rotation_matrix(ref["root_quat_w"].astype(np.float64))
    action = np.zeros(29, np.float32)
    history = np.empty(contract["history"], dtype=np.float32)
    poses, failure = [], None
    for t in range(len(command) - 1):
        sensor, goal = replay_features(data.qpos, data.qvel, action, ref["offset"], command, rotations, t)
        if t == 0:
            np.testing.assert_allclose(sensor, ref["sensor"], atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(goal, ref["goal"], atol=1e-4, rtol=1e-4)
            history[:] = sensor
        else:
            history[0, :-1] = history[0, 1:]
            history[0, -1] = sensor
        action = policy_fn(history, goal[None])
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid action in native replay")
        target = action * ref["scale"] + ref["offset"]
        data.ctrl[:] = target[model.actuator_trnid[:, 0] - 1]
        mj.mj_step(model, data, nstep=int(ref["decimation"]))
        if not np.isfinite(data.qpos).all() or not np.isclose(data.time, (t + 1) * .02):
            raise RuntimeError("Unstable native simulation")
        poses.append(data.qpos.copy())
        if abs(data.qpos[2] - ref["root_pos_w"][t + 1, 2]) > .25:
            failure = "height"
        elif abs(rotation_matrix(data.qpos[3:7])[2, 2] - rotations[t + 1, 2, 2]) > .8:
            failure = "tilt"
        if failure:
            break
    report = dict(backend=args.backend, motion_name=str(ref["motion_name"].item()),
                  steps=len(poses), total_steps=len(command) - 1, failure=failure)
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        tmp = Path(stage)
        shown = poses[:args.video_seconds * 50]
        target_poses = reference_poses(model, names, ref, len(shown),
                                       ref["qpos"][:3] - ref["root_pos_w"][0])
        write_trace(tmp / "replay.npz", shown, report["motion_name"], contract["step"], target_poses)
        write_json(tmp / "replay.json", report)
        for suffix in ("npz", "json"):
            pin(tmp / f"replay.{suffix}", folder / f"replay.{suffix}")
    print(f"[native replay] {json.dumps(report)}")
    if args.video:
        render(folder, "replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval", help="Evaluate one saved GenCoord G1 checkpoint")
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--snapshot", help="itXXXXXXX.pt, default latest")
    ev.add_argument("--motion-file", required=True, help="NPZ, glob, list, manifest or packed directory")
    ev.add_argument("--train-motion-file", help="Training list for full or held-out checks")
    ev.add_argument("--split", choices=("sample", "full", "validation", "unseen"), default="sample")
    ev.add_argument("--limit", type=int, default=0, help="Uniform sample count, 0 means all")
    ev.add_argument("--clip", help="Put the named clip first for video and replay, without .npz")
    ev.add_argument("--max-envs", type=int, default=512)
    ev.add_argument("--device", default="cuda:0")
    ev.add_argument("--mode", choices=("clean", "push"), default="clean")
    ev.add_argument("--push-speed", type=float, default=1.0)
    ex = sub.add_parser("export", help="Export and verify TorchScript and ONNX")
    rp = sub.add_parser("replay", help="Closed-loop CPU MuJoCo simulation")
    rp.add_argument("--backend", choices=("onnx", "torch"), default="onnx")
    for p in (ex, rp):
        p.add_argument("--run-dir", type=Path)
        p.add_argument("--evaluation", default="best", help="Evaluation folder, or best with --run-dir")
    for p in (ev, rp):
        p.add_argument("--video", action="store_true")
        p.add_argument("--video-seconds", type=int, default=10)
    args = parser.parse_args()
    if getattr(args, "video_seconds", 1) < 1:
        parser.error("--video-seconds must be positive")
    {"eval": evaluate, "export": export, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
