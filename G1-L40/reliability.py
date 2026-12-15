"""Local checkpoint and health layer for Camtrixxx/SuperMimic a6ae3e2.

Import after the upstream train module binds the process to its GPU.
No simulator, accelerator, process group or training job is started on import.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from schedule_g1 import MAX_ROUNDS, MILESTONES, planned_rounds


GIB = 1 << 30
FORMAT = "supermimic-g1-a6ae3e2-v2"  # iteration counts completed rounds.


@dataclass(frozen=True)
class Settings:
    state_interval: int = 5000
    state_keep: int = 2
    snapshot_keep: int = 3
    check_interval: int = 10
    sync_interval: int = 1000
    eval_interval: int = 4000
    grad_limit: float = 10000.0
    min_free_gib: float = 1.0
    milestones: tuple[int, ...] = MILESTONES

    @classmethod
    def read(cls):
        values = {}
        for key, default in asdict(cls()).items():
            raw = os.environ.get(key.upper())
            if raw is not None:
                values[key] = (tuple(int(i) for i in raw.split(",") if i.strip())
                               if key == "milestones" else type(default)(raw))
        values["milestones"] = tuple(sorted(set(MILESTONES).union(values.get("milestones", ()))))
        cfg = cls(**values)
        for key, value in asdict(cfg).items():
            if key == "milestones":
                if any(not 1 <= i <= MAX_ROUNDS for i in value):
                    raise ValueError(f"MILESTONES 必须在 1 到 {MAX_ROUNDS} 之间")
            elif not math.isfinite(value) or (value < 0 if key == "eval_interval" else value <= 0):
                raise ValueError(f"Invalid {key.upper()}")
        return cfg


def _fsync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic(path, write):
    """Publish only after close and fsync, never truncate an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
        temp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
            _fsync_dir(path.parent)
        finally:
            f.close()
            temp.unlink(missing_ok=True)


def _json(path, data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode()
    _atomic(path, lambda f: f.write(encoded))


def _save(path, payload):
    _atomic(path, lambda f: torch.save(payload, f))


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _room(folder, needed, reserve):
    free = shutil.disk_usage(folder).free
    if free < needed + reserve * GIB:
        raise OSError(28, f"{folder} has {free/GIB:.2f} GiB free, "
                         f"need {needed/GIB:.2f} GiB + {reserve:.2f} GiB reserve")
    return free / GIB


def _event(folder, rank, kind, **fields):
    row = dict(time=time.time(), rank=rank, event=kind, **fields)
    print(f"[recovery] {json.dumps(row, ensure_ascii=False)}", flush=True)
    with (folder / f"reliability-rank{rank}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _gather(obj):
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, obj)
    return result


def _phase(rank, func, *, main=False):
    """Propagate I/O failures before another rank enters a new collective."""
    value = error = None
    if not main or rank == 0:
        try:
            value = func()
        except Exception as exc:
            error = exc
    results = _gather((repr(error) if error else None, value))
    if error is not None:
        raise error
    for i, (message, _) in enumerate(results):
        if message:
            raise RuntimeError(f"rank {i} failed: {message}")
    return results[0][1] if main else [val for _, val in results]


def _rng(device):
    name, keys, index, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), index, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None)


def _restore_rng(data, device):
    random.setstate(data["python"])
    name, keys, *rest = data["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(data["torch"])
    if data["cuda"] is not None:
        torch.cuda.set_rng_state(data["cuda"], device)


def _walk(data):
    if isinstance(data, dict):
        for value in data.values():
            yield from _walk(value)
    elif isinstance(data, (tuple, list)):
        for value in data:
            yield from _walk(value)
    elif torch.is_tensor(data):
        yield data


def _size(data):
    return sum(t.numel() * t.element_size() for t in _walk(data))


def _assert_finite(data):
    # aminmax reduces directly over the replay tensor. isfinite(t) on the
    # entire buffer would allocate hundreds of MiB per GPU at checkpoint time.
    by_device = {}
    for t in _walk(data):
        if t.is_floating_point() and t.numel():
            by_device.setdefault(t.device, []).extend(torch.aminmax(t.detach()))
    for values in by_device.values():
        if not torch.isfinite(torch.stack(values)).all().item():
            raise FloatingPointError("non-finite replay, simulator or sampler state")


def _model(r):
    critic = getattr(r.policy_learner, "critic", None)
    return dict(world_model=r._wm.bundle(), actor=r.policy_learner.actor.state_dict(),
                critic=critic.state_dict() if critic is not None else None)


def _shared(r):
    return dict(**_model(r), optimizers=[o.state_dict() for o in r._all_optimizers()])


def motion_digest(motion):
    # Hash the actual, ordered motion tensors once per launch. Path aliases,
    # copied libraries and unpacking a packed library do not change the digest.
    digest = hashlib.sha256()
    for key in ("motion_ends", "root_pos_w", "root_quat_w", "root_lin_vel_w",
                "root_ang_vel_w", "joint_pos", "joint_vel"):
        v = getattr(motion, key)
        digest.update(str((key, tuple(v.shape), v.dtype)).encode())
        for part in v.split(131072):
            digest.update(part.detach().cpu().contiguous().numpy().data)
    return digest.hexdigest()


def _fingerprint(r):
    cfg = asdict(r.cfg)
    for key in ("rank", "run_name", "max_iterations", "save_interval", "log_interval"):
        cfg.pop(key, None)
    return json.loads(json.dumps(dict(
        version=FORMAT, task=r.task_id, config=cfg, num_envs=r.env.num_envs,
        dt=r.env.unwrapped.step_dt, decimation=r.env.unwrapped.cfg.decimation,
        solver_iterations=int(r.env.unwrapped.sim.mj_model.opt.iterations),
        base_seed=int(r.env.unwrapped.cfg.seed) - r.cfg.rank,
        joints=list(r.motion.fk.joint_names), bodies=list(r.motion_cmd.cfg.body_names),
        motion_sha256=motion_digest(r.motion),
        optimizers=[type(opt).__name__ for opt in r._all_optimizers()],
    ), default=str))


def _assert_synced(r, *, optimizers=False):
    """Compare full parameter/buffer bytes, including critic and normalization."""
    def digest():
        h = hashlib.sha256()
        for t in _walk(_shared(r) if optimizers else _model(r)):
            value = t.detach().cpu().contiguous()
            if value.is_floating_point() and not np.isfinite(value.numpy()).all():
                raise FloatingPointError("non-finite weights, statistics or optimizer state")
            h.update(value.reshape(-1).view(torch.uint8).numpy().data)
        return h.hexdigest()

    hashes = _phase(r.cfg.rank, digest)
    if len(set(hashes)) != 1:
        raise RuntimeError(f"DDP weights DIVERGED at {r._iteration+1}: {hashes}")
    if r.cfg.world_size > 1 and r._is_main:
        print(f"[DDP] step {r._iteration+1}: synchronized sha256={hashes[0]}", flush=True)


def _tensors(obj, fields):
    # mjlab's TorchArray is a proxy. detach() gives the actual torch.Tensor.
    return {name: getattr(obj, name).detach() for name in fields.split()}


def _live_state(r):
    """Mutable state for the pinned G1 GenCoord task, excluding static FK/data."""
    env, cmd = r.env.unwrapped, r.motion_cmd
    result = {
        "physics": _tensors(env.sim.data, "qpos qvel ctrl time qacc_warmstart"),
        "randomization": _tensors(env.sim.model, "geom_friction body_ipos"),
        "robot": _tensors(env.scene["robot"].data, "encoder_bias"),
        "env": _tensors(env, "episode_length_buf _manual_reset_pending"),
        "actions": _tensors(env.action_manager, "_action _prev_action _prev_prev_action"),
        "command": _tensors(cmd, "time_steps time_left command_counter bin_failed_count "
                                "_current_bin_failed _external_probs _body_pos_w _body_quat_w "
                                "_body_lin_vel_w _body_ang_vel_w body_pos_relative_w "
                                "body_quat_relative_w"),
        "command_metrics": dict(cmd.metrics),
        "reward_sums": dict(env.reward_manager._episode_sums),
        "termination": _tensors(env.termination_manager, "_truncated_buf _terminated_buf"),
        "term_dones": dict(env.termination_manager._term_dones),
        "logger": _tensors(r.logger, "cur_reward_sum cur_episode_length"),
        "observations": dict(env.observation_manager._obs_buffer),
        "replay": dict(r.replay_buffer._storage.items()),
    }
    if r._sim_history is not None:
        result["history"] = r._sim_history
    if r._sampler is not None:
        result["sampler"] = _tensors(r._sampler, "value count effort _frames _rewards "
                                                "_terminated _clip_end _timed_out")
    return result


def _local(r, ratio):
    if r._pending_norm_updates:
        raise RuntimeError("normalizer updates must finish before saving")
    env, buf, log = r.env.unwrapped, r.replay_buffer, r.logger
    return dict(
        live=_live_state(r), rng=_rng(r.device), ratio_prev=ratio._prev,
        buffer_step=buf._step, transitions=buf.num_transitions,
        sampler_step=r._sampler._step if r._sampler is not None else None,
        sim_step=env._sim_step_counter, common_step=env.common_step_counter,
        logger=dict(steps=log.tot_timesteps, time=log.tot_time,
                    reward=list(log.rewbuffer), length=list(log.lenbuffer)),
    )


def _copy_tensors(target, source, key="state"):
    if isinstance(target, dict):
        if target.keys() != source.keys():
            raise ValueError(f"checkpoint fields mismatch at {key}")
        for name, t in target.items():
            _copy_tensors(t, source[name], f"{key}.{name}")
    else:
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError(f"checkpoint tensor mismatch at {key}")
        target.copy_(source)


def _restore_shared(r, saved):
    r._wm.load_bundle(saved["world_model"])
    r.policy_learner.actor.load_state_dict(saved["actor"])
    if saved["critic"] is not None:
        r.policy_learner.critic.load_state_dict(saved["critic"])
    for opt, state in zip(r._all_optimizers(), saved["optimizers"], strict=True):
        opt.load_state_dict(state)
        # PyTorch migrates parameter states, not every tensor in param_groups.
        # These addresses must be correct before the first CUDA graph capture.
        for group in opt.param_groups:
            for key in ("lr", "lr_t"):
                if torch.is_tensor(group.get(key)):
                    group[key] = group[key].to(r.device)


@torch.inference_mode()
def _restore_local(r, ratio, saved):
    from mjlab.managers.event_manager import RecomputeLevel

    env, buf, log = r.env.unwrapped, r.replay_buffer, r.logger
    local = saved["live"]
    live = _live_state(r)
    _copy_tensors(live["randomization"], local["randomization"])
    env.sim.recompute_constants(RecomputeLevel.set_const)
    _copy_tensors(live, local)
    env._sim_step_counter = saved["sim_step"]
    env.common_step_counter = saved["common_step"]
    env.sim.forward()
    env.sim.sense()
    # A forward pass may update the solver's warm start.
    live["physics"]["qacc_warmstart"].copy_(local["physics"]["qacc_warmstart"])
    env.obs_buf = env.observation_manager._obs_buffer
    r.motion_cmd._pending_forward = False
    buf._step, buf.num_transitions = saved["buffer_step"], saved["transitions"]
    if not (0 <= buf._step < buf.buffer_size and 0 <= buf.num_transitions <= buf.buffer_size):
        raise ValueError("invalid replay cursors")
    if r._sampler is not None:
        r._sampler._step = saved["sampler_step"]
    ratio._prev = saved["ratio_prev"]
    log.tot_timesteps, log.tot_time = saved["logger"]["steps"], saved["logger"]["time"]
    log.rewbuffer.extend(saved["logger"]["reward"])
    log.lenbuffer.extend(saved["logger"]["length"])
    _restore_rng(saved["rng"], r.device)


def _bundle_file(path, data):
    _save(path, data)
    return dict(size=path.stat().st_size, sha256=_sha256(path))


def _read_bundle(path, meta):
    if path.stat().st_size != meta["size"] or _sha256(path) != meta["sha256"]:
        raise ValueError(f"checkpoint integrity failure: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _commit(staging, root, run, manifest, keep):
    step = manifest["iteration"]
    dest = root / f"it{step:07d}"
    if dest.exists():
        raise FileExistsError(dest)
    _json(staging / "manifest.json", manifest)
    staging.rename(dest)
    _fsync_dir(root)
    _json(run / "recovery.json", dict(iteration=step, path=str(dest.resolve())))
    _event(run, 0, "checkpoint", iteration=step, path=str(dest))
    # This root was created exclusively for the current process group's run.
    # Never prune other runs, pending directories or user-supplied resume paths.
    previous = sorted((d for d in root.glob("it[0-9]*") if d.name[2:].isdigit()
                       and not d.is_symlink() and (d / "manifest.json").is_file()),
                      key=lambda d: int(d.name[2:]))
    for old in previous[:-keep]:
        info = _read_json(old / "manifest.json")
        if info.get("run") == str(run) and info.get("format") == FORMAT:
            shutil.rmtree(old)


def _save_full(r, run, root, fingerprint, ratio, settings, elapsed):
    rank = r.cfg.rank
    local = _local(r, ratio)
    shared = _shared(r) if r._is_main else {}

    def prepare():
        # One shard per GPU plus a single shared optimizer/model image.
        required = _size(local) * r.cfg.world_size + _size(shared)
        _room(root, math.ceil(required * 1.05) + 16 * 2**20, settings.min_free_gib)
        return tempfile.mkdtemp(dir=root, prefix=".pending-")

    staging = Path(_phase(rank, prepare, main=True))

    def write_shard():
        _assert_finite(local["live"])
        parts = {f"rank-{rank}.pt": local}
        if r._is_main:
            parts["shared.pt"] = shared
        return {name: _bundle_file(staging / name, data) for name, data in parts.items()}

    try:
        pieces = _phase(rank, write_shard)
        manifest = dict(format=FORMAT, run=str(run), iteration=r._iteration+1,
                        fingerprint=fingerprint, wall_time_s=elapsed,
                        files={k: v for piece in pieces for k, v in piece.items()})
        _phase(rank, lambda: _commit(staging, root, run, manifest, settings.state_keep),
               main=True)
    finally:
        if r._is_main and staging.is_dir():
            shutil.rmtree(staging, ignore_errors=True)


def _resolve(source, fingerprint, world_size):
    folder = Path(source).expanduser().resolve()
    if (folder / "recovery.json").is_file():
        folder = Path(_read_json(folder / "recovery.json")["path"])
    if folder.name.startswith(".") or not (folder / "manifest.json").is_file():
        raise ValueError(f"Missing complete training state at {folder}. "
                         "Weights alone cannot resume training. Check STATE_DIR and /dev/shm.")
    info = _read_json(folder / "manifest.json")
    if info.get("format") != FORMAT or info.get("fingerprint") != fingerprint:
        raise ValueError("Training configuration, version, world size or ordered motion data changed")
    required = {"shared.pt"} | {f"rank-{i}.pt" for i in range(world_size)}
    if set(info["files"]) != required or any(not (folder / name).is_file() for name in required):
        raise ValueError("Incomplete checkpoint rank set")
    return folder, info


def _resume(r, source, fingerprint, ratio):
    folder, info = _resolve(source, fingerprint, r.cfg.world_size)
    completed = info["iteration"]
    planned_rounds(r.cfg.max_iterations, completed)
    state = _read_bundle(folder / "shared.pt", info["files"]["shared.pt"])
    _restore_shared(r, state)
    del state
    name = f"rank-{r.cfg.rank}.pt"
    _restore_local(r, ratio, _read_bundle(folder / name, info["files"][name]))
    return completed, float(info["wall_time_s"]), str(folder)


def _publish(r, run, settings, elapsed):
    # Auxiliary evaluation and ONNX code must not perturb the training RNG.
    saved = _rng(r.device)
    try:
        _write_snapshot(r, run, settings, elapsed)
    finally:
        _restore_rng(saved, r.device)


def _write_snapshot(r, run, settings, elapsed):
    step = r._iteration + 1
    models = _model(r)
    _room(run, 2 * _size(models) + 32 * 2**20, settings.min_free_gib)
    folder = run / "snapshots"
    snap = folder / f"it{step:07d}.pt"
    if snap.exists():
        raise FileExistsError(snap)
    _save(snap, dict(iteration=step, wall_time_s=elapsed,
                     motion_sha256=getattr(r, "_motion_sha256", None), **models))
    for name, model in models.items():
        if model is not None:
            _save(run / f"{name}.pt", model)
    _json(run / "latest.json", dict(iteration=step, path=str(snap.relative_to(run))))
    if hasattr(r, "on_snapshot"):
        r.on_snapshot(run, snap, step)
    # Best validation entries have their own hard link/copy outside snapshots/.
    rolling = sorted((p for p in folder.glob("it[0-9]*.pt") if p.stem[2:].isdigit()
                      and int(p.stem[2:]) not in settings.milestones),
                     key=lambda p: int(p.stem[2:]))
    for old in rolling[:-settings.snapshot_keep]:
        old.unlink()
    if r._representation.actor_obs_mode == "proprio" and r.motion.time_step_total <= 15000:
        from supermimic.runners.exporter import export_actor_as_onnx
        # Keep upstream's small-library export. A failed optional export must
        # not invalidate the committed state or leave a partial ONNX file.
        try:
            with tempfile.TemporaryDirectory(dir=run) as tmp:
                files = export_actor_as_onnx(
                    actor=r.policy_learner.actor, env=r.env.unwrapped, path=tmp,
                    run_name=r.cfg.run_name or run.name,
                    term_widths=r._representation.proprio_term_widths(r._num_actions),
                )
                for filename in files:
                    os.replace(filename, run / Path(filename).name)
        except Exception as exc:
            if _error_kind(exc) != "error":
                raise
            _event(run, 0, "onnx_error", iteration=step, error=repr(exc))


class _Probe:
    """Capture real pre-clipping norms and the optimized policy objective.

    Each scalar lives at one address through warm-up and graph replay. These
    observations do not alter the loss, clipping, gradient or optimizer path.
    """

    def __init__(self, r):
        self.r = r
        self.stats = torch.zeros(5, device=r.device)
        self.alert = torch.zeros(2, device=r.device)

    @contextmanager
    def installed(self):
        from supermimic.learners import policy_learner as policy, wm_learner as wm

        before_wm, before_policy = wm._optimize_step, policy._optimize_step
        actor_opts = self.r.policy_learner.actor_optimizers

        def observe(original, group, opts, loss, *args, **kwargs):
            norm = original(opts, loss, *args, **kwargs)
            dst = self.stats[group]
            torch.maximum(dst, norm.detach(), out=dst)
            if group == 1:
                self.stats[3].add_(loss.detach())
                self.stats[4].add_(1.0)
            return norm

        def policy_step(opts, *args, **kwargs):
            return observe(before_policy, 1 if opts is actor_opts else 2, opts, *args, **kwargs)

        def wm_step(*args, **kwargs):
            return observe(before_wm, 0, *args, **kwargs)

        try:
            wm._optimize_step, policy._optimize_step = wm_step, policy_step
            yield
        finally:
            wm._optimize_step, policy._optimize_step = before_wm, before_policy

    def record(self, losses):
        vals = self.stats
        losses.update({"Policy/loss": vals[3] / vals[4].clamp_min(1.0),
                       "Loss/wm_grad_norm": vals[0].clone(),
                       "Policy/critic_grad_norm": vals[2].clone()})
        top = vals[:3].amax()
        torch.maximum(self.alert[1], top, out=self.alert[1])
        self.check_values(losses.values())

    def check_values(self, tensors):
        stats = [torch.isfinite(x.detach()).all() for x in tensors if torch.is_tensor(x)]
        if stats:
            invalid = (~torch.stack(stats).all()).float()
            torch.maximum(self.alert[0], invalid, out=self.alert[0])

    def verify(self, limit):
        if self.r.cfg.world_size > 1:
            dist.all_reduce(self.alert, op=dist.ReduceOp.MAX)
        invalid, largest = self.alert.tolist()
        if invalid or not math.isfinite(largest):
            raise FloatingPointError("NaN/Inf detected in simulation, reward, loss or gradient")
        if largest > limit:
            raise FloatingPointError(f"gradient explosion: pre-clip norm {largest:.6g} > {limit}")
        self.alert.zero_()


def _error_kind(exc):
    message = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in message:
        return "oom"
    if (isinstance(exc, OSError) and exc.errno == 28) or "no space left" in message:
        return "disk_full"
    if "diverged" in message:
        return "desync"
    if isinstance(exc, FloatingPointError):
        return "gradient_explosion" if "explosion" in message else "non_finite"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    return "error"


def _rates(r):
    p = r.policy_learner
    for key, opts in (("wm", r.world_model_learner.optimizers),
                      ("actor", p.actor_optimizers), ("critic", getattr(p, "critic_optimizers", []))):
        if opts:
            group = opts[0].param_groups[0]
            yield f"Perf/{key}_lr", group.get("lr_t", group["lr"])


def _open_run(r):
    run = Path(r._create_log_dir()).resolve()
    default = f"/dev/shm/supermimic-{os.getuid()}" if hasattr(os, "getuid") else str(run / "state")
    base = Path(os.getenv("STATE_DIR") or default).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    root = base / run.name
    root.mkdir(mode=0o700)
    return str(run), str(root)


def _record_setup(r, run):
    path = run / "run_config.json"
    details = _read_json(path)
    revision = Path(__file__).parent / ".runtime/launcher-revision"
    details["local"] = dict(
        milestones=list(MILESTONES), max_rounds=MAX_ROUNDS, counting="completed_rounds",
        num_envs=r.env.num_envs, world_size=r.cfg.world_size, gpus=os.getenv("SM_GPU_LIST"),
        launcher_sha=revision.read_text().strip() if revision.exists() else None,
        motion_sha256=r._motion_sha256, solver_iterations=r.env.unwrapped.sim.mj_model.opt.iterations,
        check_interval=int(os.getenv("CHECK_INTERVAL", "10")),
        evaluation_gpu=os.getenv("EVAL_GPU"), evaluation_interval=int(os.getenv("EVAL_INTERVAL", "4000")),
        full_evaluation_interval=int(os.getenv("FULL_EVAL_INTERVAL", "40000")),
        evaluation_sample=int(os.getenv("EVAL_SAMPLE", "64")), video_first=int(os.getenv("VIDEO_FIRST", "1000")),
        video_every=int(os.getenv("VIDEO_EVERY", "4000")), video_seconds=int(os.getenv("VIDEO_SECONDS", "10")),
    )
    _json(path, details)


def _loop(r, run, root, settings):
    from supermimic.runners.supermimic_runner import Ratio, lr_scale, set_lr_scale

    rank, cfg = r.cfg.rank, r.cfg
    _phase(rank, lambda: r._init_wandb(run), main=True)
    ratio = Ratio(r.env.num_envs / cfg.wm.num_batches / cfg.wm.batch_size
                  / cfg.wm.horizon * cfg.replay_ratio)
    r.env.reset()
    r._seed_sim_history()
    _event(run, rank, "start", state_dir=str(root), resume=os.getenv("RESUME"), **asdict(settings))
    fingerprint = _fingerprint(r)
    r._motion_sha256 = fingerprint["motion_sha256"]
    _phase(rank, lambda: _record_setup(r, run), main=True)
    resume = os.getenv("RESUME")
    launch = dict(settings=asdict(settings), fingerprint=fingerprint, resume=resume,
                  iterations=cfg.max_iterations, log=cfg.log_interval, save=cfg.save_interval)
    if any(item != launch for item in _gather(launch)):
        raise RuntimeError("DDP launch parameters or motion data DIVERGED")
    completed, elapsed = 0, 0.0
    if resume:
        results = _phase(rank, lambda: _resume(r, resume, fingerprint, ratio))
        if len(set(results)) != 1:
            raise RuntimeError("DDP recovery generations DIVERGED")
        completed, elapsed, source = results[0]
        r._iteration = completed - 1
        _assert_synced(r, optimizers=True)
        _event(run, rank, "resumed", source=source, next_iteration=completed+1)
        if getattr(r, "capture", None) is not None and hasattr(r.capture, "markers"):
            r.capture.markers = {v for v in r.capture.markers if v > completed}
    else:
        _assert_synced(r)

    if getattr(r, "monitor", None) is not None:
        r.monitor.elapsed_base = elapsed
        r.monitor.start = time.monotonic()

    def check_capacity():
        # Two moment vectors at most per parameter, plus per-rank simulation state.
        estimate = (_size(_live_state(r)) * cfg.world_size + _size(_model(r)) * 3)
        _room(root, math.ceil(estimate * 1.05) * (settings.state_keep + 1), settings.min_free_gib)
        _room(run, _size(_model(r)) * 2, settings.min_free_gib)
        _event(run, rank, "capacity", estimated_generation_gib=estimate / GIB)

    _phase(rank, check_capacity, main=True)
    probe = _Probe(r)
    last = cfg.max_iterations
    losses = {}
    collected = 0
    started = tick = time.monotonic()
    wm_time = policy_time = 0.0
    with probe.installed():
        for step in planned_rounds(last, completed):
            r._iteration = step - 1
            collected += r.step()
            env = r.env.unwrapped
            probe.check_values((env.sim.data.qpos.detach(), env.sim.data.qvel.detach(),
                                env.reward_buf, r.action_manager.action))
            scale = lr_scale(r._iteration, cfg.lr_schedule, cfg.lr_decay_iters, cfg.lr_final_ratio)
            if cfg.lr_schedule != "constant":
                set_lr_scale(r._all_optimizers(), scale)
            for _ in range(ratio(r._iteration)):
                if r.replay_buffer.num_transitions < cfg.wm.horizon:
                    continue
                probe.stats.zero_()
                batches = (r.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
                           for _ in range(cfg.wm.num_batches))
                before = time.monotonic()
                losses.update(r.world_model_learner.update(batches))
                wm_time += time.monotonic() - before
                before = time.monotonic()
                losses.update(r.policy_learner.update())
                policy_time += time.monotonic() - before
                probe.record(losses)

            boundary = step == last or step in MILESTONES
            full = boundary or step % settings.state_interval == 0
            snapshot = (boundary or step in settings.milestones or step % cfg.save_interval == 0
                        or (settings.eval_interval and step % settings.eval_interval == 0))
            log = step == 1 or step % cfg.log_interval == 0 or snapshot or full
            sync = full or snapshot or step % settings.sync_interval == 0
            if log or sync or step % settings.check_interval == 0:
                probe.verify(settings.grad_limit)
            if sync:
                _assert_synced(r, optimizers=full)
            if log:
                now = time.monotonic()

                def write_metrics():
                    losses.update(_rates(r))
                    losses.update({"Perf/lr_scale": scale,
                                   "System/disk_free_gib": _room(run, 0, settings.min_free_gib),
                                   "System/state_free_gib": _room(root, 0, settings.min_free_gib)})
                    r.logger.log(it=r._iteration, total_it=last,
                                 collect_time=now - tick - wm_time - policy_time,
                                 wm_learn_time=wm_time, policy_learn_time=policy_time,
                                 loss_dict=losses, num_collected_steps=collected)

                _phase(rank, write_metrics, main=True)
                if not r._is_main:
                    r.logger.ep_extras.clear()
                collected, wm_time, policy_time = 0, 0.0, 0.0
                tick = now
            if full or snapshot:
                duration = elapsed + time.monotonic() - started
                if full:
                    _save_full(r, run, root, fingerprint, ratio, settings, duration)
                if snapshot:
                    _phase(rank, lambda: _publish(r, run, settings, duration), main=True)
    _event(run, rank, "finished", iteration=last)


def run_reliable(r):
    """Run only from LocalRunner.run(), after the original launcher initialized DDP."""
    planned_rounds(r.cfg.max_iterations)  # guard direct Python calls as well as g1.sh
    rank = r.cfg.rank
    run = Path("logs")
    try:
        if r.cfg.world_size > 1 and (
            not dist.is_initialized() or dist.get_rank() != rank
            or dist.get_world_size() != r.cfg.world_size
        ):
            raise RuntimeError("invalid distributed process group")
        run, root = map(Path, _phase(rank, lambda: _open_run(r), main=True))
        _loop(r, run, root, Settings.read())
    except BaseException as exc:
        # No collective on the failure path. A peer may have failed inside NCCL.
        # Never turn a partially applied or invalid update into a resume point.
        with suppress(Exception):
            run.mkdir(exist_ok=True)
            _event(run, rank, _error_kind(exc), iteration=getattr(r, "_iteration", -1)+1,
                   error=repr(exc), traceback=traceback.format_exc(),
                   recovery=str(run / "recovery.json") if (run / "recovery.json").exists() else None)
        raise
    finally:
        if r._is_main:
            r._cleanup()
        else:
            r.env.close()
