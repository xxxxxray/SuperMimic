"""全量 G1 数据预处理。工作目录存放原始压缩包，输出目录必须尚不存在。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MUJOCO_GL"] = "disable"

import numpy as np
import pandas as pd
from fetch_bones import FILES, REV, verify

WIDTH = dict(joint_pos=29, joint_vel=29, root_pos_w=3, root_quat_w=4,
             root_lin_vel_w=3, root_ang_vel_w=3)


def check_arrays(clip, names):
    frames = len(clip["joint_pos"])
    if frames < 3 or clip["fps"].item() != 50 or clip["joint_names"].tolist() != names:
        raise ValueError("动作过短、采样率错误或关节顺序不符")
    for field, width in WIDTH.items():
        v = clip[field]
        if v.shape != (frames, width) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"异常数组 {field} {v.shape} {v.dtype}")
    error = np.abs(np.linalg.norm(clip["root_quat_w"], axis=1) - 1).max()
    if error > 1e-3:
        raise ValueError(f"四元数异常 {error}")
    return float(error)


def init_worker(folder):
    global dest, limits, names, convert_clip, physics
    import torch
    from supermimic.data import feasibility
    from supermimic.data.convert import JOINT_NAMES, convert
    torch.set_num_threads(1)
    dest, names, convert_clip, physics = folder, list(JOINT_NAMES), convert, feasibility
    physics._build()
    model = physics._MODEL
    limits = np.array([model.joint(name).range.copy() for name in names])
    if len(names) != 29 or not np.all(limits[:, 0] < limits[:, 1]):
        raise RuntimeError("G1 关节范围错误")


def process(path):
    target = dest / (path.stem + ".npz")
    try:
        if target.exists():
            with np.load(target, allow_pickle=False) as old:
                clip = dict(old)
        else:
            clip = convert_clip(str(path), 120.0, 50.0, "bones")
        error = check_arrays(clip, names)
        q = clip["joint_pos"]
        excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(min=0)
        sig = physics.frame_signals(clip)
        verdict = physics.judge(sig)
        feet = np.minimum(sig["foot_l"], sig["foot_r"])
        if not all(np.isfinite(a).all() for a in sig.values()):
            raise ValueError("正运动学出现非有限值")
        if not target.exists():
            tmp = target.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, **clip)
            tmp.replace(target)
        return dict(clip=path.stem, **verdict, quat_error=error,
                    limit_frames=int((excess > 1e-4).any(axis=1).sum()),
                    max_excess_rad=float(excess.max()), worst_joint=names[excess.max(axis=0).argmax()],
                    max_speed_rad_s=float(np.abs(clip["joint_vel"]).max()),
                    min_foot_m=float(feet.min()), contact_frames=int((feet <= 0.02).sum()),
                    both_feet_up_frames=int((feet > 0.02).sum()))
    except Exception as exc:
        raise RuntimeError(f"无法转换或校验 {path.name}") from exc


def pack(folder, out, table):
    """按动作名顺序流式写入与固定版 MJLab 相同的数据库，避免同时打开全部 NPZ。"""
    from mjlab.scripts.csv_to_npz import JOINT_NAMES
    names = list(JOINT_NAMES)
    out.mkdir()
    ends = np.cumsum(table.frames.to_numpy(dtype=np.int64))
    np.save(out / "motion_ends.npy", ends)
    motions = table.clip_name.tolist()
    for k, data in [("motion_names", motions), ("joint_names", names)]:
        (out / f"{k}.json").write_text(json.dumps(data), encoding="utf-8")
    arrays = {field: np.lib.format.open_memmap(out / f"{field}.npy", mode="w+", dtype=np.float32,
              shape=(int(ends[-1]), width)) for field, width in WIDTH.items()}
    start = 0
    for idx, (name, stop) in enumerate(zip(motions, ends, strict=True), 1):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
            for field, dst in arrays.items():
                v = data[field]
                if v.shape != dst[start:stop].shape:
                    raise ValueError(f"帧数不一致 {name}")
                dst[start:stop] = v
        start = stop
        if idx % 10000 == 0:
            print("打包", idx, len(ends), flush=True)
    for dst in arrays.values():
        dst.flush()
    return len(ends), int(ends[-1])


def validate_pack(folder, table):
    from mjlab.scripts.csv_to_npz import JOINT_NAMES
    ends = np.load(folder / "motion_ends.npy", allow_pickle=False)
    if (not np.array_equal(ends, np.cumsum(table.frames.to_numpy(dtype=np.int64)))
            or json.loads((folder / "joint_names.json").read_text()) != list(JOINT_NAMES)
            or json.loads((folder / "motion_names.json").read_text()) != table.clip_name.tolist()):
        raise ValueError("打包后的动作索引不符")
    for k, w in WIDTH.items():
        a = np.load(folder / f"{k}.npy", mmap_mode="r", allow_pickle=False)
        if a.shape != (int(ends[-1]), w) or a.dtype != np.float32:
            raise ValueError(f"打包维度错误 {k}")
        for start in range(0, len(a), 131072):
            if not np.isfinite(a[start:start+131072]).all():
                raise ValueError(f"打包异常 {k}")
    with (folder / "SHA256SUMS").open("w", encoding="utf-8") as out:
        for p in sorted(folder.iterdir()):
            if p.suffix in (".npy", ".json"):
                h = sha256()
                with p.open("rb") as f:
                    for block in iter(lambda: f.read(8*1024**2), b""):
                        h.update(block)
                print(h.hexdigest(), " " + p.name, file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--extracted", action="store_true", help="复用此版本已解压的完整 CSV 目录")
    a = p.parse_args()
    tick = time.monotonic()
    work, out = a.work.resolve(), a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 17_000_000_000:
        raise RuntimeError("持久盘不足 17 GB")
    for name, (size, digest) in FILES.items():
        verify(work / name, size, digest)
    if not a.extracted:
        if (work / "g1").exists():
            raise FileExistsError("已有 g1 目录，请检查后再复用")
        if shutil.disk_usage(work).free < 75_000_000_000:
            raise RuntimeError("解压和转换建议至少再留 75 GB")
        print("解压已核对哈希的固定版本", flush=True)
        subprocess.run(["tar", "-xzf", str(work / "g1.tar.gz"), "-C", str(work),
                        "--no-same-owner", "--no-same-permissions"], check=True)
    src = work / "metadata/seed_metadata_v004.parquet"
    metadata = pd.read_parquet(src)
    paths = sorted((work / "g1/csv").glob("*/*.csv"))
    if (len(paths) != 142220 or len(metadata) != len(paths)
            or len(set(metadata.filename)) != len(paths)
            or set(metadata.move_g1_path) != {p.relative_to(work).as_posix() for p in paths}
            or set(metadata.filename) != {p.stem for p in paths}):
        raise RuntimeError("元数据与原始动作目录不匹配")
    from supermimic.data import bones_filter
    bones_filter.main(bones_filter.Args(str(src), str(work / "keep_names.txt"),
                                         str(work / "removed_names.txt")))
    keep = set((work / "keep_names.txt").read_text().splitlines())
    jobs = [p for p in paths if p.stem in keep]
    if not jobs or len(jobs) != len(keep):
        raise RuntimeError("名称筛选输出不一致")
    dest = work / "npz_name_filtered"
    dest.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(dest,),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        for i, row in enumerate(pool.map(process, jobs, chunksize=24), 1):
            rows.append(row)
            if i % 5000 == 0 or i == len(jobs):
                print("转换与物理检查", i, len(jobs), round(time.monotonic()-tick, 1), flush=True)
    frame = pd.DataFrame(rows).sort_values("clip")
    frame.to_parquet(work / "feasibility.parquet", index=False)
    from supermimic.data import bones_finalize
    bones_finalize.main(bones_finalize.Args(data=str(work)))
    selected = frame.loc[~frame.infeasible].rename(columns={"clip":"clip_name"})
    if selected.clip_name.tolist() != (work / "keep_final.txt").read_text().splitlines():
        raise ValueError("最终名单不符")
    summary = dict(revision=REV, raw=len(paths), named=len(jobs), removed=len(frame)-len(selected),
                   kept=len(selected), frames=int(selected.frames.sum()),
                   hours=float(selected.frames.sum()/50/3600))
    for col in ["elevated", "penetration", "floating"]:
        summary[col] = int(frame[col].sum())
    summary.update(limit_clips=int((selected.limit_frames > 0).sum()),
                   limit_frames=int(selected.limit_frames.sum()),
                   severe_limit_clips=int((selected.max_excess_rad > .05).sum()),
                   max_excess_rad=float(selected.max_excess_rad.max()),
                   max_speed_rad_s=float(selected.max_speed_rad_s.max()),
                   contact_frames=int(selected.contact_frames.sum()),
                   no_contact_clips=int((selected.contact_frames == 0).sum()),
                   max_quat_error=float(selected.quat_error.max()),
                   min_clip_frames=int(selected.frames.min()))
    print("筛选结果", summary, flush=True)
    import tempfile
    stage = Path(tempfile.mkdtemp(prefix=".g1-", dir=out.parent))
    packed = stage / "packed_final"
    pack(work / "npz_final", packed, selected)
    validate_pack(packed, selected)
    for file in ["keep_names.txt", "removed_names.txt", "keep_final.txt",
                 "removed_by_feasibility.csv", "feasibility.parquet"]:
        shutil.copyfile(work / file, stage / file)
    summary.update(packed_bytes=sum(p.stat().st_size for p in packed.iterdir()),
                   elapsed_seconds=round(time.monotonic()-tick, 1))
    (stage / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if out.exists():
        raise FileExistsError(out)
    stage.rename(out)
    print("完整校验后发布", out, summary)


if __name__ == "__main__":
    main()
