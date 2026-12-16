"""从 G1 的 NPY 动作库逐段还原 50 Hz NPZ，按原始清单验证字节数和 SHA-256。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np


FIELDS = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w",
          "root_lin_vel_w", "root_ang_vel_w")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def encode(joints, fields, start, end):
    raw = dict(fps=np.array([50.0]), joint_names=joints,
               **{k: fields[k][start:end] for k in FIELDS})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for key, value in raw.items():
            entry = zipfile.ZipInfo(key + ".npy")
            entry.create_system = 3  # 对齐原始 Linux 归档，即使在 Windows 上还原。
            with archive.open(entry, "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    return buf.getvalue()


def check(meta, name, data):
    if meta[name] != [len(data), hashlib.sha256(data).hexdigest()]:
        raise ValueError(f"字节数或 SHA-256 不符，{name}")


def process(root, target=None):
    packed = root / "data/bones_seed/packed_final"
    meta = read(root / "inventory/npz.json")
    names = read(root / "inventory/final-npz-names.json")
    if (not isinstance(meta, dict) or not names or len(names) != len(set(names))
            or names != [x + ".npz" for x in read(packed / "motion_names.json")]
            or not set(names).issubset(meta)):
        raise ValueError("最终动作名单、顺序或原始清单不一致")
    if any(not n.endswith(".npz") or any(c in n for c in "/\\:\x00") for n in meta):
        raise ValueError("原始清单含无效文件名")
    excluded = set(meta).difference(names)
    with zipfile.ZipFile(root / "data/processing/excluded.zip") as z:
        if len(z.infolist()) != len(excluded) or set(z.namelist()) != excluded:
            raise ValueError("剔除动作与清单差集不一致")
        for name in excluded:
            check(meta, name, z.read(name))

    ends = np.load(packed / "motion_ends.npy", allow_pickle=False)
    if (ends.shape != (len(names),) or not np.issubdtype(ends.dtype, np.integer)
            or ends[0] <= 0 or np.any(ends[1:] <= ends[:-1])):
        raise ValueError("动作帧偏移无效")
    joints = np.array(read(packed / "joint_names.json"))
    fields = {k: np.load(packed / (k + ".npy"), allow_pickle=False, mmap_mode="r")
              for k in FIELDS}
    if any(value.shape[0] != ends[-1] for value in fields.values()):
        raise ValueError("动作库总帧数不一致")
    start = 0
    for index, (name, end) in enumerate(zip(names, ends, strict=True), 1):
        data = encode(joints, fields, start, int(end))
        check(meta, name, data)
        if target is not None:
            target.writestr(name, data)
        start = int(end)
        if index % 10000 == 0:
            print(f"已复核 {index:,} / {len(names):,} 段", flush=True)
    return len(names), len(excluded)


def restore(root, output=None):
    root = Path(root).resolve(strict=True)
    if output is None:
        return process(root)
    path = Path(output)
    if path.resolve().is_relative_to(root):
        raise ValueError("请将输出 ZIP 放在归档根目录之外")
    if os.path.lexists(path):
        raise FileExistsError(f"拒绝覆盖 {path}")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "motions.zip"
        with zipfile.ZipFile(staged, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            counts = process(root, z)
        os.link(staged, path)  # 全部校验通过后再发布，目标若已存在则失败。
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="本地归档根目录")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true", help="只核对，不写文件")
    action.add_argument("--output", type=Path, help="仅将最终保留动作导出到新 ZIP")
    args = parser.parse_args(argv)
    try:
        kept, excluded = restore(args.root, args.output)
    except (OSError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        print(f"NPZ 核对失败，{exc}", file=sys.stderr)
        return 1
    print(f"SHA-256 全部通过，保留 {kept:,} 段，剔除 {excluded:,} 段。")
    if args.output:
        print(f"已导出 {kept:,} 段至 {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
