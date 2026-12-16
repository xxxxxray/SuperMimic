"""为单个本地 G1 归档生成或复核 SHA256SUMS-local，仅读取文件字节。"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory


MANIFEST = "SHA256SUMS-local"


def check_name(name):
    parts = name.split("/")
    if (name == MANIFEST or any(p in ("", ".", "..") for p in parts)
            or re.search(r"[\\:\x00\r\n]", name)):
        raise ValueError(f"清单路径无效 {name!r}")
    if any(p.lower().endswith(".partial") for p in parts):
        raise ValueError(f"归档仍有未完成的文件或目录 {name}")


def inspect_path(path):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"不允许符号链接或重解析点 {path}")
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise ValueError(f"不允许特殊文件 {path}")
    return info


def read_manifest(path):
    expected = {}
    with path.open(encoding="utf-8", newline="\n") as stream:
        for number, line in enumerate(stream, 1):
            match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)\n", line)
            if not match:
                raise ValueError(f"清单第 {number} 行格式无效")
            digest, name = match.groups()
            check_name(name)
            if name in expected:
                raise ValueError(f"清单路径重复 {name}")
            expected[name] = digest.lower()
    return expected


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def scan(root):
    files = {}
    pending = [root]
    while pending:
        folder = pending.pop()
        for path in folder.iterdir():
            info = inspect_path(path)
            if path == root / MANIFEST:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("清单不是普通文件")
                continue
            name = path.relative_to(root).as_posix()
            check_name(name)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            else:
                files[name] = stamp(info)
    return files


def digest_file(path, original):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        # Windows 下 fstat 与 lstat 可能分别把 ctime 解释为变更和创建时间。
        if stamp(os.fstat(stream.fileno()))[:4] != original[:4]:
            raise ValueError(f"校验前文件已变化 {path}")
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root, verify):
    root = Path(root).absolute()
    if not stat.S_ISDIR(inspect_path(root).st_mode):
        raise ValueError("请指定归档根目录")
    target = root / MANIFEST
    if verify:
        initial = inspect_path(target)
        if not stat.S_ISREG(initial.st_mode):
            raise ValueError("清单不是普通文件")
        expected = read_manifest(target)
    elif os.path.lexists(target):
        raise FileExistsError(f"拒绝覆盖已有清单 {target}")

    files = scan(root)
    if verify:
        missing, extra = expected.keys() - files.keys(), files.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"缺少 {len(missing)} 项 {sorted(missing)[:3]}，"
                             f"额外 {len(extra)} 项 {sorted(extra)[:3]}")
    values, cache = {}, {}
    total = 0
    for name, original in sorted(files.items()):
        # 硬链接按文件身份复用散列，仍按每条路径记录并统计逻辑字节。
        key = original if original[1] else name
        if key not in cache:
            cache[key] = digest_file(root / name, original)
        values[name] = cache[key]
        total += original[2]
        if verify and values[name] != expected[name]:
            raise ValueError(f"内容变化 {name}")
    if files != scan(root) or (verify and stamp(initial) != stamp(inspect_path(target))):
        raise ValueError("校验期间归档发生变化，请在文件稳定后重试")
    if not verify:
        with TemporaryDirectory(dir=root, suffix=".partial") as tmp:
            staged = Path(tmp) / MANIFEST
            with staged.open("x", encoding="utf-8", newline="\n") as stream:
                for name, digest in values.items():
                    stream.write(f"{digest}  {name}\n")
            os.link(staged, target)  # 原子发布，目标已存在时失败。
    return len(files), total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "verify"), help="生成或复核清单")
    parser.add_argument("root", type=Path, help="已完成传输的归档根目录")
    args = parser.parse_args(argv)
    verify = args.command == "verify"
    try:
        count, total = inventory(args.root, verify)
    except (ValueError, OSError) as exc:
        print(f"归档检查失败，{exc}", file=sys.stderr)
        return 1
    print(f"{MANIFEST} {'复核通过' if verify else '已生成'}，共 {count:,} 个文件，{total:,} 字节。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
