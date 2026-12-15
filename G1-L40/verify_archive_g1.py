"""只读验收四卡 G1 本地归档。仅使用标准库和 ffprobe，不反序列化模型。"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


STAGES = (1000, 10000, 40000, 60000)
VERSION = "supermimic-g1-a6ae3e2-v2"
MOTION_SHA256 = "29a4bb99a75769f6b4040d218003121e4fd0226929bccd3fafdb53e054a08b42"
SHARDS = ("shared.pt", "rank-0.pt", "rank-1.pt", "rank-2.pt", "rank-3.pt")
SUITE = (
    ("walk", "Loop_Forward_Walk_001__A017"),
    ("run", "Loop_Forward_Jog_001__A017"),
    ("jump", "Jump_002__A017"),
    ("dance", "dance_hiphop_running_man_4_directions_R_002__A311"),
)


class Invalid(ValueError):
    """错误消息仅使用相对路径和固定标签。"""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def verify_movie(path, seconds):
    """计数解码帧，避免只读 MP4 文件头而放过截断的视频。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,"
             "nb_read_frames,duration:format=format_name", "-of", "json", str(path)],
            capture_output=True, timeout=90, check=True)
    except FileNotFoundError:
        raise Invalid("找不到 ffprobe，请检查 PATH") from None
    except (subprocess.SubprocessError, OSError):
        raise Invalid("ffprobe 读取失败或超时") from None
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    require(not result.stderr.strip() and "mp4" in info["format"]["format_name"].split(",")
            and stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
            and (stream["width"], stream["height"]) == (960, 540)
            and Fraction(stream["avg_frame_rate"]) == 25
            and int(stream["nb_read_frames"]) == seconds * 25
            and abs(float(stream["duration"]) - seconds) < .04,
            f"视频解码异常或不符合 H.264、960×540、25 fps、{seconds} 秒要求")


def verify_config(config):
    local, runner, env = config["local"], config["runner_cfg"], config["env_cfg"]
    require(local["world_size"] == runner["world_size"] == 4
            and local["gpus"] == "0,1,2,3"
            and local["num_envs"] == env["scene"]["num_envs"] == 2048
            and local["max_rounds"] == runner["max_iterations"] == 60000
            and local["milestones"] == list(STAGES)
            and local["video_first"] == 1000 and local["video_every"] == 4000
            and type(local["video_seconds"]) is int and 10 <= local["video_seconds"] <= 20
            and local["evaluation_sample"] == 64
            and runner["representation"] == "gencoord" and runner["actor_obs"] == "proprio"
            and runner["save_interval"] == 4000
            and env["sim"]["mujoco"]["timestep"] == .005 and env["decimation"] == 4
            and env["sim"]["mujoco"]["iterations"] == local["solver_iterations"] == 20,
            "四卡规模、轮次计划或求解器配置不一致")
    require(local["motion_sha256"] == MOTION_SHA256, "BONES-SEED 训练库指纹不符")


def verify_state(info, config, step, run_name):
    require(info["format"] == VERSION and info["iteration"] == step
            and Path(info["run"]).name == run_name, "断点格式、轮次或所属实验错误")
    require(set(info["files"]) == set(SHARDS), "必须恰含 shared.pt 及 rank-0 至 rank-3")
    fp = info["fingerprint"]
    runner, env = config["runner_cfg"], config["env_cfg"]
    # 与 reliability._fingerprint 的排除项一致。
    ignored = {"rank", "run_name", "max_iterations", "save_interval", "log_interval"}
    require(fp["version"] == VERSION and fp["task"] == "SuperMimic-GenCoord-G1"
            and fp["motion_sha256"] == MOTION_SHA256
            and fp["config"] == {k: v for k, v in runner.items() if k not in ignored}
            and fp["num_envs"] == 2048 and fp["solver_iterations"] == 20
            and fp["dt"] == .02 and fp["decimation"] == 4
            and fp["base_seed"] == env["seed"] - runner["rank"]
            and fp["bodies"] == env["commands"]["motion"]["body_names"]
            and len(fp["joints"]) == len(set(fp["joints"])) == 29,
            "断点指纹与 G1 运行配置不一致")


def verify_suite(suite, summary, joints):
    parts = suite["segments"]
    require(suite["step"] == summary["step"] and suite["mode"] == "clean"
            and suite["fps"] == 50 and len(parts) == 4, "固定录像轮次、模式或片段数错误")
    spec = []
    for i, (key, name) in enumerate(SUITE):
        part = parts[i]
        steps, frozen = part["simulated_steps"], part["frozen_frames"]
        require(part["category"] == key and part["clip"] == name
                and re.fullmatch("[0-9a-f]{64}", part["clip_sha256"])
                and part["start_frame"] == i * 200 and part["frames"] == 200
                and type(steps) is int and type(frozen) is int
                and 1 <= steps <= 200 and steps + frozen == 200
                and type(part["failed"]) is bool and (not frozen or part["failed"]),
                f"固定录像第 {i+1} 段动作、时长或失败标记错误")
        spec.append([key, name, part["clip_sha256"], 200])
    digest = hashlib.sha256(json.dumps([joints, spec]).encode()).hexdigest()
    require(digest == suite["suite_sha256"] == summary["video_suite_sha256"],
            "固定录像动作指纹与评测摘要不一致")
    return digest


class Archive:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}
        self.errors = []
        self.skipped = []
        self.suite = self.fingerprint = None
        self.datasets = {}

    def file(self, rel, expected=None):
        path = self.root / rel
        require(path.is_file() and path.resolve() == path, f"{rel} 缺失或为链接")
        stat = path.stat()
        require(stat.st_size > 0, f"{rel} 是空文件")
        if expected is not None:
            require(stat.st_size == expected["size"], f"{rel} 大小与清单不符")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        require((stat.st_size, stat.st_mtime_ns, stat.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino), f"{rel} 校验期间发生变动")
        self.hashes[rel] = digest.hexdigest()
        if expected is not None:
            require(self.hashes[rel] == expected["sha256"], f"{rel} SHA-256 与清单不符")
        return path

    def read(self, rel):
        return json.loads(self.file(rel).read_bytes())

    def check(self, label, function, *args):
        try:
            return function(*args)
        except Invalid as exc:
            self.errors.append(f"{label}　{exc}")
        except (OSError, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as exc:
            self.errors.append(f"{label}　文件不可读或格式错误 ({type(exc).__name__})")

    def state(self, step, config):
        base = f"state/it{step:07d}"
        info = self.read(f"{base}/manifest.json")
        verify_state(info, config, step, self.root.name)
        if self.fingerprint is None:
            self.fingerprint = info["fingerprint"]
        require(info["fingerprint"] == self.fingerprint, "各阶段断点指纹不一致")
        for name in SHARDS:
            self.check(base, self.file, f"{base}/{name}", info["files"][name])

    def evaluations(self, step):
        stage = step in STAGES
        split = "full" if step in STAGES[-2:] else "sample"
        prefix = f"it{step:07d}-{split}-clean-"
        paths = sorted(p for p in (self.root / "evaluations").glob(prefix + "*")
                       if re.fullmatch(prefix + "[0-9a-f]{10}", p.name) and p.is_dir())
        if not paths and not stage:
            self.skipped.append(step)
            return
        require(paths, f"缺少 {split}-clean 评测")
        has_movie = False
        for path in paths:
            base = f"evaluations/{path.name}"
            summary = self.read(f"{base}/summary.json")
            name = f"it{step:07d}.pt"
            require(summary["evaluation_id"] == path.name and summary["step"] == step
                    and summary["robot"] == "G1" and summary["mode"] == "clean"
                    and summary["split"] == split and summary["solver_iterations"] == 20
                    and summary["snapshot"] == name
                    and summary["snapshot_sha256"] == self.hashes.get(f"snapshots/{name}")
                    and summary["clips"] == (129543 if split == "full" else 64)
                    and (split != "full" or summary["training_list_checked"] is True),
                    f"{base} 评测范围、轮次或模型哈希不一致")
            digest = summary["dataset_sha256"]
            require(re.fullmatch("[0-9a-f]{64}", digest)
                    and digest == self.datasets.setdefault(split, digest),
                    f"{base} 同口径评测数据指纹不一致")
            self.file(f"{base}/per_clip.json")
            if stage and (path / "video_suite.json").is_file():
                require(self.fingerprint is not None, "缺少可核验关节顺序的断点")
                digest = verify_suite(self.read(f"{base}/video_suite.json"), summary,
                                      self.fingerprint["joints"])
                require(self.suite in (None, digest), f"{base} 跨阶段固定动作不一致")
                self.suite = digest
                verify_movie(self.file(f"{base}/clip.mp4"), 16)
                has_movie = True
        require(not stage or has_movie, "缺少固定四段独立评测录像或 video_suite.json")

    def verify(self, through):
        if through not in STAGES:
            raise ValueError("未定义的阶段")
        config = self.check("run_config.json", self.read, "run_config.json")
        if config is None:
            return False
        self.check("run_config.json", verify_config, config)
        if self.errors:
            return False
        steps = set(range(4000, through + 1, 4000)) | {s for s in STAGES if s <= through}
        for step in sorted(steps):
            self.check(f"第 {step} 轮快照", self.file, f"snapshots/it{step:07d}.pt")
            if step in STAGES:
                self.check(f"第 {step} 轮断点", self.state, step, config)
            movie = f"videos/G1_it{step:07d}.mp4"
            path = self.check(movie, self.file, movie)
            if path:
                self.check(movie, verify_movie, path, config["local"]["video_seconds"])
            self.check(f"第 {step} 轮评测", self.evaluations, step)
        return not self.errors


def write_checksums(path, hashes):
    """发布 sha256sum -c 可读清单，拒绝覆盖，无部分发布。"""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / "SHA256SUMS"
        with source.open("w", encoding="utf-8", newline="\n") as out:
            for name, digest in sorted(hashes.items()):
                out.write(f"{digest}  {name}\n")
        os.link(source, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=".runtime/archive 下的单次运行目录")
    parser.add_argument("--through", type=int, required=True, choices=STAGES, help="验收到此阶段为止")
    parser.add_argument("--sha256", type=Path, help="通过后写入新清单，路径均相对归档根目录")
    args = parser.parse_args(argv)
    archive = Archive(args.archive)
    ok = archive.verify(args.through)
    if archive.skipped:
        print("无普通抽样评测记录（调度允许跳过）", *archive.skipped)
    if not ok:
        for error in archive.errors:
            print("未通过", error, file=sys.stderr)
        return 1
    if args.sha256:
        try:
            write_checksums(args.sha256, archive.hashes)
        except OSError as exc:
            print(f"无法发布清单，检查目录、硬链接权限及文件是否已存在 ({type(exc).__name__})",
                  file=sys.stderr)
            return 1
    print(f"截至第 {args.through} 轮验收通过，共核对 {len(archive.hashes)} 个文件。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
