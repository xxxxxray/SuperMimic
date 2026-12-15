"""下载并校验 SuperMimic 所需的 BONES-SEED G1 动作与元数据。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import time


REPO = "bones-studio/seed"
REV = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
PART = 128 * 1024**2
FILES = {
    "metadata/seed_metadata_v004.parquet": (
        4_499_876, "7cbe5624f91ae19af3feee69cff74b2cf553fb26367c8edc4b674c3d8ea97e7d",
    ),
    "g1.tar.gz": (
        23_499_973_647, "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a",
    ),
}


def verify(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"{path} 字节数不符，请检查文件。")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"{path} SHA-256 不符，请检查文件。")
    print(f"校验通过  {path}  {size:,} 字节  SHA-256 {expected}", flush=True)


def fetch(folder, name):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HTTPError, LocalTokenNotFoundError

    print(f"开始下载 {name}", flush=True)
    for attempt in range(5):
        try:
            hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REV,
                            filename=name, local_dir=folder, token=True)
            return
        except (GatedRepoError, LocalTokenNotFoundError):
            raise SystemExit("请用已有数据集访问权的账号执行 hf auth login。") from None
        except (HTTPError, OSError, RuntimeError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403, 404) or attempt == 4:
                raise SystemExit(f"下载失败 {name} ({type(exc).__name__}, HTTP {status})") from None
            delay = 5 * 2**attempt
            print(f"传输中断，{delay} 秒后重试 {name}", flush=True)
            time.sleep(delay)


def fetch_parts(folder, name, workers):
    """各分段独立续传。只在整包校验通过后发布到最终路径。"""
    from huggingface_hub import get_session, hf_hub_url
    from huggingface_hub.errors import HTTPError, LocalTokenNotFoundError
    from huggingface_hub.utils import build_hf_headers

    size, sha = FILES[name]
    url = hf_hub_url(REPO, filename=name, repo_type="dataset", revision=REV)
    cache = folder / ".cache" / "bones" / sha
    cache.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, size, PART))

    def piece(start):
        return cache / f"{start:012d}.part"

    # 已下载的分段和上次合并的临时文件已计入磁盘占用。
    tmp = cache / "assembled.tmp"
    saved = sum(piece(s).stat().st_size for s in offsets if piece(s).is_file())
    reusable = min(size, tmp.stat().st_size) if tmp.is_file() else 0
    if shutil.disk_usage(folder).free < 2 * size - saved - reusable + 2 * 1024**3:
        raise SystemExit(f"{folder} 空间不足以完成分段下载与合并。")

    def download(start):
        dest = piece(start)
        end = min(start + PART, size)
        for attempt in range(8):
            offset = start + (dest.stat().st_size if dest.exists() else 0)
            if offset == end:
                return dest
            if offset > end:
                raise ValueError(f"分段过长 {dest}")
            try:
                headers = build_hf_headers(token=True)
            except LocalTokenNotFoundError:
                raise SystemExit("请用已有数据集访问权的账号执行 hf auth login。") from None
            headers.update({"Range": f"bytes={offset}-{end-1}", "Accept-Encoding": "identity"})
            try:
                with get_session().stream("GET", url, headers=headers, timeout=20,
                                          follow_redirects=True) as response:
                    if response.status_code in (401, 403, 404):
                        raise ValueError(f"请检查数据集访问权限，HTTP {response.status_code}")
                    expected = f"bytes {offset}-{end-1}/{size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError("无效分段")
                    tick = time.monotonic()
                    with dest.open("ab") as f:
                        for block in response.iter_raw(chunk_size=1024**2):
                            if f.tell() + start + len(block) > end:
                                raise ValueError("响应数据超出预期分段")
                            f.write(block)
                            if time.monotonic() - tick > 20:
                                break
                            tick = time.monotonic()
                if dest.stat().st_size + start == end:
                    return dest
            except (HTTPError, OSError) as exc:
                print(f"分段 {start // PART + 1} 中断 ({type(exc).__name__})，将从断点续传", flush=True)
            if attempt < 7:
                time.sleep(min(2**attempt, 30))
        raise OSError(f"分段 {start} 下载失败，保留进度。")

    print(f"{workers} 个连接下载 {name}，共 {len(offsets)} 段", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(download, start) for start in offsets]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            if i % 10 == 0 or i == len(offsets):
                print(f"{name}  {i}/{len(offsets)}", flush=True)
    with tmp.open("wb") as output:
        for start in offsets:
            with piece(start).open("rb") as src:
                shutil.copyfileobj(src, output, length=8 * 1024**2)
    verify(tmp, size, sha)
    (folder / name).hardlink_to(tmp)
    tmp.unlink()
    for start in offsets:
        piece(start).unlink()
    print(f"保存完成  {folder / name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "bones_seed")
    parser.add_argument("--verify-only", action="store_true", help="仅校验本地文件，不联网")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 13),
                        help="G1 压缩包的下载连接数，多个连接时支持分段续传")
    args = parser.parse_args()
    folder = args.out.resolve()
    if not args.verify_only:
        folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        path = folder / name
        if not path.exists():
            if args.verify_only:
                raise SystemExit(f"缺少 {path}")
            if name == "g1.tar.gz" and args.workers > 1:
                fetch_parts(folder, name, args.workers)
                continue
            if shutil.disk_usage(folder).free < size + 2 * 1024**3:
                raise SystemExit(f"{folder} 空间不足，下载后需预留 2 GiB。")
            fetch(folder, name)
        verify(path, size, digest)


if __name__ == "__main__":
    main()
