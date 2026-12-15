"""Fetch one G1 example or the 40 G1 CSVs from the public LAFAN1 retarget."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
REV = "ce1572906efe6157840e8474d5a0d7aa87481e74"
SAMPLE = "g1/run1_subject5.csv"
SHA256 = "eacc38d7d6f5d7f32bfefcdf5d91510fea5f815000be870f91cc6e3483a126f6"


def sources(all_clips):
    if not all_clips:
        return [SAMPLE]
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}"
    with urlopen(url, timeout=45) as response:
        info = json.load(response)
    paths = [item["rfilename"] for item in info["siblings"]]
    clips = sorted(p for p in paths if re.fullmatch(r"g1/[A-Za-z0-9_]+\.csv", p))
    if len(clips) != 40 or info["sha"] != REV:
        raise ValueError("Unexpected dataset manifest")
    return clips


def download(src, out):
    dest = out / Path(src).name
    if dest.exists():
        data = dest.read_bytes()
    else:
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{src}"
        with urlopen(url, timeout=90) as response:
            data = response.read()
    if src == SAMPLE and hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Sample integrity check failed for {dest}")
    rows = data.splitlines()
    if len(rows) < 3 or any(row.count(b",") != 35 for row in rows):
        raise ValueError(f"Unexpected G1 CSV structure in {src}")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    print(f"{dest}  {len(rows)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="download all 40 clips")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "csv")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    for source in sources(opts.all):
        download(source, opts.out)
