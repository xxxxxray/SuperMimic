"""离线核验 G1 动作库和 LAFAN1，列出需复查的动作，不修改训练集。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from eval_g1 import Library, clip_digest
from prepare_g1 import check_arrays


def audit(root, lafan, metadata=None):
    folder = root/"packed_final"
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, check=True)
    report = json.loads((root/"audit.json").read_text(encoding="utf-8"))
    lib = Library(folder)
    table = pd.read_parquet(root/"feasibility.parquet")
    selected = table.loc[~table.infeasible].copy()
    if (len(table) != report["named"] or len(selected) != report["kept"]
            or selected["clip"].tolist() != lib.names
            or not np.array_equal(lib.lengths, selected.frames.to_numpy())
            or int(lib.lengths.sum()) != report["frames"]):
        raise ValueError("动作索引与筛选结果不符")
    if metadata:
        m = pd.read_parquet(metadata, columns=["filename", "move_duration_frames"])
        f = m.set_index("filename").loc[lib.names, "move_duration_frames"]
        report["metadata_duration_hours"] = float(f.sum()/120/3600)
        report["metadata_resampled_mismatch"] = int((1 + (f-1)*5//12 != lib.lengths).sum())
    probe = np.linspace(0, len(lib.names)-1, 128, dtype=int)
    for i in probe:
        lib.clip(int(i))
    no_contact = selected.contact_frames == 0
    fast = selected.max_speed_rad_s > 40.
    flags = no_contact | fast | (selected.limit_frames > 0)
    report.update(speed_over_40=int(fast.sum()), flagged=int(flags.sum()),
                  kneeling=int(selected.loc[no_contact, "clip"].str.startswith("kneeling_").sum()),
                  crawling=int(selected.loc[no_contact, "clip"].str.startswith("crawl_").sum()),
                  no_contact_highest_min=float(selected.loc[no_contact, "zmin_min"].max()),
                  stance_median_mean_m=float(selected.stance_foot_med.mean()),
                  stance_median_std_m=float(selected.stance_foot_med.std()),
                  speed_p99=float(selected.max_speed_rad_s.quantile(.99)))
    flags_table = selected.loc[flags].copy()
    flags_table["no_foot_contact"] = no_contact.loc[flags]
    flags_table["speed_over_40"] = fast.loc[flags]
    flags_table.to_csv(root/"review.csv", index=False)
    other = Library(lafan)
    if len(other.names) != 40 or other.joints != lib.joints:
        raise ValueError("LAFAN1 数量或关节顺序不符")
    by_length = {}
    total = 0
    for i, name in enumerate(other.names):
        clip = other.clip(i)
        check_arrays(dict(clip, fps=np.array([50]), joint_names=np.array(other.joints)), lib.joints)
        frames = len(clip["joint_pos"])
        total += frames
        by_length.setdefault(frames, set()).add(clip_digest(clip))
    duplicates = sum(clip_digest(lib.clip(i)) in by_length[int(n)]
                     for i, n in enumerate(lib.lengths) if n in by_length)
    report.update(lafan_clips=len(other.names), lafan_frames=total, lafan_hours=total/50/3600,
                  name_overlap=len(set(other.names).intersection(lib.names)),
                  exact_overlap=duplicates, manifest_sha256=sha256((folder/"SHA256SUMS").read_bytes()).hexdigest(),
                  ordered_motion_sha256=lib.motion_sha256())
    output = json.dumps(report, indent=2, allow_nan=False)
    tmp = root/".verification.json.tmp"
    tmp.write_text(output+"\n", encoding="utf-8")
    tmp.replace(root/"verification.json")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bones_seed"))
    parser.add_argument("--lafan", type=Path, default=Path("data/lafan40"))
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    audit(args.root, args.lafan, args.metadata)
