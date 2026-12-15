"""Convert *G1 LAFAN1* CSV files to local MJLab clips, with no registry upload."""
import argparse
import inspect
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from mjlab.scripts.csv_to_npz import MotionLoader


def convert(source: Path, output_dir: Path) -> None:
    names = [j.attrib["name"] for j in ET.parse(G1_XML).findall(".//worldbody//joint[@name]")]
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("Expected 29 distinct G1 joints")
    output_dir.mkdir(exist_ok=True, parents=True)
    path = output_dir / (source.stem + ".npz")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    # The pinned DDP build has a fixed joint list. Newer MJLab accepts names.
    extra = {}
    if "joint_names" in inspect.signature(MotionLoader).parameters:
        extra["joint_names"] = names
    else:
        from mjlab.scripts.csv_to_npz import JOINT_NAMES
        if list(JOINT_NAMES) != names:
            raise ValueError("G1 joint ordering differs between CSV and robot")
    with source.open(encoding="utf-8") as f:
        if len(f.readline().split(",")) != 36:
            raise ValueError("Expected G1 LAFAN1 CSV with xyz, xyzw and 29 joints")
    m = MotionLoader(str(source), input_fps=30.0, output_fps=50.0, device="cpu", **extra)
    data = {
        "joint_pos": m.motion_dof_poss.numpy(),
        "joint_vel": m.motion_dof_vels.numpy(),
        "root_pos_w": m.motion_base_poss.numpy(),
        "root_quat_w": m.motion_base_rots.numpy(),
        "root_lin_vel_w": m.motion_base_lin_vels.numpy(),
        "root_ang_vel_w": m.motion_base_ang_vels.numpy(),
    }
    for field, width in zip(data, (29, 29, 3, 4, 3, 3), strict=True):
        x = data[field]
        if x.shape != (m.output_frames, width) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {field} in {source}")
    if not np.allclose(np.linalg.norm(data["root_quat_w"], axis=1), 1.0, atol=1e-4):
        raise ValueError(f"Invalid quaternion norms in {source}")
    with path.open("xb") as f:
        np.savez_compressed(f, fps=[50.0], joint_names=names, **data)
    print(f"{source} -> {path}, {m.output_frames} frames at 50 Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for csv in args.csv:
        convert(csv, args.out)
