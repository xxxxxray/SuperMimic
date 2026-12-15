"""Convert EngineAI PM01 EDU dance.csv (30 Hz) or dance.npz (50 Hz) to MJLab."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# EngineAI engineai_rl_lab tracking/robots/pm01.py, joint_sdk_names.
# The CSV uses this order. The Isaac Lab NPZ uses a different, named order.
SDK_JOINTS = """
J00_HIP_PITCH_L J01_HIP_ROLL_L J02_HIP_YAW_L J03_KNEE_PITCH_L J04_ANKLE_PITCH_L J05_ANKLE_ROLL_L
J06_HIP_PITCH_R J07_HIP_ROLL_R J08_HIP_YAW_R J09_KNEE_PITCH_R J10_ANKLE_PITCH_R J11_ANKLE_ROLL_R
J12_WAIST_YAW
J13_SHOULDER_PITCH_L J14_SHOULDER_ROLL_L J15_SHOULDER_YAW_L J16_ELBOW_PITCH_L J17_ELBOW_YAW_L
J18_SHOULDER_PITCH_R J19_SHOULDER_ROLL_R J20_SHOULDER_YAW_R J21_ELBOW_PITCH_R J22_ELBOW_YAW_R
J23_HEAD_YAW
""".split()
FPS = 50


def xml_joints(xml: Path) -> list[str]:
    base = ET.parse(xml).find("./worldbody/body[@name='LINK_BASE']")
    if base is None or base.find("freejoint") is None:
        raise ValueError("Expected a floating LINK_BASE in serial_pm01_edu.xml")
    # The SDK splits the kinematic tree out of the top-level MJCF.
    include = base.find("include")
    if include is not None:
        if include.get("file") != "serial_links.xml" or base.find("body") is not None:
            raise ValueError("Expected the SDK serial_links.xml include")
        base = ET.parse(xml.with_name("serial_links.xml")).getroot()
    names = [joint.attrib["name"] for joint in base.iter("joint")]
    if sorted(names) != sorted(SDK_JOINTS):
        raise ValueError("Expected exactly the 24 PM01 EDU joints in the SDK XML")
    return names


def check_quaternions(quats: np.ndarray) -> None:
    if not np.allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-4):
        raise ValueError("Expected unit root quaternions")


def from_csv(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    motion = np.loadtxt(path, delimiter=",", ndmin=2)
    if motion.shape[1] != 31 or len(motion) < 3 or not np.isfinite(motion).all():
        raise ValueError("Expected 30 Hz PM01 CSV with XYZ, XYZW and 24 joint angles")
    check_quaternions(motion[:, 3:7])
    # Like EngineAI scripts/csv_to_npz.py, sample [0, duration) at 50 Hz.
    t = np.arange(len(motion)) / 30.0
    target = np.arange(0, t[-1], 1.0 / FPS)
    rotations = Slerp(t, Rotation.from_quat(motion[:, 3:7]))(target)
    xyz = np.column_stack([np.interp(target, t, col) for col in motion[:, :3].T])
    angles = np.column_stack([
        np.interp(target, t, motion[:, 7 + SDK_JOINTS.index(name)]) for name in names
    ])
    # The relative rotation in this order gives angular velocity in world axes.
    omega = (rotations[2:] * rotations[:-2].inv()).as_rotvec() * (FPS / 2)
    return {
        "joint_pos": angles,
        "joint_vel": np.gradient(angles, 1.0 / FPS, axis=0),
        "root_pos_w": xyz,
        "root_quat_w": rotations.as_quat()[:, [3, 0, 1, 2]],
        "root_lin_vel_w": np.gradient(xyz, 1.0 / FPS, axis=0),
        "root_ang_vel_w": np.pad(omega, ((1, 1), (0, 0)), mode="edge"),
    }


def from_npz(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as clip:
        src_names = clip["joint_names"].tolist()
        if clip["fps"].item() != FPS or sorted(src_names) != sorted(names):
            raise ValueError("Expected EngineAI 50 Hz PM01 NPZ with all 24 joint names")
        order = [src_names.index(name) for name in names]
        # EngineAI's PM01 Isaac Lab export stores LINK_BASE first, in WXYZ.
        return {
            "joint_pos": clip["joint_pos"][:, order],
            "joint_vel": clip["joint_vel"][:, order],
            "root_pos_w": clip["body_pos_w"][:, 0],
            "root_quat_w": clip["body_quat_w"][:, 0],
            "root_lin_vel_w": clip["body_lin_vel_w"][:, 0],
            "root_ang_vel_w": clip["body_ang_vel_w"][:, 0],
        }


def convert(source: Path, xml: Path, output: Path) -> None:
    names = xml_joints(xml)
    loader = {".csv": from_csv, ".npz": from_npz}.get(source.suffix.lower())
    if loader is None or output.suffix.lower() != ".npz":
        raise ValueError("Use --input dance.csv or dance.npz and --output NEW_FILE.npz")
    data = loader(source, names)
    count = len(data["joint_pos"])
    for key, width in zip(data, (24, 24, 3, 4, 3, 3), strict=True):
        x = data[key].astype(np.float32)
        if count < 3 or x.shape != (count, width) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} in {source}")
        data[key] = x
    check_quaternions(data["root_quat_w"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, fps=[float(FPS)], joint_names=names, **data)
    print(f"{source} -> {output}, {count} frames at {FPS} Hz, {len(names)} joints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="EngineAI PM01 dance.csv or dance.npz")
    parser.add_argument("--xml", type=Path, required=True, help="SDK serial_pm01_edu.xml")
    parser.add_argument("--output", type=Path, required=True, help="New local MJLab .npz file")
    args = parser.parse_args()
    convert(args.input, args.xml, args.output)
