"""SuperMimic GenCoord task for EngineAI's 24-joint serial PM01 EDU.

Call register_pm01(xml_path) after importing supermimic.tasks. The XML stays
external. Only serial_pm01_edu.xml and its sibling serial_links.xml are
required. When present, SDK mesh and texture assets are used for rendering.
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

TASK_ID = "SuperMimic-GenCoord-PM01"
_TEMPLATE = "SuperMimic-GenCoord-G1"
_LEG = ("HIP_PITCH", "HIP_ROLL", "HIP_YAW", "KNEE_PITCH", "ANKLE_PITCH", "ANKLE_ROLL")
_ARM = ("SHOULDER_PITCH", "SHOULDER_ROLL", "SHOULDER_YAW", "ELBOW_PITCH", "ELBOW_YAW")
JOINT_NAMES = tuple(
    f"J{i:02d}_{name}"
    for i, name in enumerate((
        *(f"{part}_{side}" for side in "LR" for part in _LEG),
        "WAIST_YAW",
        *(f"{part}_{side}" for side in "LR" for part in _ARM),
        "HEAD_YAW",
    ))
)

# EngineAI RL Lab, tracking/config/pm01/flat_env_cfg.py. SuperMimic relies
# on body zero being the floating root when computing tracking rewards.
BODY_NAMES = (
    "LINK_BASE",
    "LINK_HIP_ROLL_L", "LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L",
    "LINK_HIP_ROLL_R", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R",
    "LINK_TORSO_YAW",
    "LINK_SHOULDER_ROLL_L", "LINK_ELBOW_YAW_L",
    "LINK_SHOULDER_ROLL_R", "LINK_ELBOW_YAW_R",
    "LINK_HEAD_YAW",
)
_FEET = r"^collision_(left|right)_foot(_toe)?$"


def _add_assets(robot: ET.Element, folder: Path, base: ET.Element) -> bool:
    """Inline the asset manifest so attaching the MjSpec keeps valid paths."""
    manifest = folder / "assets.xml"
    if not manifest.is_file():
        return False
    assets = ET.parse(manifest).getroot()
    textures = True
    for item in assets.findall(".//*[@file]"):
        path = (folder / item.attrib["file"]).resolve()
        # An unexpanded Git LFS pointer is not a usable mesh or texture.
        if not path.is_file() or path.stat().st_size < 160:
            if item.tag == "texture":
                textures = False
                continue
            return False
        item.set("file", path.as_posix())
    if textures:
        ET.SubElement(robot, "asset").extend(assets)
    else:
        # A meshes-only checkout still gives geometrically accurate footage.
        ET.SubElement(robot, "asset").extend(assets.findall("mesh"))
        for geom in base.iter("geom"):
            geom.attrib.pop("material", None)
    return True


def build_spec(xml_path: str | Path):
    """Return a fresh, unactuated robot MjSpec for mjlab's scene builder."""
    import mujoco

    path = Path(xml_path).expanduser().resolve(strict=True)
    source = ET.parse(path).getroot()
    base = source.find("./worldbody/body[@name='LINK_BASE']")
    if base is None or base.find("freejoint") is None:
        raise ValueError(f"{path}: expected a floating LINK_BASE for PM01 EDU")
    include = base.find("include[@file='serial_links.xml']")
    if include is None:
        raise ValueError(f"{path}: expected the SDK's serial_links.xml include")
    base.remove(include)
    base.extend(ET.parse(path.with_name("serial_links.xml")).getroot())
    names = tuple(j.attrib["name"] for j in base.iter("joint"))
    if names != JOINT_NAMES:
        raise ValueError(f"Expected PM01 EDU joints J00..J23 in SDK order, got {names}")
    if not set(BODY_NAMES) <= {b.get("name") for b in base.iter("body")}:
        raise ValueError("PM01 EDU model lacks one or more tracked bodies")

    # Rebuild the robot subtree only. The scene supplies terrain and lights,
    # and EntityCfg supplies the initial keyframe and position actuators.
    robot = ET.Element("mujoco", model="pm01_edu")
    robot.extend(source.findall("compiler") + source.findall("default"))
    visuals = _add_assets(robot, path.parent, base)
    if not visuals:
        warnings.warn("PM01 visual assets incomplete, rendering collision shapes only.")
    ET.SubElement(robot, "worldbody").append(base)
    for body in base.iter("body"):
        for i, geom in enumerate(body.findall("geom")):
            cls = geom.get("class", "")
            if cls == "visual":
                if not visuals:
                    body.remove(geom)
                continue
            foot = cls.startswith(("collision_left_foot", "collision_right_foot"))
            geom.set("name", cls if foot else f"{body.attrib['name']}_{i}_collision")
            # Match the PM01 tracking configuration's disabled self collisions.
            # The floor is type 1, and foot friction must override its coefficient.
            geom.attrib.update(contype="0", conaffinity="1", priority="1" if foot else "0")
            if not visuals:
                geom.attrib.update(group="2", rgba="0.65 0.71 0.79 1")
    if base.find("site[@name='imu']") is None:
        ET.SubElement(base, "site", name="imu", pos="0 0 0")
    sensors = ET.SubElement(robot, "sensor")
    ET.SubElement(sensors, "gyro", name="imu_ang_vel", site="imu")
    ET.SubElement(sensors, "velocimeter", name="imu_lin_vel", site="imu")
    return mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))


def _robot_cfg(xml_path: Path):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    # EngineAI RL Lab c53f7ec, tasks/tracking/robots/pm01.py. Use the
    # tracking gains and armatures, including the lower ankle damping.
    omega = 2.0 * math.pi * 10.0
    groups = (
        ((".*HIP_PITCH.*", ".*HIP_ROLL.*", ".*KNEE_PITCH.*"), 0.0453, 164.0, None),
        ((".*ANKLE.*",), 0.0067, 52.0, 0.5),
        ((".*HIP_YAW.*", ".*SHOULDER.*", ".*ELBOW.*", "J12_WAIST_YAW", "J23_HEAD_YAW"),
         0.0067, 52.0, None),
    )
    actuators = []
    scale = {}
    for patterns, inertia, effort, damping in groups:
        kp = inertia * omega**2
        kd = 4.0 * inertia * omega if damping is None else damping
        actuators.append(BuiltinPositionActuatorCfg(
            target_names_expr=patterns, stiffness=kp, damping=kd,
            effort_limit=effort, armature=inertia,
        ))
        scale.update({expr: 0.25 * effort / kp for expr in patterns})
    cfg = EntityCfg(
        spec_fn=partial(build_spec, xml_path),
        sort_actuators=True,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.9),
            joint_pos={
                ".*HIP_PITCH.*": -0.06, ".*KNEE_PITCH.*": 0.12,
                ".*ANKLE_PITCH.*": -0.06, ".*ELBOW_PITCH.*": -0.25,
                "J14_SHOULDER_ROLL_L": 0.15, "J19_SHOULDER_ROLL_R": -0.15,
            },
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators), soft_joint_pos_limit_factor=0.9,
        ),
    )
    return cfg, scale


def _env_cfg(xml_path: Path, play: bool):
    from mjlab.tasks.registry import load_env_cfg

    # The registry returns independent deep copies, retaining the pinned
    # SuperMimic observation groups, reward changes and training/play settings.
    cfg = load_env_cfg(_TEMPLATE, play=play)
    robot, scale = _robot_cfg(xml_path)
    cfg.scene.entities = {"robot": robot}
    cfg.scene.sensors = ()  # GenCoord already removes the self-collision reward.
    cfg.actions["joint_pos"].scale = scale
    motion = cfg.commands["motion"]
    motion.anchor_body_name = BODY_NAMES[0]
    motion.body_names = BODY_NAMES
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FEET
    cfg.events["base_com"].params["asset_cfg"].body_names = (BODY_NAMES[0],)
    cfg.viewer.body_name = BODY_NAMES[0]
    return cfg


def register_pm01(xml_path: str | Path) -> str:
    """Register the serial PM01 EDU motion task and return its CLI task ID."""
    from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

    path = Path(xml_path).expanduser().resolve(strict=True)
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=_env_cfg(path, play=False),
        play_env_cfg=_env_cfg(path, play=True),
        rl_cfg=load_rl_cfg(_TEMPLATE),
    )
    return TASK_ID
