"""Render a saved 50 Hz training trace. Set MUJOCO_GL before launching Python."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 960, 540
CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def font(size):
    if CJK.is_file():
        return ImageFont.truetype(str(CJK), size, index=2)
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 on hosts without any system fonts
        return ImageFont.load_default()


def annotate(rgb, robot, step, resets, recent, index, total, fonts, reference=False):
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame, "RGBA")
    dark, accent = (12, 24, 37, 226), "#67e6ca"
    draw.rounded_rectangle((18, 16, 320, 66), 10, fill=dark)
    draw.text((34, 40), robot, font=fonts[0], anchor="lm", fill=accent)
    draw.line((121, 28, 121, 54), fill="#536576", width=1)
    if reference:
        label = "参考动作 · 非训练" if CJK.is_file() else "Reference only"
    else:
        label = f"训练  第 {step:,} 轮" if CJK.is_file() else f"Iteration  {step:,}"
    draw.text((138, 40), label, font=fonts[1], anchor="lm", fill="white")
    draw.rounded_rectangle((778, 16, 942, 66), 10, fill=dark)
    reset_label = f"重置  {resets:,} 次" if CJK.is_file() else f"Resets  {resets:,}"
    draw.text((860, 40), reset_label, font=fonts[1], anchor="mm",
              fill="#ffb65d" if recent else "white")
    draw.rounded_rectangle((18, 484, 246, 520), 8, fill=dark)
    clock = "仿真时间" if CJK.is_file() else "Simulation"
    draw.text((32, 501), f"{clock}    {index/50:05.2f} / {total/50:05.2f} s",
              font=fonts[2], anchor="lm", fill="white")
    draw.rectangle((0, HEIGHT - 4, WIDTH, HEIGHT), fill=dark)
    draw.rectangle((0, HEIGHT - 4, WIDTH * (index + 1) / total, HEIGHT), fill=accent)
    return frame.tobytes()


def draw_ground(scene, center):
    """Give standalone robot MJCFs a ground reference, without changing physics."""
    x, y = np.round(center[:2])
    color = np.array([0.21, 0.28, 0.35, 1], dtype=np.float32)
    mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
                    np.array([60., 60., 0.01]), np.array([x, y, -0.01]),
                    np.eye(3).ravel(), color)
    scene.ngeom += 1


def render(model_path, trace_path, output):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must be a new .mp4 file")
    if output.exists():
        raise FileExistsError(output)
    model = mj.MjModel.from_binary_path(str(model_path))
    with np.load(trace_path, allow_pickle=False) as trace:
        poses, resets, steps = trace["qpos"], trace["reset"], trace["steps"]
        robot = str(trace["robot"].item())
        if trace["fps"].item() != 50 or robot not in ("G1", "PM01"):
            raise ValueError("Expected a 50 Hz G1 or PM01 trace")
    count = len(poses)
    if (count == 0 or poses.shape != (count, model.nq) or not np.isfinite(poses).all()
            or resets.shape != (count,) or resets.dtype != np.bool_
            or steps.shape != (count,) or not np.issubdtype(steps.dtype, np.integer)):
        raise ValueError("Invalid or mismatched training trace")
    free = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError("Expected one floating robot base")
    root = model.jnt_bodyid[free[0]]
    data = mj.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.global_.fovy = 42
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.6
    needs_ground = not np.any(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    if needs_ground:
        model.vis.rgba.fog[:] = [0.14, 0.19, 0.25, 1.0]
        model.vis.map.fogstart = 3.0 / model.stat.extent
        model.vis.map.fogend = 9.0 / model.stat.extent
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 135, -24, 2.75
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    fonts = (font(23), font(18), font(14))
    totals = np.cumsum(resets)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Only completed files are visible to the dashboard. Hard-link creation
    # also fails if a concurrent renderer has already published this name.
    with TemporaryDirectory(dir=output.parent, prefix=".render-") as staging:
        video = Path(staging) / "video.mp4"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
               "-framerate", "25", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-threads", "2", "-preset", "veryfast", "-crf", "19",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                # Each pair uses its last pose. Include reset events on both
                # ticks and jump the camera immediately at episode boundaries.
                for start in range(0, count, 2):
                    i = min(start + 1, count - 1)
                    data.qpos[:] = poses[i]
                    mj.mj_forward(model, data)
                    center = data.xpos[root].copy()
                    center[2] = max(0.48, center[2] - 0.04)
                    if start == 0 or resets[start:i + 1].any():
                        camera.lookat[:] = center
                    else:
                        camera.lookat[:] += (center - camera.lookat) * 0.35
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    if needs_ground:
                        draw_ground(renderer.scene, center)
                    recent = resets[max(0, i - 24):i + 1].any()
                    pixels = annotate(renderer.render(), robot, steps[i], totals[i],
                                      recent, i, count, fonts, trace_path.name == "reference.npz")
                    encoder.stdin.write(pixels)
                encoder.stdin.close()
                if encoder.wait():
                    raise subprocess.CalledProcessError(encoder.returncode, cmd)
        if video.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced an empty video")
        os.link(video, output)
    print(f"{output} | {robot} | {(count + 1) // 2} frames at 25 fps | {totals[-1]} resets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.model, args.trace, args.output)
