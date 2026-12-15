"""Render saved 50 Hz G1 traces. Set MUJOCO_GL before launching Python."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 960, 540
KINDS = {"reference": ("参考预览", "Reference preview"),
         "training": ("训练", "Training"), "eval": ("独立评测", "Evaluation")}


def chinese_font():
    candidates = [(os.environ.get("VIDEO_FONT"), 0),
                  ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
                  ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
                  ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
                  (Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts/msyhbd.ttc", 0)]
    for path, face in candidates:
        if path and Path(path).is_file():
            try:
                ImageFont.truetype(str(path), 16, index=face)
                return str(path), face
            except OSError:
                continue
    return None


CJK = chinese_font()


def font(size):
    if CJK:
        return ImageFont.truetype(CJK[0], size, index=CJK[1])
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 on hosts without any system fonts
        return ImageFont.load_default()


def text_value(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return " ".join(str(value).split())


def load_trace(path, nq):
    with np.load(path, allow_pickle=False) as trace:
        poses, resets, steps = trace["qpos"], trace["reset"], trace["steps"]
        reference = trace.get("reference_qpos")
        kind = "reference" if path.name == "reference.npz" else "training"
        if "kind" in trace:
            kind = text_value(trace["kind"].item())
        if trace["fps"].item() != 50 or text_value(trace["robot"].item()) != "G1":
            raise ValueError("Expected a 50 Hz G1 trace")
        names = trace.get("motion_name", np.array(""))
    count = len(poses)
    if (kind not in KINDS or count == 0 or poses.shape != (count, nq)
            or not np.isfinite(poses).all() or resets.shape != (count,)
            or resets.dtype != np.bool_ or steps.shape != (count,)
            or not np.issubdtype(steps.dtype, np.integer)):
        raise ValueError("Invalid or mismatched G1 trace")
    if reference is not None and (reference.shape != poses.shape or not np.isfinite(reference).all()):
        raise ValueError("reference_qpos must have the same shape as qpos and finite values")
    if names.dtype.kind not in "US" or names.shape not in ((), (count,)):
        raise ValueError("motion_name must be a string or one string per input frame")
    labels = [text_value(names.item())] * count if not names.ndim else [text_value(n) for n in names]
    return poses, resets, steps, reference, kind, labels


def fit_name(text, face, width):
    # Keep both ends: the performer ID is often at the end of a long filename.
    if not CJK:
        text = text.encode("ascii", "replace").decode()
    if face.getlength(text) <= width:
        return text
    lo, hi = 0, len(text) // 2
    while hi - lo > 1:
        n = (lo + hi) // 2
        if face.getlength(text[:n] + " ... " + text[-n:]) <= width:
            lo = n
        else:
            hi = n
    return text[:lo] + " ... " + (text[-lo:] if lo else "")


def annotate(rgb, kind, name, step, resets, recent, index, total, fonts, split, markers):
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame, "RGBA")
    dark, accent, orange = (10, 23, 37, 232), "#70edd1", "#ffbc65"
    draw.rectangle((0, 0, WIDTH, 56), fill=dark)
    draw.text((22, 27), "G1", font=fonts[0], anchor="lm", fill=accent)
    draw.line((81, 15, 81, 41), fill="#526474", width=1)
    label = KINDS[kind][0 if CJK else 1]
    if kind != "reference":
        label += f"    第 {step:,} 轮" if CJK else f"    Iteration {step:,}"
    draw.text((102, 27), label, font=fonts[1], anchor="lm", fill="white")
    reset_label = f"重置  {resets:,} 次" if CJK else f"Resets  {resets:,}"
    draw.text((938, 27), reset_label, font=fonts[1], anchor="rm",
              fill=orange if recent else "white")
    if split:
        draw.line((WIDTH // 2, 57, WIDTH // 2, 485), fill=dark, width=2)
        captions = ("策略轨迹", "参考动作") if CJK else ("Policy", "Reference")
        if kind == "reference":
            captions = ("预览动作", "参考动作") if CJK else ("Preview", "Reference")
        for side, caption in enumerate(captions):
            x = 18 + side * (WIDTH // 2)
            draw.rounded_rectangle((x, 72, x + 110, 105), radius=7, fill=dark)
            draw.text((x + 55, 87), caption, anchor="mm", font=fonts[2],
                      fill=accent if not side else "#acd5ff")
    draw.rectangle((0, 485, WIDTH, HEIGHT), fill=dark)
    draw.text((22, 508), "动作" if CJK else "Motion", font=fonts[2], anchor="lm", fill=accent)
    name = name or ("未记录" if CJK else "Unknown")
    draw.text((100, 508), fit_name(name, fonts[2], 625), font=fonts[2], anchor="lm", fill="white")
    draw.text((938, 508), f"{(index+1)/50:05.2f} / {total/50:05.2f} s",
              font=fonts[2], anchor="rm", fill="white")
    draw.rectangle((0, HEIGHT - 5, WIDTH, HEIGHT), fill="#476072")
    draw.rectangle((0, HEIGHT - 5, WIDTH * (index + 1) / total, HEIGHT), fill=accent)
    for x in markers:
        draw.rectangle((x, HEIGHT - 11, x + 2, HEIGHT), fill=orange)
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
    poses, resets, steps, reference, kind, labels = load_trace(trace_path, model.nq)
    count = len(poses)
    tracks = [poses] if reference is None else [poses, reference]
    split = len(tracks) == 2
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
    cameras = [mj.MjvCamera() for _ in tracks]
    for camera in cameras:
        camera.azimuth, camera.elevation, camera.distance = 135, -24, 3.0 if split else 2.85
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    fonts = (font(24), font(20), font(16))
    totals = np.cumsum(resets)
    markers = (np.flatnonzero(resets) * (WIDTH - 2) // count).tolist()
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
        with mj.Renderer(model, height=HEIGHT, width=WIDTH // len(tracks)) as renderer:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                # Each pair uses its last pose. Include reset events on both
                # ticks and jump the camera immediately at episode boundaries.
                for start in range(0, count, 2):
                    i = min(start + 1, count - 1)
                    views = []
                    for camera, track in zip(cameras, tracks, strict=True):
                        data.qpos[:] = track[i]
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
                        views.append(renderer.render())
                    recent = resets[max(0, i - 24):i + 1].any()
                    rgb = np.concatenate(views, axis=1) if split else views[0]
                    pixels = annotate(rgb, kind, labels[i], steps[i], totals[i],
                                      recent, i, count, fonts, split, markers)
                    encoder.stdin.write(pixels)
                encoder.stdin.close()
                if encoder.wait():
                    raise subprocess.CalledProcessError(encoder.returncode, cmd)
        if video.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced an empty video")
        os.link(video, output)
    print(f"{output} | G1 {kind} | {(count + 1) // 2} frames at 25 fps | {totals[-1]} resets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.model, args.trace, args.output)
