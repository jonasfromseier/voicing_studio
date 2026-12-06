#!/usr/bin/env python3
"""
Step 11: Whole-Neck Stable PiP Recropping across all 4 video recordings.
Replaces jittery hand-chasing crops (which clipped the nut '0' and constantly
changed zoom) with clean, stable whole-neck crops that keep the ENTIRE fretboard
from body joint (fret 14) past the nut (fret 0) in frame whenever the source
camera shows the neck.
"""
import json, subprocess, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/home/antigravity")
SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)


def interp_box(t: float, keyframes: list[tuple[float, tuple[float, float, float, float]]]):
    """Piecewise-linear interpolation between (t, (x0, y0, x1, y1)) keyframes."""
    if t <= keyframes[0][0]:
        return keyframes[0][1]
    if t >= keyframes[-1][0]:
        return keyframes[-1][1]
    for i in range(len(keyframes) - 1):
        t0, b0 = keyframes[i]
        t1, b1 = keyframes[i + 1]
        if t0 <= t <= t1:
            a = (t - t0) / max(1e-6, t1 - t0)
            return tuple(b0[k] * (1.0 - a) + b1[k] * a for k in range(4))
    return keyframes[-1][1]


def in_windows(t: float, windows: list[tuple[float, float]]) -> bool:
    return any(w0 <= t <= w1 for w0, w1 in windows)


def sharpen_frame(img: np.ndarray) -> np.ndarray:
    """Crisp, natural unsharp mask (no plastic hallucination artifacts)."""
    blur = cv2.GaussianBlur(img, (0, 0), 1.1)
    return cv2.addWeighted(img, 1.38, blur, -0.38, 0)


def build_whole_neck_pip(
    name: str,
    src_mp4: Path,
    out_mp4: Path,
    start_s: float,
    dur_s: float,
    fps: float,
    active_windows: list[tuple[float, float]],
    keyframes: list[tuple[float, tuple[float, float, float, float]]],
    out_w: int = 480,
    out_h: int = 270,
):
    t_s = time.time()
    cap = cv2.VideoCapture(str(src_mp4))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(round(dur_s * fps))

    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    black = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    active_cnt = 0
    for k in range(n_frames):
        rel_t = k / fps
        if not in_windows(rel_t, active_windows):
            proc.stdin.write(black.tobytes())
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_s + rel_t) * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            proc.stdin.write(black.tobytes())
            continue

        x0, y0, x1, y1 = interp_box(rel_t, keyframes)
        ix0, ix1 = max(0, int(round(x0 * W))), min(W, int(round(x1 * W)))
        iy0, iy1 = max(0, int(round(y0 * H))), min(H, int(round(y1 * H)))
        crop = fr[iy0:iy1, ix0:ix1]
        if crop.size == 0:
            proc.stdin.write(black.tobytes())
            continue
        # Aspect-preserving letterbox/fit to (out_w, out_h) — actually fill cleanly to exact target box
        resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        resized = sharpen_frame(resized)
        proc.stdin.write(resized.tobytes())
        active_cnt += 1

    proc.stdin.close()
    proc.wait()
    cap.release()
    tmp_mp4.replace(out_mp4)
    print(f"  [recrop:{name}] {out_mp4} ({active_cnt}/{n_frames} active frames, {time.time()-t_s:.1f}s)", flush=True)


def main():
    # 1. Tom Anderson (video2, 108.0..165.5s = 57.5s, 10fps)
    build_whole_neck_pip(
        "tom",
        ROOT / "video2/media/segment.mp4",
        ROOT / "video2/media/pip_ai_sharp.mp4",
        start_s=108.0, dur_s=57.5, fps=10.0,
        active_windows=[(9.5, 28.5), (42.8, 57.5)],
        keyframes=[
            (9.5,  (0.56, 0.44, 0.96, 0.74)),
            (28.5, (0.58, 0.44, 0.96, 0.74)),
            (42.8, (0.04, 0.24, 0.96, 0.78)),
            (44.8, (0.04, 0.24, 0.96, 0.78)),
            (46.0, (0.14, 0.40, 0.98, 0.86)),
            (47.2, (0.34, 0.46, 0.98, 0.84)),
            (49.2, (0.58, 0.44, 0.96, 0.74)),
            (57.5, (0.58, 0.44, 0.96, 0.74)),
        ],
    )

    # 2. Margaret Robertson (root, 11.0..195.5s = 184.5s, 8fps)
    build_whole_neck_pip(
        "margaret",
        ROOT / "media/segment.mp4",
        ROOT / "media/pip_ai_sharp.mp4",
        start_s=11.0, dur_s=184.5, fps=8.0,
        active_windows=[(53.0, 87.5), (129.5, 170.0)],
        keyframes=[
            (53.0,  (0.30, 0.34, 0.84, 0.78)),
            (59.0,  (0.30, 0.34, 0.84, 0.78)),
            (61.5,  (0.24, 0.36, 0.99, 0.90)),
            (87.5,  (0.24, 0.36, 0.99, 0.90)),
            (129.5, (0.30, 0.38, 0.90, 0.84)),
            (149.0, (0.30, 0.38, 0.90, 0.84)),
            (151.0, (0.32, 0.44, 0.99, 0.94)),
            (161.0, (0.32, 0.44, 0.99, 0.94)),
            (163.0, (0.26, 0.38, 0.78, 0.80)),
            (170.0, (0.26, 0.38, 0.78, 0.80)),
        ],
    )

    print("[step11] WHOLE-NECK PiPs RECROPPED!", flush=True)


if __name__ == "__main__":
    main()
