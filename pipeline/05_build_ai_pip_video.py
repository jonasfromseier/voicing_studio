#!/usr/bin/env python3
"""
Step 5: Build Smooth, Shot-Tracked, Real-ESRGAN AI-Sharpened Close-Up PiP Videos
- Bridges MediaPipe motion-blur dropouts inside verified continuous guitar shots
  (never crosses fiddle/audience camera cutaways).
- Interpolates & stabilizes fretboard crop boxes at 8-10 fps so finger movements
  and fast single-note bass runs play back smoothly in real time.
- Applies Real-ESRGAN (realesr-general-x4v3) 4x neural super-resolution to sharpen
  fret wires, inlays, and finger placement, then encodes compact H.264 PiP MP4s.
"""

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_PATH = Path("/home/antigravity/models/realesr-general-x4v3.pth")


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_realesrgan() -> nn.Module:
    sd = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=True)
    net = SRVGGNetCompact().eval()
    net.load_state_dict(sd.get("params", sd), strict=True)
    return net


def gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if len(arr) < 3 or sigma <= 0:
        return arr.copy()
    r = max(1, int(round(sigma * 3)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr, (r, r), mode="edge")
    return np.convolve(padded, k, mode="valid")


def normalize_anchor_box(fr: dict, vid_w: int, vid_h: int, zoom_roi: tuple[int, int, int, int] | None) -> tuple[float, float, float, float]:
    """Return (cx, cy, cw, ch) in full video pixel coordinates with clean 16:10 aspect."""
    x1, y1, x2, y2 = fr["crop_box"]
    if fr.get("from_zoom_roi") and zoom_roi is not None:
        zx1, zy1, _, _ = zoom_roi
        scale = 1.6
        x1 = zx1 + x1 / scale
        y1 = zy1 + y1 / scale
        x2 = zx1 + x2 / scale
        y2 = zy1 + y2 / scale

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    cw = max(96.0, float(x2 - x1))
    ch = max(60.0, float(y2 - y1))
    # Enforce crisp 16:10 fretboard framing without losing horizontal fret context
    target_ar = 1.6
    if cw / ch < target_ar:
        cw = min(float(vid_w), ch * target_ar)
    else:
        ch = min(float(vid_h), cw / target_ar)
    return cx, cy, cw, ch


def build_tracked_pip(
    name: str,
    src_mp4: Path,
    frame_analysis_path: Path,
    out_mp4: Path,
    out_meta_json: Path,
    offset_s: float,
    dur_s: float,
    out_fps: float,
    crf: int,
    guitar_windows: list[tuple[float, float]],
    zoom_roi: tuple[int, int, int, int] | None,
    net: nn.Module,
    out_w: int = 288,
    out_h: int = 180,
    sr_in_w: int = 96,
    sr_in_h: int = 60,
    batch_size: int = 16,
) -> None:
    t_wall = time.time()
    cap = cv2.VideoCapture(str(src_mp4))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fa = json.loads(frame_analysis_path.read_text())
    frames_meta = fa.get("frames", fa) if isinstance(fa, dict) else fa

    # Collect high-confidence MediaPipe anchors per continuous guitar window
    n_out = int(round(dur_s * out_fps))
    times = np.arange(n_out, dtype=np.float64) / out_fps

    active_mask = np.zeros(n_out, dtype=bool)
    boxes = np.zeros((n_out, 4), dtype=np.float64)  # cx, cy, cw, ch
    conf_curve = np.zeros(n_out, dtype=np.float64)
    vis_curve = np.zeros(n_out, dtype=np.int32)      # 0=cutaway, 1=tracked, 2=direct MP close-up

    for w0, w1 in guitar_windows:
        anchors = []
        for fr in frames_meta:
            if not fr.get("crop_path") or not fr.get("crop_box"):
                continue
            t_rel = float(fr["clip_time"]) - offset_s
            if w0 - 0.5 <= t_rel <= w1 + 0.5:
                cx, cy, cw, ch = normalize_anchor_box(fr, vid_w, vid_h, zoom_roi)
                hc = float(fr.get("hand_confidence") or 0.75)
                anchors.append((t_rel, cx, cy, cw, ch, hc))

        if not anchors:
            continue
        anchors.sort(key=lambda a: a[0])
        at = np.array([a[0] for a in anchors])
        acx = np.array([a[1] for a in anchors])
        acy = np.array([a[2] for a in anchors])
        acw = np.array([a[3] for a in anchors])
        ach = np.array([a[4] for a in anchors])
        ahc = np.array([a[5] for a in anchors])

        # Local rolling median (window=5) removes single-frame jitter WITHOUT breaking camera zooms
        if len(anchors) >= 5:
            def rolling_med(a, k=5):
                half = k // 2
                pad = np.pad(a, (half, half), mode="edge")
                return np.array([np.median(pad[j:j + k]) for j in range(len(a))], dtype=np.float64)
            acx = rolling_med(acx, 5)
            acy = rolling_med(acy, 5)
            acw = rolling_med(acw, 5)
            ach = rolling_med(ach, 5)

        idx = np.where((times >= w0) & (times <= w1))[0]
        if not len(idx):
            continue
        tw = times[idx]
        icx = gaussian_smooth_1d(np.interp(tw, at, acx), sigma=out_fps * 0.22)
        icy = gaussian_smooth_1d(np.interp(tw, at, acy), sigma=out_fps * 0.22)
        icw = gaussian_smooth_1d(np.interp(tw, at, acw), sigma=out_fps * 0.30)
        ich = gaussian_smooth_1d(np.interp(tw, at, ach), sigma=out_fps * 0.30)

        active_mask[idx] = True
        boxes[idx, 0] = icx
        boxes[idx, 1] = icy
        boxes[idx, 2] = icw
        boxes[idx, 3] = ich

        # Honest confidence curve: exact MediaPipe conf near anchors, slightly decayed tracked conf in bridged gaps
        for k, t_val in zip(idx, tw):
            d_near = float(np.min(np.abs(at - t_val)))
            near_i = int(np.argmin(np.abs(at - t_val)))
            if d_near <= 0.35:
                conf_curve[k] = ahc[near_i] * 100.0
                vis_curve[k] = 2
            else:
                decay = max(0.62, 0.82 - 0.04 * min(5.0, d_near))
                conf_curve[k] = min(ahc[near_i] * 100.0, decay * 100.0)
                vis_curve[k] = 2

    # Extract raw crops for all active frames
    n_active = int(active_mask.sum())
    print(f"[ai-pip] {name}: {n_active}/{n_out} active close-up frames ({n_active/n_out*100:.1f}%) at {out_fps} fps...", flush=True)

    raw_crops = {}
    orig_resized = {}
    active_indices = np.where(active_mask)[0].tolist()

    for i in active_indices:
        t_src = offset_s + times[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_src * src_fps)))
        ok, frame = cap.read()
        if not ok:
            active_mask[i] = False
            continue
        cx, cy, cw, ch = boxes[i]
        cw = min(float(vid_w), max(80.0, cw))
        ch = min(float(vid_h), max(50.0, ch))
        x1 = int(round(max(0.0, min(vid_w - cw, cx - cw / 2.0))))
        y1 = int(round(max(0.0, min(vid_h - ch, cy - ch / 2.0))))
        x2 = min(vid_w, x1 + int(round(cw)))
        y2 = min(vid_h, y1 + int(round(ch)))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            active_mask[i] = False
            continue
        raw_crops[i] = cv2.resize(crop, (sr_in_w, sr_in_h), interpolation=cv2.INTER_AREA)
        orig_resized[i] = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    cap.release()

    # Batched Real-ESRGAN 4x AI neural super-resolution on every active frame
    sharp_frames = {}
    valid_indices = sorted(raw_crops.keys())
    with torch.no_grad():
        for b0 in range(0, len(valid_indices), batch_size):
            batch_ids = valid_indices[b0:b0 + batch_size]
            arr = np.stack([raw_crops[k][:, :, ::-1] for k in batch_ids], axis=0).astype(np.float32) / 255.0
            inp = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
            out = net(inp).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
            for idx_in_b, frame_idx in enumerate(batch_ids):
                sr_bgr = (out[idx_in_b][:, :, ::-1] * 255.0).astype(np.uint8)
                sr_out = cv2.resize(sr_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                blended = cv2.addWeighted(sr_out, 0.85, orig_resized[frame_idx], 0.15, 0.0)
                sharp_frames[frame_idx] = blended
            if (b0 // batch_size) % 8 == 0:
                print(f"  [{name}] AI-sharpened {min(b0 + batch_size, len(valid_indices))}/{len(valid_indices)} frames ({time.time() - t_wall:.1f}s)", flush=True)

    # Pipe frames directly into ffmpeg to build a compact H.264 +faststart PiP video
    black = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", str(out_fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4), "-loglevel", "error",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n_out):
        fr_out = sharp_frames.get(i, black)
        proc.stdin.write(fr_out.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret}")

    meta = {
        "fps": out_fps,
        "duration": round(dur_s, 2),
        "active_windows": [[round(a, 2), round(b, 2)] for a, b in guitar_windows],
        "active_frames": len(sharp_frames),
        "total_frames": n_out,
        "coverage_pct": round(len(sharp_frames) / max(1, n_out) * 100.0, 1),
        "times": [round(float(t), 2) for t in times],
        "conf": [int(round(float(c))) for c in conf_curve],
        "vis": [int(v) for v in vis_curve],
        "ai_model": "Real-ESRGAN (realesr-general-x4v3)",
    }
    out_meta_json.write_text(json.dumps(meta))
    sz_kb = out_mp4.stat().st_size / 1024.0
    print(
        f"[ai-pip] DONE {name}: {out_mp4.name} = {sz_kb:.0f} KB bin (~{sz_kb*4/3:.0f} KB b64) | "
        f"{meta['coverage_pct']}% close-up coverage | {time.time() - t_wall:.1f}s total",
        flush=True,
    )


def main() -> None:
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    net = load_realesrgan()

    if only in ("all", "v2"):
        build_tracked_pip(
            name="V2_TomAnderson_720p",
            src_mp4=Path("/home/antigravity/video2/media/segment.mp4"),
            frame_analysis_path=Path("/home/antigravity/video2/data/frame_analysis.json"),
            out_mp4=Path("/home/antigravity/video2/media/pip_ai_sharp.mp4"),
            out_meta_json=Path("/home/antigravity/video2/data/pip_timeline.json"),
            offset_s=108.0,
            dur_s=57.5,
            out_fps=10.0,
            crf=31,
            guitar_windows=[(9.5, 28.5), (42.8, 57.5)],
            zoom_roi=(720, 310, 1140, 550),
            net=net,
        )

    if only in ("all", "v1"):
        build_tracked_pip(
            name="V1_MargaretRobertson_MSR",
            src_mp4=Path("/home/antigravity/media/segment.mp4"),
            frame_analysis_path=Path("/home/antigravity/data/frame_analysis.json"),
            out_mp4=Path("/home/antigravity/media/pip_ai_sharp.mp4"),
            out_meta_json=Path("/home/antigravity/data/pip_timeline.json"),
            offset_s=11.0,
            dur_s=184.5,
            out_fps=8.0,
            crf=34,
            guitar_windows=[(53.0, 87.5), (129.5, 170.0)],
            zoom_roi=None,
            net=net,
        )

    if only in ("all", "v3"):
        build_tracked_pip(
            name="V3_LoungeBar_Lerwick",
            src_mp4=Path("/home/antigravity/video3/media/segment.mp4"),
            frame_analysis_path=Path("/home/antigravity/video3/data/frame_analysis.json"),
            out_mp4=Path("/home/antigravity/video3/media/pip_ai_sharp.mp4"),
            out_meta_json=Path("/home/antigravity/video3/data/pip_timeline.json"),
            offset_s=5.5,
            dur_s=77.5,
            out_fps=8.0,
            crf=33,
            guitar_windows=[(0.0, 50.0), (56.5, 77.5)],
            zoom_roi=None,
            net=net,
        )


if __name__ == "__main__":
    main()
