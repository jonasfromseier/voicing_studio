#!/usr/bin/env python3
"""
30-second Lab Prep for Margaret Set 1 (site 00:57.0 .. 01:27.0 = segment.mp4 68.0s .. 98.0s):
  1. Extracts exact 30.0s clip.mp4 and clip.wav
  2. Runs MVSep BS-RoFormer Dedicated Violin (~9 chunks) -> guitar_clean.wav & violin_clean.wav
  3. Renders 1-fps visual overview sheet (scratch/lab_30s_overview.jpg)
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
from bs_roformer import BSRoformer

ROOT = Path("/home/antigravity")
LAB = ROOT / "lab_m1_30s"
SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)
SRC_MP4 = ROOT / "media/segment.mp4"
SRC_WAV = ROOT / "media/segment.wav"
OLD_DEMUCS_WAV = ROOT / "media/stems/guitar_isolated.wav"

SEG_START = 68.0   # site 00:57.0 (11.0s offset)
SEG_DUR = 30.0     # -> site 01:27.0 (segment.mp4 98.0s)

MODEL_CKPT = Path("/home/antigravity/models/sep/bs_violin.ckpt")
MODEL_YAML = Path("/home/antigravity/models/sep/bs_violin.yaml")


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def main():
    LAB.mkdir(parents=True, exist_ok=True)
    clip_mp4 = LAB / "clip.mp4"
    clip_wav = LAB / "clip.wav"
    gtr_wav = LAB / "guitar_clean.wav"
    vln_wav = LAB / "violin_clean.wav"

    if not clip_mp4.exists():
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", str(SEG_START), "-t", str(SEG_DUR), "-i", str(SRC_MP4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-bf", "0",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(clip_mp4),
        ], check=True)
        print(f"[lab30] Extracted {clip_mp4}", flush=True)

    if not clip_wav.exists():
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", str(SEG_START), "-t", str(SEG_DUR), "-i", str(SRC_WAV),
            "-ar", "44100", "-ac", "2", str(clip_wav),
        ], check=True)
        print(f"[lab30] Extracted {clip_wav}", flush=True)

    # Render 1-fps visual overview sheet (5 rows x 6 cols = 30 seconds)
    cap = cv2.VideoCapture(str(clip_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tiles = []
    for sec in range(30):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((sec + 0.5) * fps)))
        ok, fr = cap.read()
        if not ok:
            fr = np.zeros((H, W, 3), dtype=np.uint8)
        # Crop to neck region [0.22..1.00, 0.30..0.92] so hand & frets are clear
        crop = fr[int(H * 0.30):int(H * 0.92), int(W * 0.22):W]
        tile = cv2.resize(crop, (240, 150))
        site_t = 57 + sec
        lbl = f"{site_t//60:02d}:{site_t%60:02d} (t={sec:02d}s)"
        cv2.rectangle(tile, (0, 0), (140, 20), (12, 15, 20), -1)
        cv2.putText(tile, lbl, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    rows = [np.hstack(tiles[r * 6 : (r + 1) * 6]) for r in range(5)]
    sheet = np.vstack(rows)
    ov_path = SCRATCH / "lab_30s_overview.jpg"
    cv2.imwrite(str(ov_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"[lab30] Saved visual overview: {ov_path}", flush=True)

    # Run BS-RoFormer Dedicated Violin on the 30.0s clip
    if not (gtr_wav.exists() and vln_wav.exists()):
        mix, sr = sf.read(clip_wav, dtype="float32")
        if mix.ndim == 1:
            mix = np.stack([mix, mix], axis=-1)
        total_samples = mix.shape[0]
        chunk_len = 176400
        fade_len = 26460
        step = chunk_len - fade_len
        positions = list(range(0, max(1, total_samples - fade_len), step))
        if positions[-1] + chunk_len < total_samples:
            positions.append(max(0, total_samples - chunk_len))

        cfg = yaml.load(MODEL_YAML.read_text(), Loader=yaml.UnsafeLoader)
        mcfg = dict(cfg["model"])
        mcfg["flash_attn"] = False
        model = BSRoformer(**mcfg)
        sd = torch.load(MODEL_CKPT, map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()

        out_v = np.zeros((2, total_samples), dtype=np.float32)
        w_sum = np.zeros((1, total_samples), dtype=np.float32)
        win = make_crossfade_window(chunk_len, fade_len)[None, :]
        x_full = torch.from_numpy(mix.T)

        t0_all = time.time()
        print(f"[lab30] Running BS-RoFormer Dedicated Violin on {len(positions)} chunks...", flush=True)
        with torch.no_grad():
            for i, pos in enumerate(positions):
                t0 = time.time()
                seg = x_full[:, pos : pos + chunk_len]
                orig_len = seg.shape[1]
                if orig_len < chunk_len:
                    seg = torch.nn.functional.pad(seg, (0, chunk_len - orig_len), mode="constant")
                pred = model(seg.unsqueeze(0)).squeeze().numpy()
                if pred.ndim == 1:
                    pred = np.stack([pred, pred], axis=0)
                w_seg = win.copy()
                if i == 0:
                    w_seg[:, :fade_len] = 1.0
                if i == len(positions) - 1:
                    w_seg[:, orig_len - fade_len : orig_len] = 1.0
                out_v[:, pos : pos + orig_len] += pred[:, :orig_len] * w_seg[:, :orig_len]
                w_sum[:, pos : pos + orig_len] += w_seg[:, :orig_len]
                print(f"  chunk {i+1}/{len(positions)} done in {time.time()-t0:.1f}s", flush=True)

        violin = (out_v / np.maximum(w_sum, 1e-6)).T
        guitar = mix - violin
        sf.write(vln_wav, violin, sr)
        sf.write(gtr_wav, guitar, sr)

        # Measure separation quality vs old Demucs
        g_m = guitar.mean(axis=1)
        v_m = violin.mean(axis=1)
        corr_bs = float(np.corrcoef(g_m, v_m)[0, 1])

        old_g, _ = sf.read(OLD_DEMUCS_WAV, start=int(SEG_START * sr), frames=total_samples, dtype="float32")
        if old_g.ndim > 1:
            old_g = old_g.mean(axis=1)
        n_c = min(len(old_g), len(v_m))
        corr_old = float(np.corrcoef(old_g[:n_c], v_m[:n_c])[0, 1])
        print(f"[lab30] BS-RoFormer done in {time.time()-t0_all:.1f}s | corr(BS_gtr, vln)={corr_bs:.3f} vs corr(old_demucs_gtr, vln)={corr_old:.3f}", flush=True)


if __name__ == "__main__":
    main()
