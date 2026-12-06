#!/usr/bin/env python3
"""
Step 8: Replace htdemucs_6s with MVSep BS-RoFormer Dedicated Violin on Django's
Alabamy Bound (full 2:53 track), then re-run Guitab E25 + ChordNet transcription
and rebuild the unified 4-recording HTML artifact.
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
from bs_roformer import BSRoformer


BASE = Path("/home/antigravity/audio4")
MIX_WAV = BASE / "media/segment.wav"
OUT_DIR = BASE / "media/stems/bs_roformer_violin"
BACKUP_DIR = BASE / "media/stems/demucs_backup"
GTR_WAV = BASE / "media/stems/guitar_isolated.wav"
VLN_WAV = BASE / "media/stems/violin_other.wav"

MODEL_CKPT = Path("/home/antigravity/models/sep/bs_violin.ckpt")
MODEL_YAML = Path("/home/antigravity/models/sep/bs_violin.yaml")

ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce"
)


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    """Flat-top window with smooth half-cosine fades at both ends."""
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def stem_metrics(mix: np.ndarray, g: np.ndarray, v: np.ndarray, sr: int) -> str:
    mm = mix.mean(axis=1) if mix.ndim > 1 else mix
    gm = g.mean(axis=1) if g.ndim > 1 else g
    vm = v.mean(axis=1) if v.ndim > 1 else v
    corr_gv = float(np.corrcoef(gm, vm)[0, 1])
    corr_gm = float(np.corrcoef(gm, mm)[0, 1])
    corr_vm = float(np.corrcoef(vm, mm)[0, 1])
    g_rms = float(np.sqrt(np.mean(gm**2)))
    v_rms = float(np.sqrt(np.mean(vm**2)))

    sp_v = np.abs(np.fft.rfft(vm[: min(len(vm), sr * 60)]))
    fr = np.fft.rfftfreq(min(len(vm), sr * 60), 1 / sr)
    v_lo = float(np.sqrt(np.mean(sp_v[(fr >= 70) & (fr < 300)] ** 2)))
    v_hi = float(np.sqrt(np.mean(sp_v[(fr >= 300) & (fr < 4500)] ** 2)))
    v_lo_pct = v_lo / (v_lo + v_hi + 1e-9) * 100.0
    return (
        f"G_rms={g_rms:.4f} (r_mix={corr_gm:.2f}) | "
        f"V_rms={v_rms:.4f} (r_mix={corr_vm:.2f}, low_bleed={v_lo_pct:.1f}%) | "
        f"corr(G,V)={corr_gv:.3f}"
    )


def run_separation(max_chunks: int | None = None) -> tuple[np.ndarray, np.ndarray, int] | None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mix, sr = sf.read(MIX_WAV, dtype="float32")
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=-1)
    assert sr == 44100, f"Expected 44100 Hz, got {sr}"

    total_samples = mix.shape[0]
    chunk_len = 176400  # 4.0 s
    fade_len = 26460    # 0.6 s overlap crossfade
    step = chunk_len - fade_len  # 3.4 s stride

    positions = list(range(0, max(1, total_samples - fade_len), step))
    if positions[-1] + chunk_len < total_samples:
        positions.append(max(0, total_samples - chunk_len))

    ckpt_file = OUT_DIR / "progress.npz"
    out_v = np.zeros((2, total_samples), dtype=np.float32)
    w_sum = np.zeros((1, total_samples), dtype=np.float32)
    start_idx = 0

    if ckpt_file.exists():
        saved = np.load(ckpt_file)
        if int(saved["total_samples"]) == total_samples and int(saved["num_chunks"]) == len(positions):
            out_v = saved["out_v"]
            w_sum = saved["w_sum"]
            start_idx = int(saved["next_idx"])
            print(f"[bs_violin] Resuming from chunk {start_idx}/{len(positions)}", flush=True)

    end_idx = len(positions) if max_chunks is None else min(len(positions), start_idx + max_chunks)

    cfg = yaml.load(MODEL_YAML.read_text(), Loader=yaml.UnsafeLoader)
    mcfg = dict(cfg["model"])
    mcfg["flash_attn"] = False
    model = BSRoformer(**mcfg)
    sd = torch.load(MODEL_CKPT, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    win = make_crossfade_window(chunk_len, fade_len)[None, :]  # (1, chunk_len)
    x_full = torch.from_numpy(mix.T)  # (2, T)

    t_start = time.time()
    done_this_run = 0
    print(f"[bs_violin] Running chunks {start_idx+1}..{end_idx} of {len(positions)} ({total_samples/sr:.1f}s total)...", flush=True)

    with torch.no_grad():
        for i in range(start_idx, end_idx):
            pos = positions[i]
            t0 = time.time()
            seg = x_full[:, pos : pos + chunk_len]
            orig_len = seg.shape[1]
            if orig_len < chunk_len:
                seg = torch.nn.functional.pad(seg, (0, chunk_len - orig_len), mode="reflect")
            pred = model(seg.unsqueeze(0)).squeeze().numpy()  # (2, chunk_len)
            if pred.ndim == 1:
                pred = np.stack([pred, pred], axis=0)

            w_seg = win.copy()
            if i == 0:
                w_seg[:, :fade_len] = 1.0
            if pos + orig_len >= total_samples:
                w_seg[:, max(0, orig_len - fade_len) : orig_len] = 1.0

            out_v[:, pos : pos + orig_len] += pred[:, :orig_len] * w_seg[:, :orig_len]
            w_sum[:, pos : pos + orig_len] += w_seg[:, :orig_len]

            done_this_run += 1
            dt = time.time() - t0
            avg = (time.time() - t_start) / done_this_run
            rem = (len(positions) - (i + 1)) * avg
            print(
                f"  chunk {i+1:2d}/{len(positions)} ({pos/sr:5.1f}s–{(pos+orig_len)/sr:5.1f}s) "
                f"in {dt:.1f}s | ETA {rem/60:.1f} min",
                flush=True,
            )

            if (i + 1) % 5 == 0 or (i + 1) == end_idx:
                np.savez(
                    ckpt_file,
                    out_v=out_v,
                    w_sum=w_sum,
                    next_idx=i + 1,
                    total_samples=total_samples,
                    num_chunks=len(positions),
                )

    if end_idx < len(positions):
        print(f"[bs_violin] Leg complete ({end_idx}/{len(positions)} saved). Ready to resume.", flush=True)
        return None

    violin = (out_v / np.maximum(w_sum, 1e-6)).T
    guitar = mix - violin

    # Normalize gently only if clipping
    peak = max(float(np.max(np.abs(violin))), float(np.max(np.abs(guitar))), 1e-6)
    if peak > 0.99:
        scale = 0.98 / peak
        violin *= scale
        guitar *= scale

    sf.write(OUT_DIR / "violin.wav", violin, sr, subtype="PCM_16")
    sf.write(OUT_DIR / "guitar.wav", guitar, sr, subtype="PCM_16")
    if ckpt_file.exists():
        ckpt_file.unlink()
    return guitar, violin, sr


def main():
    max_chunks = None
    if "--max-chunks" in sys.argv:
        idx = sys.argv.index("--max-chunks")
        max_chunks = int(sys.argv[idx + 1])

    mix, sr = sf.read(MIX_WAV, dtype="float32")
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=-1)

    # Backup original Demucs stems once
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if GTR_WAV.exists() and not (BACKUP_DIR / "guitar_isolated.wav").exists():
        shutil.copy2(GTR_WAV, BACKUP_DIR / "guitar_isolated.wav")
    if VLN_WAV.exists() and not (BACKUP_DIR / "violin_other.wav").exists():
        shutil.copy2(VLN_WAV, BACKUP_DIR / "violin_other.wav")

    old_g, _ = sf.read(BACKUP_DIR / "guitar_isolated.wav", dtype="float32")
    old_v, _ = sf.read(BACKUP_DIR / "violin_other.wav", dtype="float32")
    print("[BEFORE htdemucs_6s]  ", stem_metrics(mix, old_g, old_v, sr), flush=True)

    res = run_separation(max_chunks=max_chunks)
    if res is None:
        return
    guitar, violin, sr = res
    print("[AFTER  BS-RoFormer]  ", stem_metrics(mix, guitar, violin, sr), flush=True)

    # Install new stems for transcription + unified artifact builder
    shutil.copy2(OUT_DIR / "guitar.wav", GTR_WAV)
    shutil.copy2(OUT_DIR / "violin.wav", VLN_WAV)
    print("[bs_violin] Installed clean BS-RoFormer stems into audio4/media/stems/", flush=True)

    # Re-run Guitab E25 + ChordNet transcription on the clean guitar stem
    print("[bs_violin] Re-transcribing Django with Guitab E25 + ChordNet...", flush=True)
    subprocess.run(["python3", "/home/antigravity/pipeline/07_audio_only_transcribe.py"], check=True)

    # Remove separate standalone Django HTML so we keep ONE unified artifact
    for stray in [
        Path("/home/antigravity/django_alabamy_bound_standalone.html"),
        ARTIFACT_DIR / "django_alabamy_bound_transcriber.html",
    ]:
        if stray.exists():
            stray.unlink()

    # Rebuild unified 4-recording HTML artifact
    print("[bs_violin] Rebuilding unified 4-recording artifact...", flush=True)
    subprocess.run(["python3", "/home/antigravity/pipeline/build_standalone_artifact.py"], check=True)
    print("[bs_violin] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
