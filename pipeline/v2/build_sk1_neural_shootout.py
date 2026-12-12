"""Run 4-way neural audio shootout on Skinner M28-M30 (66.293..73.166s):
  Mode 1: Old htdemucs_6s + Clean EQ + Rubberband R3 (baseline C)
  Mode 2: BS-RoFormer Dedicated Violin subtraction (mix - violin) + Rubberband R3
  Mode 3: BS-RoFormer -> JusperLee/Apollo Neural Music Restoration + Rubberband R3
  Mode 4: BS-RoFormer -> JusperLee/Apollo Neural Music Restoration + Bungee stretcher
Injects 50% and 25% Guitar + Mix tracks into sk1_neural_audio_shootout.html.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from bungee_python.bungee import Bungee

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
from bs_roformer import BSRoformer

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HTML_PATH = os.path.join(ART, "sk1_neural_audio_shootout.html")

T0 = 66.293
DUR = 6.873
SR = 44100


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def separate_bs_roformer_violin(mix_wav_path: str, out_gtr_wav: str, out_vln_wav: str):
    """Run local MVSep BS-RoFormer Dedicated Violin on a short clip with 1.5s context padding."""
    t0 = time.time()
    mix, sr = sf.read(mix_wav_path, dtype="float32")
    assert sr == SR
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=-1)
    total = mix.shape[0]
    chunk_len = 176400
    fade_len = 26460
    step = chunk_len - fade_len
    win = make_crossfade_window(chunk_len, fade_len)

    cfg = yaml.load(Path("/home/antigravity/models/sep/bs_violin.yaml").read_text(), Loader=yaml.UnsafeLoader)
    mcfg = dict(cfg["model"])
    mcfg["flash_attn"] = False
    model = BSRoformer(**mcfg)
    sd = torch.load("/home/antigravity/models/sep/bs_violin.ckpt", map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    positions = list(range(0, max(1, total - fade_len), step))
    if positions[-1] + chunk_len < total:
        positions.append(max(0, total - chunk_len))

    out_v = np.zeros((2, total), dtype=np.float32)
    w_sum = np.zeros((1, total), dtype=np.float32)
    torch.set_num_threads(4)
    with torch.inference_mode():
        for pos in positions:
            seg = mix[pos : pos + chunk_len].T  # (2, L)
            L = seg.shape[1]
            if L < chunk_len:
                seg = np.pad(seg, ((0, 0), (0, chunk_len - L)), mode="reflect")
            x = torch.from_numpy(seg).unsqueeze(0)
            y = model(x).numpy().reshape(2, -1)[:, :L]
            w = win[:L][None, :]
            out_v[:, pos : pos + L] += y * w
            w_sum[:, pos : pos + L] += w

    vln = (out_v / np.maximum(w_sum, 1e-6)).T  # (N, 2)
    gtr = mix - vln
    sf.write(out_vln_wav, vln.mean(axis=1), sr, subtype="FLOAT")
    sf.write(out_gtr_wav, gtr.mean(axis=1), sr, subtype="FLOAT")
    print(f"[BS-RoFormer] separated {total/sr:.2f}s in {time.time()-t0:.1f}s (gtr_rms={np.sqrt(np.mean(gtr**2)):.4f}, vln_rms={np.sqrt(np.mean(vln**2)):.4f})", flush=True)


def run_apollo(in_wav: str, out_wav: str):
    """Run JusperLee/Apollo neural music restoration on CPU (44.1kHz)."""
    t0 = time.time()
    subprocess.run([
        sys.executable, "/tmp/Apollo/inference.py",
        "--in_wav", in_wav,
        "--out_wav", out_wav,
        "--checkpoint", "/tmp/Apollo/pytorch_model.bin",
        "--device", "cpu",
        "--chunk-seconds", "5.0",
        "--overlap-seconds", "1.0",
    ], check=True)
    y, sr = sf.read(out_wav, dtype="float32")
    print(f"[Apollo] restored {in_wav} -> {out_wav} in {time.time()-t0:.1f}s (sr={sr}, rms={np.sqrt(np.mean(y**2)):.4f})", flush=True)


def normalize_wav(in_wav: str, out_wav: str, extra_af: str = ""):
    af = (extra_af + "," if extra_af else "") + "loudnorm=I=-16:TP=-1.5:LRA=11"
    run(["ffmpeg", "-y", "-v", "error", "-i", in_wav, "-ac", "1", "-ar", str(SR), "-af", af, out_wav])


def trim_with_fade(in_wav: str, out_wav: str, pad_s: float, dur_s: float):
    fade_out_t = dur_s - 0.015
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{pad_s:.3f}", "-t", f"{dur_s:.3f}", "-i", in_wav,
        "-ac", "1", "-ar", str(SR),
        "-af", f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_t:.3f}:d=0.015",
        out_wav,
    ])


def stretch_r3(in_wav: str, out_wav: str, ratio: float):
    run(["rubberband-r3", "-q", "-t", f"{ratio:.4f}", in_wav, out_wav])


def stretch_bungee(in_wav: str, out_wav: str, speed: float):
    y, sr = sf.read(in_wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y_in = np.ascontiguousarray(y[:, None], dtype=np.float32)  # (N, 1)
    bg = Bungee(sr, 1, speed=float(speed), pitch=1.0)
    bg.preroll()
    y_out = bg.process(y_in)
    if y_out.ndim > 1:
        y_out = y_out[:, 0]
    target_n = int(round(len(y) / speed))
    y_trim = y_out[:target_n]
    if len(y_trim) < target_n:
        y_trim = np.pad(y_trim, (0, target_n - len(y_trim)))
    y_trim = np.clip(y_trim, -0.99, 0.99).astype(np.float32)
    sf.write(out_wav, y_trim, sr, subtype="FLOAT")


def encode_b64_mp3(in_wav: str, out_mp3: str, bitrate: str):
    run(["ffmpeg", "-y", "-v", "error", "-i", in_wav, "-ac", "1", "-ar", str(SR), "-b:a", bitrate, out_mp3])
    raw = open(out_mp3, "rb").read()
    return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii"), len(raw)


def spectral_summary(label: str, wav_path: str):
    import librosa
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    S = np.abs(librosa.stft(y, n_fft=4096)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    tot = S.sum() + 1e-12
    b1 = 100 * S[(freqs >= 70) & (freqs < 220)].sum() / tot
    b2 = 100 * S[(freqs >= 220) & (freqs < 800)].sum() / tot
    b3 = 100 * S[(freqs >= 800) & (freqs < 3000)].sum() / tot
    b4 = 100 * S[(freqs >= 3000) & (freqs < 8000)].sum() / tot
    print(f"  [SPEC {label:22s}] rms={np.sqrt(np.mean(y**2)):.4f} | 70-220:{b1:4.1f}% 220-800:{b2:4.1f}% 800-3k:{b3:4.1f}% 3k-8k:{b4:4.1f}%", flush=True)


def main():
    tracks = {}
    sizes = {}
    pad_s = 1.5
    cache_dir = "/tmp/sk1_neural_cache"
    os.makedirs(cache_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sk1_neural_") as tmp:
        # 1. Slice padded mix & old htdemucs guitar so neural models have clean edge context
        mix_pad = os.path.join(cache_dir, "mix_pad.wav")
        old_gtr_pad = os.path.join(cache_dir, "old_gtr_pad.wav")
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{T0 - pad_s:.3f}", "-t", f"{DUR + 2*pad_s:.3f}", "-i", os.path.join(REPO, "media/margaret1_mix.mp3"), "-ac", "2", "-ar", str(SR), mix_pad])
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{T0 - pad_s:.3f}", "-t", f"{DUR + 2*pad_s:.3f}", "-i", os.path.join(REPO, "media/margaret1_guitar.mp3"), "-ac", "1", "-ar", str(SR), old_gtr_pad])

        # 2. Separate mix with BS-RoFormer Dedicated Violin -> bs_gtr_pad & bs_vln_pad (cached)
        bs_gtr_pad = os.path.join(cache_dir, "bs_gtr_pad.wav")
        bs_vln_pad = os.path.join(cache_dir, "bs_vln_pad.wav")
        if not os.path.exists(bs_gtr_pad):
            separate_bs_roformer_violin(mix_pad, bs_gtr_pad, bs_vln_pad)
        else:
            print("[BS-RoFormer] using cached", bs_gtr_pad, flush=True)

        # 3. Trim to exact M28..M30 window [T0..T0+DUR]
        mix_raw = os.path.join(cache_dir, "mix_raw.wav")
        old_gtr_raw = os.path.join(cache_dir, "old_gtr_raw.wav")
        bs_gtr_raw = os.path.join(cache_dir, "bs_gtr_raw.wav")
        trim_with_fade(mix_pad, mix_raw, pad_s, DUR)
        trim_with_fade(old_gtr_pad, old_gtr_raw, pad_s, DUR)
        trim_with_fade(bs_gtr_pad, bs_gtr_raw, pad_s, DUR)

        # 4. Run Apollo Neural Music Restoration on BS-RoFormer guitar AND on raw VHS mix (cached)
        apollo_gtr_raw = os.path.join(cache_dir, "apollo_gtr_raw.wav")
        apollo_mix_raw = os.path.join(cache_dir, "apollo_mix_raw.wav")
        if not os.path.exists(apollo_gtr_raw):
            run_apollo(bs_gtr_raw, apollo_gtr_raw)
        if not os.path.exists(apollo_mix_raw):
            run_apollo(mix_raw, apollo_mix_raw)

        # 5. Build loudness-matched 1.0x masters for Modes 1..3 (Mode 4 shares Mode 3's master!)
        masters = {}
        # Mode 1: Old Demucs / VHS Mix + Clean EQ (our previous C)
        m1_g = os.path.join(tmp, "m1_guitar.wav")
        m1_m = os.path.join(tmp, "m1_mix.wav")
        normalize_wav(old_gtr_raw, m1_g, "highpass=f=75:poles=2,lowpass=f=5500:poles=2,afftdn=nf=-28:nr=8:tn=1,equalizer=f=240:t=q:w=1.0:g=-2.0,equalizer=f=1500:t=q:w=1.1:g=4.0")
        normalize_wav(mix_raw, m1_m, "highpass=f=75:poles=2,lowpass=f=6500:poles=2,afftdn=nf=-30:nr=6:tn=1,equalizer=f=1600:t=q:w=1.2:g=1.5")

        # Mode 2: BS-RoFormer Guitar (just 75Hz HP + loudness match, no aggressive EQ) / raw Mix leveled
        m2_g = os.path.join(tmp, "m2_guitar.wav")
        m2_m = os.path.join(tmp, "m2_mix.wav")
        normalize_wav(bs_gtr_raw, m2_g, "highpass=f=75:poles=2")
        normalize_wav(mix_raw, m2_m, "highpass=f=75:poles=2")

        # Mode 3 & 4: Apollo Neural Restored (gentle 75Hz HP + loudness match)
        m3_g = os.path.join(tmp, "m3_guitar.wav")
        m3_m = os.path.join(tmp, "m3_mix.wav")
        normalize_wav(apollo_gtr_raw, m3_g, "highpass=f=75:poles=2")
        normalize_wav(apollo_mix_raw, m3_m, "highpass=f=75:poles=2")

        print("\n=== SPECTRAL COMPARISON (before stretching) ===")
        spectral_summary("Old Demucs + EQ (1)", m1_g)
        spectral_summary("BS-RoFormer (2)", m2_g)
        spectral_summary("Apollo+BS-RoF (3/4)", m3_g)
        spectral_summary("Raw Mix (2)", m2_m)
        spectral_summary("Apollo Mix (3/4)", m3_m)

        masters = {
            ("guitar", "1"): m1_g, ("mix", "1"): m1_m,
            ("guitar", "2"): m2_g, ("mix", "2"): m2_m,
            ("guitar", "3"): m3_g, ("mix", "3"): m3_m,
            ("guitar", "4"): m3_g, ("mix", "4"): m3_m,
        }

        # 6. Stretch all modes at 50% and 25% (R3 for 1/2/3, Bungee for 4)
        for stem in ("guitar", "mix"):
            for mode in ("1", "2", "3", "4"):
                in_w = masters[(stem, mode)]
                for spd_lbl, spd_f, ratio, br in [("50", 0.5, 2.0, "72k"), ("25", 0.25, 4.0, "56k")]:
                    out_w = os.path.join(tmp, f"{stem}_m{mode}_{spd_lbl}.wav")
                    if mode == "4":
                        stretch_bungee(in_w, out_w, spd_f)
                    else:
                        stretch_r3(in_w, out_w, ratio)
                    key = f"{stem}_m{mode}_{spd_lbl}"
                    b64, sz = encode_b64_mp3(out_w, os.path.join(tmp, f"{key}.mp3"), bitrate=br)
                    tracks[key] = b64
                    sizes[key] = sz

    payload = {"origDur": DUR, "t0": T0, "tracks": tracks}
    html = open(HTML_PATH, "r", encoding="utf-8").read()
    marker = "/*__AUDIO_DATA_JSON__*/ {}"
    assert marker in html, "Placeholder marker not found!"
    html = html.replace(marker, json.dumps(payload, separators=(",", ":")), 1)
    open(HTML_PATH, "w", encoding="utf-8").write(html)
    print(f"\nInjected 16 neural shootout tracks into {HTML_PATH} ({os.path.getsize(HTML_PATH)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
