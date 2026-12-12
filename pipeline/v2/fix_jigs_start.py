"""Restore the missing first 36.0s (15:38.0 -> 16:14.0) of Three-Jig Set (margaret_robertson_jigs):
  1. Re-extract media/margaret_jigs_video.mp4 from full_with_audio.mp4 [938.0..1056.0s] (118.0s)
  2. Run BS-RoFormer Dedicated Violin on [938.0..976.0s] (38.0s, 2.0s overlap into existing 82.0s)
  3. Run JusperLee/Apollo on the 38.0s prefix for guitar, mix, violin (resumable per-chunk)
  4. Sample-exact 1.0s cosine crossfade splice into existing 82.0s Apollo WAVs -> full 118.0s
  5. 2-pass linear -16 LUFS loudnorm + Bungee (75%, 50%, 25%) -> 12 MP3s (?v=3)
  6. Update ONLY margaret_robertson_jigs in data/recordings.js (+36s shift on hdClips, boardTracks.p,
     boardTracks.hand; re-tracked boardTracks.wide; clean beat-tracked measures across 118.0s)
"""
import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from bungee_python.bungee import Bungee

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
sys.path.insert(0, "/tmp/Apollo")

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MEDIA_DIR = os.path.join(REPO, "media")
FULL_VID = "/home/antigravity/media/full_with_audio.mp4"
OLD_APOLLO_DIR = "/tmp/voicing_audio_v2/margaret_jigs"
WORK = "/tmp/jigs_prefix_fix"
SR = 44100

T_START = 938.0
T_OLD_START = 974.0
T_END = 1056.0
DELTA = T_OLD_START - T_START  # 36.0s
DUR_NEW = T_END - T_START      # 118.0s
PREFIX_OVERLAP = 2.0           # extract 938..976s (38.0s)
PREFIX_DUR = DELTA + PREFIX_OVERLAP  # 38.0s

STEMS = ("guitar", "mix", "violin")
SLOW_SPECS = [
    ("75", "0.75", 0.75, "64k"),
    ("50", "0.5", 0.5, "64k"),
    ("25", "0.25", 0.25, "48k"),
]
CACHE_VER = "3"


def run_cmd(cmd, capture=False):
    if capture:
        return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def atomic_write_wav(path: str, data: np.ndarray, sr: int = SR):
    tmp = path + ".tmp.wav"
    sf.write(tmp, data, sr, subtype="FLOAT")
    os.replace(tmp, path)


def atomic_write_npy(path: str, arr: np.ndarray):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def ensure_video_and_prefix_audio():
    os.makedirs(WORK, exist_ok=True)
    vid_out = os.path.join(MEDIA_DIR, "margaret_jigs_video.mp4")
    vid_ok = os.path.join(WORK, "video_118s.ok")
    if not os.path.exists(vid_ok):
        print(f"[Video] Extracting {T_START}..{T_END}s ({DUR_NEW}s) -> {vid_out}", flush=True)
        tmp_v = vid_out + ".tmp.mp4"
        run_cmd([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{T_START:.3f}", "-i", FULL_VID, "-t", f"{DUR_NEW:.3f}",
            "-an", "-r", "25", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "22", "-preset", "fast", "-movflags", "+faststart",
            tmp_v,
        ])
        d = float(run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", tmp_v], capture=True).stdout.strip())
        assert abs(d - DUR_NEW) < 0.2, f"Bad video duration {d}"
        os.replace(tmp_v, vid_out)
        Path(vid_ok).write_text(f"{d:.3f}\n")
        print(f"[Video] DONE: {vid_out} ({d:.3f}s, {os.path.getsize(vid_out)/1024/1024:.2f} MB)", flush=True)

    # Extract 38.0s prefix stereo & mono WAVs [938.0..976.0s]
    st_wav = os.path.join(WORK, "prefix_mix_stereo.wav")
    mo_wav = os.path.join(WORK, "src_mix.wav")
    if not os.path.exists(st_wav):
        tmp = st_wav + ".tmp.wav"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-ss", f"{T_START:.3f}", "-i", FULL_VID, "-t", f"{PREFIX_DUR:.3f}", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", tmp])
        os.replace(tmp, st_wav)
    if not os.path.exists(mo_wav):
        y, sr = sf.read(st_wav, dtype="float32")
        atomic_write_wav(mo_wav, y.mean(axis=1).astype(np.float32), sr)


def run_bs_prefix(deadline: float, threads: int = 2) -> bool:
    src_gtr = os.path.join(WORK, "src_guitar.wav")
    src_vln = os.path.join(WORK, "src_violin.wav")
    if os.path.exists(src_gtr) and os.path.exists(src_vln):
        return True

    from bs_roformer import BSRoformer

    mix, sr = sf.read(os.path.join(WORK, "prefix_mix_stereo.wav"), dtype="float32")
    assert sr == SR
    total = mix.shape[0]
    chunk_len = 176400
    fade_len = 26460
    step = chunk_len - fade_len
    win = make_crossfade_window(chunk_len, fade_len)
    positions = list(range(0, max(1, total - fade_len), step))
    if positions[-1] + chunk_len < total:
        positions.append(max(0, total - chunk_len))

    cdir = os.path.join(WORK, "bs_chunks")
    os.makedirs(cdir, exist_ok=True)
    missing = [i for i in range(len(positions)) if not os.path.exists(os.path.join(cdir, f"c_{i:04d}.npy"))]
    if missing:
        if time.time() >= deadline:
            return False
        print(f"[BS-RoFormer jigs_prefix] {len(missing)}/{len(positions)} chunks ({total/sr:.1f}s, th={threads})", flush=True)
        cfg = yaml.load(Path("/home/antigravity/models/sep/bs_violin.yaml").read_text(), Loader=yaml.UnsafeLoader)
        mcfg = dict(cfg["model"])
        mcfg["flash_attn"] = False
        model = BSRoformer(**mcfg)
        sd = torch.load("/home/antigravity/models/sep/bs_violin.ckpt", map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        torch.set_num_threads(threads)

        t0 = time.time()
        with torch.inference_mode():
            for done_i, idx in enumerate(missing, 1):
                if done_i > 1 and time.time() >= deadline:
                    print(f"  [BS-RoFormer] deadline reached; {len(missing)-(done_i-1)} left.", flush=True)
                    return False
                pos = positions[idx]
                seg = mix[pos : pos + chunk_len].T
                L = seg.shape[1]
                if L < chunk_len:
                    seg = np.pad(seg, ((0, 0), (0, chunk_len - L)), mode="reflect")
                x = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0)
                y = model(x).numpy().reshape(2, -1)[:, :L].astype(np.float32)
                atomic_write_npy(os.path.join(cdir, f"c_{idx:04d}.npy"), y)
                if done_i == 1 or done_i % 3 == 0 or done_i == len(missing):
                    el = time.time() - t0
                    print(f"  [BS-RoFormer] +{done_i}/{len(missing)} el={el:.0f}s", flush=True)

    out_v = np.zeros((2, total), dtype=np.float32)
    w_sum = np.zeros((1, total), dtype=np.float32)
    for idx, pos in enumerate(positions):
        y = np.load(os.path.join(cdir, f"c_{idx:04d}.npy"))
        L = y.shape[1]
        w = win[:L][None, :]
        out_v[:, pos : pos + L] += y * w
        w_sum[:, pos : pos + L] += w

    vln = (out_v / np.maximum(w_sum, 1e-6)).T
    gtr = mix - vln
    atomic_write_wav(src_vln, vln.mean(axis=1).astype(np.float32), SR)
    atomic_write_wav(src_gtr, gtr.mean(axis=1).astype(np.float32), SR)
    shutil.rmtree(cdir, ignore_errors=True)
    print(f"[BS-RoFormer jigs_prefix] DONE", flush=True)
    return True


_APOLLO_MODEL = None


def _get_apollo(threads: int):
    global _APOLLO_MODEL
    if _APOLLO_MODEL is None:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        torch.set_num_threads(threads)
        import look2hear.models
        _APOLLO_MODEL = look2hear.models.BaseModel.from_pretrain(
            "/tmp/Apollo/pytorch_model.bin", sr=SR, win=20, feature_dim=256, layer=6
        ).to("cpu").eval()
    return _APOLLO_MODEL


def run_apollo_prefix_stem(args_tuple):
    stem, threads, deadline = args_tuple
    from inference import chunk_starts, crossfade_weights, resolve_chunking

    out_wav = os.path.join(WORK, f"apollo_prefix_{stem}.wav")
    if os.path.exists(out_wav):
        return "DONE"
    src_wav = os.path.join(WORK, f"src_{stem}.wav")
    y_np, sr = sf.read(src_wav, dtype="float32")
    assert sr == SR
    audio = torch.from_numpy(np.ascontiguousarray(y_np[None, None, :]))
    total_samples = audio.shape[-1]

    chunk_samples, overlap_samples, chunk_pad_samples = resolve_chunking(8.0, 0.4, 0.6)
    starts = chunk_starts(total_samples, chunk_samples, overlap_samples)
    padded_chunk_samples = chunk_samples + 2 * chunk_pad_samples

    cdir = os.path.join(WORK, f"apollo_{stem}_chunks")
    os.makedirs(cdir, exist_ok=True)
    missing = [i for i in range(len(starts)) if not os.path.exists(os.path.join(cdir, f"c_{i:04d}.npy"))]
    if missing:
        if time.time() >= deadline:
            return "MORE_WORK"
        model = _get_apollo(threads)
        t0 = time.time()
        print(f"[Apollo jigs_prefix/{stem}] {len(missing)}/{len(starts)} chunks (th={threads})", flush=True)
        with torch.inference_mode():
            for done_i, idx in enumerate(missing, 1):
                if time.time() >= deadline:
                    print(f"  [Apollo {stem}] deadline reached; {len(missing)-(done_i-1)} left.", flush=True)
                    return "MORE_WORK"
                start = starts[idx]
                end = min(start + chunk_samples, total_samples)
                valid_samples = end - start
                padded_start = max(0, start - chunk_pad_samples)
                if chunk_pad_samples and end == total_samples:
                    padded_start = max(0, total_samples - padded_chunk_samples)
                chunk = audio[..., padded_start : padded_start + padded_chunk_samples]
                if chunk.shape[-1] < padded_chunk_samples:
                    chunk = F.pad(chunk, (0, padded_chunk_samples - chunk.shape[-1]))
                out_c = model(chunk).detach().cpu()
                valid_start = start - padded_start
                valid_out = out_c[0, 0, valid_start : valid_start + valid_samples].numpy().astype(np.float32)
                atomic_write_npy(os.path.join(cdir, f"c_{idx:04d}.npy"), valid_out)
                print(f"  [Apollo {stem}] +{done_i}/{len(missing)} ({len(starts)-len(missing)+done_i}/{len(starts)}) el={time.time()-t0:.0f}s", flush=True)

    output_sum = torch.zeros((1, 1, total_samples), dtype=torch.float32)
    weight_sum = torch.zeros((1, 1, total_samples), dtype=torch.float32)
    for idx, start in enumerate(starts):
        valid_out = torch.from_numpy(np.load(os.path.join(cdir, f"c_{idx:04d}.npy"))).view(1, 1, -1)
        valid_samples = valid_out.shape[-1]
        end = start + valid_samples
        weights = crossfade_weights(valid_samples, overlap_samples, fade_in=idx > 0, fade_out=idx < len(starts) - 1, dtype=torch.float32)
        output_sum[..., start:end] += valid_out * weights
        weight_sum[..., start:end] += weights

    restored = (output_sum / weight_sum)[0, 0].numpy().astype(np.float32)
    atomic_write_wav(out_wav, restored, SR)
    shutil.rmtree(cdir, ignore_errors=True)
    print(f"[Apollo jigs_prefix/{stem}] DONE (rms={np.sqrt(np.mean(restored**2)):.4f})", flush=True)
    return "DONE"


def splice_master_bungee_all():
    n_delta = int(round(DELTA * SR))  # 1,587,600 samples = 36.0s
    n_fade = int(round(1.0 * SR))     # 1.0s raised-cosine crossfade across 36.0..37.0s
    t_ramp = np.linspace(0.0, np.pi, n_fade, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t_ramp))
    fade_out = 1.0 - fade_in

    for stem in STEMS:
        y_pre, sr1 = sf.read(os.path.join(WORK, f"apollo_prefix_{stem}.wav"), dtype="float32")
        y_old, sr2 = sf.read(os.path.join(OLD_APOLLO_DIR, f"apollo_{stem}.wav"), dtype="float32")
        assert sr1 == SR and sr2 == SR
        if y_pre.ndim > 1: y_pre = y_pre.mean(axis=1)
        if y_old.ndim > 1: y_old = y_old.mean(axis=1)

        # Verify exact sample alignment in the overlap region [36.0..37.5s] vs [0.0..1.5s]
        ov_pre = y_pre[n_delta : n_delta + int(1.5 * SR)]
        ov_old = y_old[: len(ov_pre)]
        # Small lag check within +-1000 samples just in case LAME decoder delay existed in old MP3
        max_lag = 2000
        a = ov_pre - ov_pre.mean()
        b = ov_old - ov_old.mean()
        lags = range(-max_lag, max_lag + 1)
        # Fast FFT cross-correlation
        nfft = 1 << (len(a) + len(b) - 1).bit_length()
        cc = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
        # Positive lag means b shifted right matches a -> old starts later by lag
        best_pos = int(np.argmax(cc[:max_lag + 1]))
        best_neg = int(np.argmax(cc[-max_lag:])) - max_lag
        lag = best_pos if cc[best_pos] >= cc[best_neg] else best_neg
        print(f"[Splice {stem}] overlap best lag={lag} samples ({lag/SR*1000:+.2f} ms)", flush=True)

        # Assemble exact 118.0s waveform (5,203,800 samples)
        n_total = int(round(DUR_NEW * SR))
        out = np.zeros(n_total, dtype=np.float32)
        # Place y_pre at [0..n_delta+n_fade]
        out[: n_delta + n_fade] = y_pre[: n_delta + n_fade]
        # Place y_old aligned by lag starting at n_delta + lag
        old_start_in_out = n_delta + lag
        # Crossfade across [max(old_start_in_out, n_delta) .. max(old_start_in_out, n_delta) + n_fade]
        cf0 = max(n_delta, old_start_in_out)
        cf1 = cf0 + n_fade
        old_cf0 = cf0 - old_start_in_out
        out[cf0:cf1] = y_pre[cf0:cf1] * fade_out + y_old[old_cf0 : old_cf0 + n_fade] * fade_in
        rem_out = n_total - cf1
        rem_old = len(y_old) - (old_cf0 + n_fade)
        copy_n = min(rem_out, rem_old)
        out[cf1 : cf1 + copy_n] = y_old[old_cf0 + n_fade : old_cf0 + n_fade + copy_n]

        spliced_wav = os.path.join(WORK, f"apollo_full118_{stem}.wav")
        atomic_write_wav(spliced_wav, out, SR)

        # 2-pass linear loudnorm + 75 Hz highpass
        p1 = run_cmd([
            "ffmpeg", "-y", "-i", spliced_wav,
            "-af", "highpass=f=75:poles=2,loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ], capture=True)
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.S)
        if m:
            st = json.loads(m.group(0))
            af2 = (
                f"highpass=f=75:poles=2,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11:linear=true:"
                f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
                f"offset={st['target_offset']}"
            )
        else:
            af2 = "highpass=f=75:poles=2,loudnorm=I=-16:TP=-1.5:LRA=11"
        master_wav = os.path.join(WORK, f"master_full118_{stem}.wav")
        tmp_w = master_wav + ".tmp.wav"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", spliced_wav, "-ac", "1", "-ar", str(SR), "-af", af2, "-c:a", "pcm_f32le", tmp_w])
        os.replace(tmp_w, master_wav)

        y_m, _ = sf.read(master_wav, dtype="float32")
        y_m = np.clip(y_m, -0.99, 0.99).astype(np.float32)

        # Encode 100% MP3
        mp3_100 = os.path.join(MEDIA_DIR, f"margaret_jigs_{stem}.mp3")
        tmp_100 = mp3_100 + ".tmp.mp3"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", master_wav, "-ac", "1", "-ar", str(SR), "-b:a", "96k", tmp_100])
        os.replace(tmp_100, mp3_100)

        # Bungee 75%, 50%, 25%
        y_in = np.ascontiguousarray(y_m[:, None], dtype=np.float32)
        for lbl, _rk, spd, br in SLOW_SPECS:
            out_mp3 = os.path.join(MEDIA_DIR, f"margaret_jigs_{stem}_{lbl}.mp3")
            bg = Bungee(SR, 1, speed=float(spd), pitch=1.0)
            bg.preroll()
            y_out = bg.process(y_in)
            if y_out.ndim > 1: y_out = y_out[:, 0]
            target_n = int(round(len(y_m) / spd))
            y_out = y_out[:target_n] if len(y_out) >= target_n else np.pad(y_out, (0, target_n - len(y_out)))
            y_out = np.clip(y_out, -0.99, 0.99).astype(np.float32)
            tmp_bw = os.path.join(WORK, f"bungee_{stem}_{lbl}.tmp.wav")
            sf.write(tmp_bw, y_out, SR, subtype="FLOAT")
            tmp_mp3 = out_mp3 + ".tmp.mp3"
            run_cmd(["ffmpeg", "-y", "-v", "error", "-i", tmp_bw, "-ac", "1", "-ar", str(SR), "-b:a", br, tmp_mp3])
            os.replace(tmp_mp3, out_mp3)
            os.remove(tmp_bw)
            p_dur = float(run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out_mp3], capture=True).stdout.strip())
            assert abs(p_dur - DUR_NEW / spd) < 0.25, f"Bad dur {out_mp3}: {p_dur} vs {DUR_NEW/spd}"
        print(f"[Master+Bungee full118] margaret_jigs/{stem} DONE (rms={np.sqrt(np.mean(y_m**2)):.4f})", flush=True)


def track_wide_118s(vid_path: str, p_arr: list, bt_fps: float) -> list:
    cap_t = cv2.VideoCapture(vid_path)
    # t=66s in new 118s video corresponds to old t=30s (clean standard wide two-shot!)
    cap_t.set(cv2.CAP_PROP_POS_MSEC, 66000)
    ok, fr_t = cap_t.read()
    assert ok
    tmpl_gray = cv2.cvtColor(fr_t[165:265, 335:505], cv2.COLOR_BGR2GRAY)
    TH, TW = tmpl_gray.shape[:2]
    NECK_RX, NECK_RY = 138.0 / TW, 30.0 / TH

    W = int(cap_t.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap_t.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wf_fps = 2.0
    n_wf = int(round(DUR_NEW * wf_fps)) + 1
    scales = [0.80, 1.0, 1.25]

    raw_cx = np.full(n_wf, 0.5)
    raw_cy = np.full(n_wf, 0.5)
    raw_sw = np.full(n_wf, 1.0)
    raw_ok = np.zeros(n_wf, dtype=bool)

    for k in range(n_wf):
        t = k / wf_fps
        bi = min(len(p_arr) - 1, int(round(t * bt_fps))) if p_arr else -1
        if bi >= 0 and isinstance(p_arr[bi], list) and (p_arr[bi][8] if len(p_arr[bi]) > 8 else 1.0) >= 0.35:
            continue
        cap_t.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap_t.read()
        if not ok:
            continue
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        best_s, best_loc, best_sc = -1.0, (0, 0), 1.0
        for sc in scales:
            tw_s, th_s = int(round(TW * sc)), int(round(TH * sc))
            if tw_s >= W or th_s >= H:
                continue
            ts = cv2.resize(tmpl_gray, (tw_s, th_s))
            res = cv2.matchTemplate(gray, ts, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mloc = cv2.minMaxLoc(res)
            if mx > best_s:
                best_s, best_loc, best_sc = mx, mloc, sc
        if best_s >= 0.62:
            tw_s, th_s = TW * best_sc, TH * best_sc
            raw_cx[k] = (best_loc[0] + tw_s * NECK_RX) / W
            raw_cy[k] = (best_loc[1] + th_s * NECK_RY) / H
            raw_sw[k] = float(np.clip((tw_s * 1.28) / W, 0.28, 0.55))
            raw_ok[k] = True
    cap_t.release()

    clean_ok = raw_ok.copy()
    for k in range(1, n_wf - 1):
        if raw_ok[k - 1] and raw_ok[k + 1] and not raw_ok[k]:
            clean_ok[k] = True
            raw_cx[k] = 0.5 * (raw_cx[k - 1] + raw_cx[k + 1])
            raw_cy[k] = 0.5 * (raw_cy[k - 1] + raw_cy[k + 1])
            raw_sw[k] = 0.5 * (raw_sw[k - 1] + raw_sw[k + 1])
        elif not raw_ok[k - 1] and not raw_ok[k + 1] and raw_ok[k]:
            clean_ok[k] = False

    def gaussian_1d(arr, sigma):
        r = int(np.ceil(3 * sigma))
        x = np.arange(-r, r + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (x / sigma) ** 2)
        ker /= ker.sum()
        return np.convolve(np.pad(arr, (r, r), mode="edge"), ker, mode="valid")

    wc_list = [0] * n_wf
    in_s, s0 = False, 0
    spans = []
    for k in range(n_wf):
        if clean_ok[k] and not in_s:
            in_s, s0 = True, k
        elif not clean_ok[k] and in_s:
            in_s = False
            spans.append((s0, k))
    if in_s:
        spans.append((s0, n_wf))
    for s0, s1 in spans:
        if s1 - s0 < 3:
            continue
        cx = gaussian_1d(raw_cx[s0:s1], 2.0)
        cy = gaussian_1d(raw_cy[s0:s1], 2.0)
        sw = gaussian_1d(raw_sw[s0:s1], 2.0)
        for j, k in enumerate(range(s0, s1)):
            wc_list[k] = [round(float(cx[j]), 3), round(float(cy[j]), 3), round(float(sw[j]), 3)]
    print(f"[WideTrack] tracked {sum(1 for x in wc_list if x != 0)}/{n_wf} wide frames", flush=True)
    return wc_list


def build_measures_118s(mix_wav: str) -> list:
    y, sr = librosa.load(mix_wav, sr=22050, mono=True)
    # Music starts cleanly at t ~ 1.5s (pickup) / 3.75s (downbeat) and ends at 116.5s (final chord)
    # Trim trailing applause (>116.5s) from beat tracker
    y_mus = y[: int(116.5 * sr)]
    tempo, beat_frames = librosa.beat.beat_track(y=y_mus, sr=sr, start_bpm=120.0, trim=False)
    bt = [float(t) for t in librosa.frames_to_time(beat_frames, sr=sr) if 1.4 <= t <= 116.2]
    t_val = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)

    measures = []
    beats_per_bar = 4
    for mi in range(0, len(bt), beats_per_bar):
        chunk = bt[mi : mi + beats_per_bar]
        if len(chunk) < 2:
            break
        t_start = float(chunk[0])
        if mi + beats_per_bar < len(bt):
            t_end = float(bt[mi + beats_per_bar])
        else:
            step = (chunk[-1] - chunk[0]) / max(1, len(chunk) - 1)
            t_end = min(116.8, chunk[-1] + step)
        beats_out = []
        for bi, tb in enumerate(chunk):
            tb_next = float(chunk[bi + 1]) if bi + 1 < len(chunk) else t_end
            beats_out.append({"t": round(tb, 3), "type": "boom", "lbl": str(bi + 1)})
            beats_out.append({"t": round(0.5 * (tb + tb_next), 3), "type": "chik", "lbl": f"{bi + 1}&"})
        measures.append({
            "num": len(measures) + 1,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "beats": beats_out,
        })
    print(f"[Measures] {t_val:.1f} BPM, {len(measures)} bars (Bar 1={measures[0]['start']}s, Last={measures[-1]['end']}s)", flush=True)
    return measures


def patch_jigs_in_recordings():
    rec_path = os.path.join(REPO, "data/recordings.js")
    raw = Path(rec_path).read_text(encoding="utf-8")
    m = re.match(r"^(window\.__PRACTICE_RECORDINGS__\s*=\s*)([\s\S]*?)(;?\s*)$", raw)
    assert m
    prefix_js, body_js, suffix_js = m.group(1), m.group(2), m.group(3)
    recs = json.loads(body_js)

    rec = next(r for r in recs if r["id"] == "margaret_robertson_jigs")
    rec["label"] = "Margaret Robertson & Peerie Willie — Three-Jig Set (15:38 · 6/8 D–G–D)"
    rec["video"] = "media/margaret_jigs_video.mp4?v=2"
    rec["timeline"]["duration"] = DUR_NEW
    rec["audio"] = {stem: f"media/margaret_jigs_{stem}.mp3?v={CACHE_VER}" for stem in STEMS}
    rec["audioSlow"] = {
        stem: {rk: f"media/margaret_jigs_{stem}_{lbl}.mp3?v={CACHE_VER}" for lbl, rk, _spd, _br in SLOW_SPECS}
        for stem in STEMS
    }

    # Shift hdClips cleanly by +36.0s (idempotent check: only shift if t0 < 90)
    for clip in rec.get("hdClips", []):
        if clip["t0"] < 90.0:
            clip["t0"] = round(clip["t0"] + DELTA, 3)
            clip["t1"] = round(clip["t1"] + DELTA, 3)

    # Shift boardTracks.p & boardTracks.hand cleanly by +36.0s (idempotent check on length)
    bt = rec["boardTracks"]
    bt_fps = float(bt.get("fps", 25.0))
    expected_p = int(round(DUR_NEW * bt_fps)) + 1
    if len(bt["p"]) < expected_p - 100:
        bt["p"] = [0] * int(round(DELTA * bt_fps)) + bt["p"]
    h_fps = float(bt.get("handFps", 5.0))
    expected_h = int(round(DUR_NEW * h_fps)) + 1
    if len(bt["hand"]) < expected_h - 20:
        bt["hand"] = [3.5] * int(round(DELTA * h_fps)) + bt["hand"]

    # Re-track wide shot across full 118s
    bt["wide"] = track_wide_118s(os.path.join(MEDIA_DIR, "margaret_jigs_video.mp4"), bt["p"], bt_fps)

    # Rebuild measures across full 118s
    rec["measures"] = build_measures_118s(os.path.join(WORK, "master_full118_mix.wav"))

    new_js = prefix_js + json.dumps(recs, separators=(",", ":")) + (suffix_js or ";\n")
    tmp_js = rec_path + ".tmp"
    Path(tmp_js).write_text(new_js, encoding="utf-8")
    os.replace(tmp_js, rec_path)

    idx_path = os.path.join(REPO, "index.html")
    html = Path(idx_path).read_text(encoding="utf-8")
    html2, n = re.subn(r'data/recordings\.js\?v=\d+', 'data/recordings.js?v=1797300000', html, count=1)
    assert n == 1
    Path(idx_path).write_text(html2, encoding="utf-8")
    print("[Patch] Updated margaret_robertson_jigs (118.0s) and bumped recordings.js?v=1797300000", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=370.0)
    args = ap.parse_args()
    deadline = time.time() + args.max_seconds

    ensure_video_and_prefix_audio()
    if not run_bs_prefix(deadline, threads=2):
        print("STATUS: MORE_WORK (bs)", flush=True)
        return

    if time.time() < deadline:
        todo = [st for st in STEMS if not os.path.exists(os.path.join(WORK, f"apollo_prefix_{st}.wav"))]
        if todo:
            if len(todo) >= 2:
                ctx = mp.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                    list(ex.map(run_apollo_prefix_stem, [(st, 1, deadline) for st in todo]))
            else:
                run_apollo_prefix_stem((todo[0], 2, deadline))

    still = [st for st in STEMS if not os.path.exists(os.path.join(WORK, f"apollo_prefix_{st}.wav"))]
    if still:
        print(f"STATUS: MORE_WORK (apollo remaining: {still})", flush=True)
        return

    splice_master_bungee_all()
    patch_jigs_in_recordings()
    print("STATUS: ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
