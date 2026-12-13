#!/usr/bin/env python3
"""Build 12 sample-accurate pre-muxed Skinner VHS A/B sync test MP4s in media/sync_test/
and mathematically verify their audio offsets, stream start_times, and video identity.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_DIR = os.path.join(REPO, "media", "sync_test")

OFFSETS_MS = [0, -240, -280, -320, -360, -400]

CLIPS = [
    {
        "tag": "end",
        "v0": 177.000,
        "dur": 7.12,
        "audio_rel": "media/margaret1_mix.mp3",
    },
    {
        "tag": "sk1",
        "v0": 61.600,
        "dur": 8.00,
        "audio_rel": "media/margaret1_guitar.mp3",
    },
]


def offset_code(shift_ms):
    if shift_ms == 0:
        return "0"
    return f"m{abs(shift_ms)}" if shift_ms < 0 else f"p{shift_ms}"


def encode_clip(video_path, audio_path, v0, a0, dur, out_path, crf=23):
    fc = (
        f"[0:v]trim=start={v0:.3f}:duration={dur:.3f},setpts=PTS-STARTPTS[v];"
        f"[1:a]atrim=start={a0:.3f}:duration={dur:.3f},asetpts=PTS-STARTPTS[a]"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-i", audio_path,
        "-filter_complex", fc,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-g", "10",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def probe_streams(mp4_path):
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=index,codec_type,codec_name,start_time,duration",
            "-of", "default=noprint_wrappers=1",
            mp4_path,
        ],
        text=True,
    )
    streams = {}
    cur = {}
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        cur[k] = v
        if k == "duration":
            streams[cur["codec_type"]] = dict(cur)
            cur = {}
    return streams


def decode_audio_f32(mp4_path, sr=44100):
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", mp4_path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    )
    return np.frombuffer(raw, np.float32)


def measure_shift_ms(shifted, base, sr=44100):
    """Returns shift_ms where positive means audio in `shifted` occurs LATER than `base`,
    and negative means audio in `shifted` occurs EARLIER than `base`.
    """
    n_min = min(len(shifted), len(base))
    i0 = int(1.0 * sr)
    i1 = n_min - int(1.0 * sr)
    # Template from base middle, search across entire shifted array up to +/- 1s
    tpl = base[i0:i1] - base[i0:i1].mean()
    max_lag = int(0.8 * sr)
    s_lo = i0 - max_lag
    s_hi = i1 + max_lag
    hay = shifted[s_lo:s_hi] - shifted[s_lo:s_hi].mean()
    n = 1 << (len(hay) + len(tpl) - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(hay, n) * np.conj(np.fft.rfft(tpl, n)), n)
    # Valid offsets where tpl starts at hay[k]: k in 0 .. len(hay)-len(tpl)
    valid_len = len(hay) - len(tpl) + 1
    scores = cc[:valid_len]
    k_best = int(np.argmax(scores))
    # tpl (base[i0:]) matched shifted[s_lo + k_best :]
    t_shifted_minus_base_samples = (s_lo + k_best) - i0
    corr = float(scores[k_best] / (np.linalg.norm(tpl) * np.linalg.norm(hay[k_best:k_best + len(tpl)]) + 1e-9))
    return t_shifted_minus_base_samples * 1000.0 / sr, corr


def read_frame0(mp4_path):
    cap = cv2.VideoCapture(mp4_path)
    ok, fr = cap.read()
    cap.release()
    assert ok, f"Failed reading frame 0 of {mp4_path}"
    return fr


def detect_end_chord_onset(audio, sr=44100):
    win = int(0.010 * sr)  # 10 ms RMS
    rms = np.sqrt(np.convolve(audio ** 2, np.ones(win) / win, mode="same"))
    # Quiet gap is ~3.8-4.2s; final big chord hits around 4.35-4.95s
    lo = int(3.8 * sr)
    hi = int(5.3 * sr)
    sub = rms[lo:hi]
    peak_idx = int(np.argmax(sub))
    peak_val = float(sub[peak_idx])
    # First upward crossing past 35% of local peak (walking backward from peak? No, forward after min)
    pre_min_idx = int(np.argmin(sub[:peak_idx])) if peak_idx > 0 else 0
    rel_cross = np.where(sub[pre_min_idx:peak_idx + 1] >= 0.35 * peak_val)[0][0]
    t_onset = (lo + pre_min_idx + int(rel_cross)) / float(sr)
    t_peak = (lo + peak_idx) / float(sr)
    return t_onset, t_peak


def build_all(crf=23):
    os.makedirs(OUT_DIR, exist_ok=True)
    video_path = os.path.join(REPO, "media", "margaret1_video.mp4")

    total_bytes = 0
    for c in CLIPS:
        tag = c["tag"]
        v0 = c["v0"]
        dur = c["dur"]
        audio_path = os.path.join(REPO, c["audio_rel"])
        print(f"\n=== Building clip '{tag}' (V0={v0:.3f}s, dur={dur:.2f}s, audio={c['audio_rel']}, crf={crf}) ===", flush=True)

        paths = {}
        for sh in OFFSETS_MS:
            a0 = v0 - (sh / 1000.0)
            out_name = f"{tag}_{offset_code(sh)}.mp4"
            out_path = os.path.join(OUT_DIR, out_name)
            encode_clip(video_path, audio_path, v0, a0, dur, out_path, crf=crf)
            sz = os.path.getsize(out_path)
            total_bytes += sz
            paths[sh] = out_path
            print(f"  encoded {out_name:14s}: V0={v0:.3f}s, A0={a0:.3f}s -> {sz/1024:.1f} KB", flush=True)

        # Verification against 0 ms baseline
        base_audio = decode_audio_f32(paths[0])
        base_f0 = read_frame0(paths[0])
        print(f"  --- Self-check for '{tag}' ---", flush=True)
        for sh in OFFSETS_MS:
            st = probe_streams(paths[sh])
            v_st = float(st["video"]["start_time"])
            a_st = float(st["audio"]["start_time"])
            assert abs(a_st - v_st) < 0.030, f"{paths[sh]} stream start mismatch: v={v_st}, a={a_st}"

            f0 = read_frame0(paths[sh])
            mad = float(np.mean(np.abs(f0.astype(np.float32) - base_f0.astype(np.float32))))
            assert mad < 2.0, f"{paths[sh]} frame 0 differs from 0ms baseline: MAD={mad:.3f}"

            aud = decode_audio_f32(paths[sh])
            meas_ms, corr = measure_shift_ms(aud, base_audio)
            err_ms = meas_ms - sh
            extra = ""
            if tag == "end":
                onset_s, peak_s = detect_end_chord_onset(aud)
                extra = f" | end_chord onset={onset_s:.3f}s peak={peak_s:.3f}s"
            print(
                f"  shift={sh:+4d}ms: measured={meas_ms:+7.2f}ms (err={err_ms:+5.2f}ms, r={corr:.3f}) "
                f"| f0_MAD={mad:.2f} | start_diff={(a_st-v_st)*1000:+.1f}ms{extra}",
                flush=True,
            )
            assert abs(err_ms) <= 5.0, f"{paths[sh]} measured shift {meas_ms:.2f}ms != expected {sh}ms"
            assert corr > 0.90, f"{paths[sh]} low xcorr {corr:.3f}"

    return total_bytes


def main():
    total_bytes = build_all(crf=23)
    print(f"\nTotal media/sync_test size (crf=23): {total_bytes / (1024 * 1024):.2f} MB", flush=True)
    if total_bytes > 10 * 1024 * 1024:
        print("Total > 10 MB, re-encoding with crf=26...", flush=True)
        total_bytes = build_all(crf=26)
        print(f"Total media/sync_test size (crf=26): {total_bytes / (1024 * 1024):.2f} MB", flush=True)
    assert total_bytes <= 10 * 1024 * 1024, f"Too large: {total_bytes}"
    print("ALL 12 SYNC TEST MP4s VERIFIED OK.")


if __name__ == "__main__":
    main()
