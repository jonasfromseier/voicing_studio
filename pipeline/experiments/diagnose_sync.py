import json
import subprocess
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/home/antigravity")
MEDIA = ROOT / "voicing-studio/media"


def probe(p: Path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(p)],
        text=True,
    )
    return json.loads(out)


def load_wav_mono(path: Path, start_s: float = 0.0, dur_s: float = 10.0, sr: int = 8000):
    cmd = ["ffmpeg", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", str(start_s)]
    cmd += ["-i", str(path), "-t", str(dur_s), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def xcorr_lag_sec(a: np.ndarray, b: np.ndarray, sr: int = 8000, max_lag_s: float = 2.0):
    # Compute lag (in seconds) such that b[t + lag] ~= a[t]
    # Use energy envelope at 200 Hz for speed + robustness
    hop = sr // 200
    ea = np.abs(a[: (len(a) // hop) * hop].reshape(-1, hop)).mean(axis=1)
    eb = np.abs(b[: (len(b) // hop) * hop].reshape(-1, hop)).mean(axis=1)
    ea = (ea - ea.mean()) / (ea.std() + 1e-8)
    eb = (eb - eb.mean()) / (eb.std() + 1e-8)
    max_bins = int(max_lag_s * 200)
    best_lag, best_val = 0, -1e9
    for lag in range(-max_bins, max_bins + 1):
        if lag >= 0:
            x, y = ea[: len(ea) - lag], eb[lag:]
        else:
            x, y = ea[-lag:], eb[: len(eb) + lag]
        n = min(len(x), len(y))
        if n < 200:
            continue
        v = float(np.dot(x[:n], y[:n]) / n)
        if v > best_val:
            best_val = v
            best_lag = lag
    return best_lag / 200.0, best_val


def get_frame_ffmpeg(path: Path, t: float):
    # Accurate seek using -i before -ss or fast+accurate
    info = probe(path)
    st = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    w, h = int(st["width"]), int(st["height"])
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, t - 2.0):.3f}", "-i", str(path),
        "-ss", f"{min(t, 2.0):.3f}",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    raw = subprocess.check_output(cmd)
    if len(raw) != w * h * 3:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)


def check_pip_vs_video(name: str, vid_path: Path, pip_path: Path, test_t: float):
    pip_fr = get_frame_ffmpeg(pip_path, test_t)
    assert pip_fr is not None, f"No pip frame at {test_t}"
    pip_gray = cv2.cvtColor(cv2.resize(pip_fr, (160, 90)), cv2.COLOR_BGR2GRAY)
    # Use central 80% of pip as template to handle slight box changes
    tmpl = pip_gray[10:80, 16:144]

    best_dt, best_score = 0.0, -1.0
    scores = []
    # Check dt in [-1.5, +1.5] at 0.05s steps
    for k in range(-30, 31):
        dt = k * 0.05
        vfr = get_frame_ffmpeg(vid_path, test_t + dt)
        if vfr is None:
            continue
        # Match template against multiple scales of vfr
        vgray = cv2.cvtColor(vfr, cv2.COLOR_BGR2GRAY)
        # Scale video so its width is roughly matched to pip crop scale; try 3 scales or check resize
        # Actually we know approximate crop width fraction, let's test widths 180, 260, 360, 460
        sc_best = -1.0
        for vw in (200, 280, 380, 500):
            vh = int(round(vgray.shape[0] * vw / vgray.shape[1]))
            if vh < tmpl.shape[0] or vw < tmpl.shape[1]:
                continue
            vr = cv2.resize(vgray, (vw, vh))
            res = cv2.matchTemplate(vr, tmpl, cv2.TM_CCOEFF_NORMED)
            m = float(res.max())
            if m > sc_best:
                sc_best = m
        scores.append((dt, sc_best))
        if sc_best > best_score:
            best_score = sc_best
            best_dt = dt
    score_at_0 = dict(scores).get(0.0, -1.0)
    print(f"  [PiP vs Video] {name} @ t={test_t:.1f}s: best_dt={best_dt:+.2f}s (corr={best_score:.3f}), corr@0.00s={score_at_0:.3f}")


def main():
    print("=== 1. Source segment streams ===")
    for label, p in [
        ("tom_src_mp4", ROOT / "video2/media/segment.mp4"),
        ("tom_src_wav", ROOT / "video2/media/segment.wav"),
        ("m1_src_mp4", ROOT / "media/segment.mp4"),
        ("m1_src_wav", ROOT / "media/segment.wav"),
        ("m2_src_mp4", ROOT / "margaret2/media/segment.mp4"),
        ("m2_src_wav", ROOT / "margaret2/media/segment.wav"),
    ]:
        info = probe(p)
        f = info["format"]
        print(f"{label:14s} fmt_start={f.get('start_time')} fmt_dur={f.get('duration')}")
        for s in info["streams"]:
            print(f"   st#{s['index']} {s['codec_type']:5s} {s['codec_name']:8s} start={s.get('start_time')} dur={s.get('duration')} fps={s.get('r_frame_rate')}/{s.get('avg_frame_rate')}")

    print("\n=== 2. Audio sync: site mix.mp3 vs original segment.mp4 embedded audio ===")
    # Note: we check if segment.mp4 at start_s has audio aligned with site *_mix.mp3 at 0.0
    for name, src_mp4, start_s, site_mp3 in [
        ("tom", ROOT / "video2/media/segment.mp4", 108.0, MEDIA / "tom_mix.mp3"),
        ("margaret1", ROOT / "media/segment.mp4", 11.0, MEDIA / "margaret1_mix.mp3"),
        ("margaret2", ROOT / "margaret2/media/segment.mp4", 0.0, MEDIA / "margaret2_mix.mp3"),
    ]:
        # Extract embedded audio from src_mp4 starting at start_s + 5.0s, and site_mp3 at 5.0s
        a_src = load_wav_mono(src_mp4, start_s=start_s + 10.0, dur_s=12.0)
        a_site = load_wav_mono(site_mp3, start_s=10.0, dur_s=12.0)
        lag, val = xcorr_lag_sec(a_src, a_site)
        print(f"  [Audio] {name:10s}: lag={lag:+.3f}s (corr={val:.3f}) [positive => site_mp3 is delayed vs src_mp4]")

    print("\n=== 3. Video vs original segment.mp4 frame check & PiP vs Video sync ===")
    # Also check exact frame match between site *_video.mp4 and src_mp4!
    for name, src_mp4, start_s, site_vid, site_pip, test_t in [
        ("tom", ROOT / "video2/media/segment.mp4", 108.0, MEDIA / "tom_video.mp4", MEDIA / "tom_pip.mp4", 18.0),
        ("margaret1", ROOT / "media/segment.mp4", 11.0, MEDIA / "margaret1_video.mp4", MEDIA / "margaret1_pip.mp4", 65.0),
        ("margaret2", ROOT / "margaret2/media/segment.mp4", 0.0, MEDIA / "margaret2_video.mp4", MEDIA / "margaret2_pip.mp4", 60.0),
    ]:
        # Compare site_vid @ test_t against src_mp4 @ start_s + test_t + dt
        v_site = get_frame_ffmpeg(site_vid, test_t)
        v_site_g = cv2.cvtColor(cv2.resize(v_site, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        best_dt, best_err = 0.0, 1e9
        err0 = 1e9
        for k in range(-30, 31):
            dt = k * 0.05
            v_src = get_frame_ffmpeg(src_mp4, start_s + test_t + dt)
            v_src_g = cv2.cvtColor(cv2.resize(v_src, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            err = float(np.mean(np.abs(v_site_g - v_src_g)))
            if k == 0:
                err0 = err
            if err < best_err:
                best_err = err
                best_dt = dt
        print(f"  [SiteVid vs SrcMP4] {name:10s} @ t={test_t:.1f}s: best_dt={best_dt:+.2f}s (MAE={best_err:.2f}, MAE@0={err0:.2f})")
        check_pip_vs_video(name, site_vid, site_pip, test_t)


if __name__ == "__main__":
    main()
