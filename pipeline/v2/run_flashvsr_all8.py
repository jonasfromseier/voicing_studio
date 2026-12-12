"""Batch upgrade the remaining 8 HD close-up clips to native 25/30fps FlashVSR+ Base 4x.
Reads FAL_KEY strictly from environment.
"""
import os

import concurrent.futures, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np, cv2, fal_client

REPO = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

TARGETS = [
    (0, 0, "tom1", "media/tom_hd_w1.mp4"),
    (0, 1, "tom2", "media/tom_hd_w2.mp4"),
    (1, 0, "sk1",  "media/margaret1_hd_w1.mp4"),
    (1, 1, "sk2",  "media/margaret1_hd_w2.mp4"),
    (3, 0, "r1a",  "media/margaret_reels_hd_w1a.mp4"),
    (3, 1, "r1b",  "media/margaret_reels_hd_w1b.mp4"),
    (3, 2, "r2",   "media/margaret_reels_hd_w2.mp4"),
    (4, 0, "jig",  "media/margaret_jigs_hd_w1.mp4"),
]

def load_rev(rev):
    raw = subprocess.check_output(["git", "-C", str(REPO), "show", f"{rev}:data/recordings.js"]).decode()
    return json.loads(re.search(r"window\.__PRACTICE_RECORDINGS__\s*=\s*(\[.*\]);?\s*$", raw, re.S).group(1))

def sample_p(p_arr, fps, t):
    fpos = float(np.clip(t * fps, 0, len(p_arr) - 1))
    i0 = int(fpos); i1 = min(len(p_arr) - 1, i0 + 1); a = fpos - i0
    r0, r1 = p_arr[i0], p_arr[i1]
    if not isinstance(r0, list) and not isinstance(r1, list):
        return None
    a0 = r0 if isinstance(r0, list) else r1
    a1 = r1 if isinstance(r1, list) else r0
    return np.array([a0[j]*(1-a) + a1[j]*a for j in range(8)], dtype=np.float32).reshape(4, 2)

def export_raw_crop(recs65, rec_idx, clip_idx, tag, out_raw_mp4):
    rec = recs65[rec_idx]
    bt = rec["boardTracks"]
    hd = rec["hdClips"][clip_idx]
    t0, t1 = float(hd["t0"]), float(hd["t1"])
    bt_fps = float(bt["fps"])
    hd_fps = float(hd["fps"])
    n_hd = len(hd["p"])

    cap = cv2.VideoCapture(str(REPO / rec["video"]))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rx, ry = W / float(bt["w"]), H / float(bt["h"])

    Ms = [None] * n_hd
    last_good = None
    max_err = 0.0
    for k in range(n_hd):
        t = t0 + k / hd_fps
        sd_ref = sample_p(bt["p"], bt_fps, t)
        hd_ref = np.array(hd["p"][k][:8], dtype=np.float32).reshape(4, 2) / 4.0
        M = None
        if sd_ref is not None and float(hd["p"][k][8]) >= 0.35:
            sd_px = sd_ref * np.array([rx, ry], dtype=np.float32)
            M, _ = cv2.estimateAffinePartial2D(sd_px, hd_ref)
            if M is not None:
                pred = sd_px @ M[:, :2].T + M[:, 2]
                err = float(np.max(np.linalg.norm(pred - hd_ref, axis=1)))
                if err < 1.5:
                    max_err = max(max_err, err)
                    last_good = M
                else:
                    M = last_good
        if M is None:
            M = last_good
        Ms[k] = M
    first_good = next(m for m in Ms if m is not None)
    Ms = [m if m is not None else first_good for m in Ms]

    out_fps = bt_fps
    n_out = int(round((t1 - t0) * out_fps)) + 1
    fi_start = int(round(t0 * bt_fps))
    fi_end = fi_start + n_out - 1

    raw_frames = {}
    i = 0
    while i <= fi_end:
        ok, fr = cap.read()
        if not ok:
            break
        if i >= fi_start:
            raw_frames[i] = fr
        i += 1
    cap.release()

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "240x136", "-r", str(out_fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "10",
        "-pix_fmt", "yuv420p", str(out_raw_mp4)
    ], stdin=subprocess.PIPE)

    for idx in range(n_out):
        fi = fi_start + idx
        fr = raw_frames.get(fi)
        if fr is None:
            fr = np.zeros((H, W, 3), dtype=np.uint8)
        t = t0 + idx / out_fps
        kpos = float(np.clip((t - t0) * hd_fps, 0, n_hd - 1))
        k0 = int(kpos); k1 = min(n_hd - 1, k0 + 1); a = kpos - k0
        M = Ms[k0] * (1 - a) + Ms[k1] * a
        crop = cv2.warpAffine(fr, M, (240, 136), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ff.stdin.write(crop.tobytes())

    ff.stdin.close(); ff.wait()
    print(f"[export] {tag:4s}: {n_out}f @ {out_fps:.0f}fps, max_M_err={max_err:.3f}px, {Path(out_raw_mp4).stat().st_size/1e6:.2f} MB", flush=True)
    return n_out, out_fps

def upscale_one(item):
    rec_idx, clip_idx, tag, out_rel, raw_mp4, out_fps = item
    t_s = time.time()
    out_mp4 = REPO / out_rel
    tmp_dl = Path(f"/tmp/fvsr_{tag}.raw_dl.mp4")

    url = fal_client.upload_file(str(raw_mp4))
    print(f"[fal]    {tag:4s}: uploaded ({time.time()-t_s:.1f}s), submitting FlashVSR+ base 4x tc=2...", flush=True)
    res = fal_client.subscribe(
        "openimaginglab/flashvsr-plus",
        arguments={
            "video_url": url,
            "upscale_factor": 4,
            "model": "base",
            "temporal_compression": 2,
            "color_fix": True,
            "video_output_type": "X264 (.mp4)",
            "video_quality": "high",
            "video_write_mode": "balanced",
            "preserve_audio": False,
        },
        with_logs=False,
    )
    vid_url = res["video"]["url"]
    urllib.request.urlretrieve(vid_url, str(tmp_dl))

    cap = cv2.VideoCapture(str(tmp_dl))
    rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    vf = "crop=960:540:0:0" if (rw >= 960 and rh >= 540) else "scale=960:540:flags=lanczos"
    gop = str(int(round(out_fps)))
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-i", str(tmp_dl),
        "-vf", vf,
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
        "-g", gop, "-keyint_min", gop, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4)
    ])
    tmp_dl.unlink(missing_ok=True)
    sz = out_mp4.stat().st_size / 1e6
    print(f"[done]   {tag:4s}: {rw}x{rh}->{960}x{540} ({rcnt}f) -> {out_rel} ({sz:.2f} MB) in {time.time()-t_s:.1f}s", flush=True)
    return tag, out_rel, sz

def main():
    t0 = time.time()
    recs65 = load_rev("65e30ba")
    jobs = []
    for rec_idx, clip_idx, tag, out_rel in TARGETS:
        raw_mp4 = f"/tmp/raw25_{tag}.mp4"
        _, out_fps = export_raw_crop(recs65, rec_idx, clip_idx, tag, raw_mp4)
        jobs.append((rec_idx, clip_idx, tag, out_rel, raw_mp4, out_fps))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(upscale_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    # Update ?v=2 -> ?v=3 for all 8 clips in data/recordings.js + bump recordings.js?v=... in index.html
    rec_p = REPO / "data/recordings.js"
    txt = rec_p.read_text()
    for _, _, _, out_rel in TARGETS:
        old = f"{out_rel}?v=2"
        new = f"{out_rel}?v=3"
        if old in txt:
            txt = txt.replace(old, new)
    rec_p.write_text(txt)

    idx_p = REPO / "index.html"
    ts = int(time.time())
    idx_p.write_text(re.sub(r"data/recordings\.js(\?v=\d+)?", f"data/recordings.js?v={ts}", idx_p.read_text()))
    print(f"ALL 8 DONE in {time.time()-t0:.1f}s | bumped recordings.js?v={ts}", flush=True)

if __name__ == "__main__":
    main()
