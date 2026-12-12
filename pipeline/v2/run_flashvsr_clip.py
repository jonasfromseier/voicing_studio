"""Export raw untouched 25fps stabilized crop (240x136) for a close-up clip using exact 65e30ba geometry,
run openimaginglab/flashvsr-plus (4x, base, temporal_compression=2, color_fix=True),
crop back to exact 960x540, and re-encode faststart web MP4.
Reads FAL_KEY strictly from environment.
"""
import os

import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np, cv2, fal_client

REPO = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
SCRATCH = Path(os.path.dirname(os.path.abspath(__file__)))

def load_rev(rev):
    raw = subprocess.check_output(["git", "-C", str(REPO), "show", f"{rev}:data/recordings.js"]).decode()
    return json.loads(re.search(r"window\.__PRACTICE_RECORDINGS__\s*=\s*(\[.*\]);?\s*$", raw, re.S).group(1))

def sample_p(p_arr, fps, t):
    fpos = float(np.clip(t * fps, 0, len(p_arr) - 1))
    i0 = int(fpos); i1 = min(len(p_arr) - 1, i0 + 1); a = fpos - i0
    r0, r1 = p_arr[i0], p_arr[i1]
    a0 = r0 if isinstance(r0, list) else r1
    a1 = r1 if isinstance(r1, list) else r0
    return np.array([a0[j]*(1-a) + a1[j]*a for j in range(8)], dtype=np.float32).reshape(4, 2)

def export_raw_crop_25fps(rec_idx, clip_idx, out_raw_mp4):
    recs65 = load_rev("65e30ba")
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

    # Compute exact forward similarity transform M_fwd(k) at each 12.5fps HD step (in 240x135 coords)
    Ms = []
    for k in range(n_hd):
        t = t0 + k / hd_fps
        sd_ref = sample_p(bt["p"], bt_fps, t) * np.array([rx, ry], dtype=np.float32)
        hd_ref = np.array(hd["p"][k][:8], dtype=np.float32).reshape(4, 2) / 4.0
        M, _ = cv2.estimateAffinePartial2D(sd_ref, hd_ref)
        Ms.append(M)

    out_fps = bt_fps  # native 25 fps (or 30 fps for Tom)
    n_out = int(round((t1 - t0) * out_fps)) + 1
    fi_start = int(round(t0 * bt_fps))
    fi_end = fi_start + n_out - 1

    # Read needed raw frames sequentially for exact frame accuracy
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

    # Encode 240x136 (even height for yuv420p; top 135 rows match exact 240x135 crop!)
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
    print(f"Exported raw 25fps crop: {out_raw_mp4} ({n_out} frames @ {out_fps}fps, {Path(out_raw_mp4).stat().st_size/1e6:.2f} MB)", flush=True)
    return n_out, out_fps

def run_flashvsr_plus(raw_mp4, out_mp4, model="base", temporal_compression=2, color_fix=True):
    t_s = time.time()
    print("Uploading raw crop to fal storage...", flush=True)
    url = fal_client.upload_file(str(raw_mp4))
    print(f"Uploaded ({time.time()-t_s:.1f}s). Submitting to openimaginglab/flashvsr-plus (model={model}, 4x, tc={temporal_compression})...", flush=True)

    def on_update(u):
        if hasattr(u, "logs") and u.logs:
            for log in u.logs[-2:]:
                print("  [fal]", log.get("message", ""), flush=True)

    res = fal_client.subscribe(
        "openimaginglab/flashvsr-plus",
        arguments={
            "video_url": url,
            "upscale_factor": 4,
            "model": model,
            "temporal_compression": temporal_compression,
            "color_fix": color_fix,
            "video_output_type": "X264 (.mp4)",
            "video_quality": "high",
            "video_write_mode": "balanced",
            "preserve_audio": False,
        },
        with_logs=True,
        on_queue_update=on_update,
    )
    vid_url = res["video"]["url"]
    tmp_dl = str(out_mp4) + ".raw_dl.mp4"
    print(f"Finished on fal in {time.time()-t_s:.1f}s. Downloading result...", flush=True)
    urllib.request.urlretrieve(vid_url, tmp_dl)

    # Probe dimensions and crop top 960x540 (exact match for 240x135 origin!) + web faststart
    cap = cv2.VideoCapture(tmp_dl)
    rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rfps = cap.get(cv2.CAP_PROP_FPS)
    rcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"FlashVSR+ raw output: {rw}x{rh} @ {rfps:.2f}fps, {rcnt} frames", flush=True)

    # Crop exact 960x540 from top-left (0,0) if >= 960x540, else scale to 960x540
    vf = "crop=960:540:0:0" if (rw >= 960 and rh >= 540) else "scale=960:540:flags=lanczos"
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-i", tmp_dl,
        "-vf", vf,
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4)
    ])
    os.remove(tmp_dl)
    print(f"Saved web-ready FlashVSR+ clip: {out_mp4} ({Path(out_mp4).stat().st_size/1e6:.2f} MB)", flush=True)

if __name__ == "__main__":
    rec_idx = int(sys.argv[1])
    clip_idx = int(sys.argv[2])
    tag = sys.argv[3]
    raw_mp4 = f"/tmp/raw25_{tag}.mp4"
    out_mp4 = f"/tmp/fvsr_{tag}.mp4"
    export_raw_crop_25fps(rec_idx, clip_idx, raw_mp4)
    run_flashvsr_plus(raw_mp4, out_mp4)
