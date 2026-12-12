"""Run #1 (SeedVR2 on tight hand-crop) and #2 (Kling O1 Edit + Nano Banana ref) in parallel on fal.ai,
then composite both through the exact SAM2 hand mask onto the calibrated v3 Clean Board and render:
- 4-way side-by-side 5-second shootout MP4 (artifact: hand_upscale_shootout.mp4)
- 4-frame zoomed contact sheet (artifact: hand_upscale_shootout_sheet.jpg)
- Kling O1 fingertip-fidelity audit sheet (raw Kling + SAM2 yellow outline vs raw VHS)
"""
import os

import concurrent.futures as cf, json, os, subprocess, sys, time, urllib.request
import cv2, numpy as np, fal_client

OUT = "/tmp/hand_shootout/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
NB_REF = ART + "sk1_f444_nb_ref_1796731258203.jpg"

F0, F1 = 425, 550
N_FRAMES = F1 - F0  # 125 frames @ 25fps = 5.0s

def run_seedvr():
    t0 = time.time()
    print("[SeedVR2] Uploading hand crop...", flush=True)
    vurl = fal_client.upload_file(OUT + "input_seedvr_handcrop.mp4")
    print(f"[SeedVR2] Uploaded ({time.time()-t0:.1f}s). Submitting...", flush=True)
    res = fal_client.subscribe("fal-ai/seedvr/upscale/video", arguments={
        "video_url": vurl,
        "upscale_mode": "factor",
        "upscale_factor": 3,
        "noise_scale": 0.25,
        "output_format": "X264 (.mp4)",
        "output_quality": "high",
        "output_write_mode": "balanced",
    }, with_logs=False)
    dst = OUT + "raw_seedvr_out.mp4"
    urllib.request.urlretrieve(res["video"]["url"], dst)
    print(f"[SeedVR2] Done in {time.time()-t0:.1f}s -> {dst}", flush=True)
    return dst

def run_kling():
    t0 = time.time()
    print("[Kling O1] Uploading 720p Clean Board + NB ref...", flush=True)
    vurl = fal_client.upload_file(OUT + "input_kling_720p.mp4")
    iurl = fal_client.upload_file(NB_REF)
    print(f"[Kling O1] Uploaded ({time.time()-t0:.1f}s). Submitting...", flush=True)
    res = fal_client.subscribe("fal-ai/kling-video/o1/video-to-video/edit", arguments={
        "video_url": vurl,
        "image_urls": [iurl],
        "prompt": (
            "Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
            "weathered skin texture, knuckles, fingernails, finger separation shadows, and natural lighting "
            "of the hand in @Image1, while strictly preserving the exact finger positions, finger movements, "
            "chord timing, dark rosewood guitar fretboard, cream binding, pearl dot inlays, steel strings, "
            "and camera framing from the input video."
        ),
        "keep_audio": False,
    }, with_logs=False)
    dst = OUT + "raw_kling_out.mp4"
    urllib.request.urlretrieve(res["video"]["url"], dst)
    print(f"[Kling O1] Done in {time.time()-t0:.1f}s -> {dst}", flush=True)
    return dst

def read_all_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fs = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fs.append(f)
    cap.release()
    print(f"Loaded {path}: {len(fs)}f @ {fps:.2f}fps, shape={fs[0].shape if fs else None}", flush=True)
    return fs, fps

def sample_to_n(frames, n_target):
    if len(frames) == n_target:
        return frames
    idx = np.round(np.linspace(0, len(frames) - 1, n_target)).astype(int)
    return [frames[i] for i in idx]

def main():
    if "--compose-only" not in sys.argv:
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            f_sv = ex.submit(run_seedvr)
            f_kl = ex.submit(run_kling)
            f_sv.result()
            f_kl.result()

    # Load all streams
    base_fs, _ = read_all_frames(OUT + "0_baseline.mp4")
    m3_fs, _ = read_all_frames(OUT + "3_local_mfsr.mp4")
    sv_raw, _ = read_all_frames(OUT + "raw_seedvr_out.mp4")
    kl_raw, _ = read_all_frames(OUT + "raw_kling_out.mp4")
    sv_fs = sample_to_n(sv_raw, N_FRAMES)
    kl_fs = sample_to_n(kl_raw, N_FRAMES)

    # Load SAM2 hand masks for F0..F1
    hcap = cv2.VideoCapture("/tmp/sam/sk1_sam.mp4")
    hcap.set(1, F0)
    hand_ms = []
    for _ in range(N_FRAMES):
        ok, hm = hcap.read()
        assert ok
        hand_ms.append(cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127)
    hcap.release()

    boxes = json.load(open(OUT + "crop_boxes.json"))["boxes"]

    # Composite #1 (SeedVR2 hand-crop) and #2 (Kling O1) strictly inside SAM2 hand mask onto Clean Board (base_fs already has exact Clean Board bg!)
    m1_fs, m2_fs, kl_full_fs = [], [], []
    for i in range(N_FRAMES):
        hm = hand_ms[i]
        a = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.2)[..., None]
        bg = base_fs[i].astype(np.float32)

        # #1 SeedVR2: paste downscaled 360x270 crop back into exact box, then mask with SAM2 hand mask
        x0, y0, cw, ch = boxes[i]
        sv_patch = cv2.resize(sv_fs[i], (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
        sv_full = bg.copy()
        sv_full[y0:y0 + ch, x0:x0 + cw] = sv_patch
        m1 = np.clip(sv_full * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
        m1_fs.append(m1)

        # #2 Kling O1: resize to 960x540, composite through SAM2 hand mask (and also keep raw Kling for audit!)
        kl_960 = cv2.resize(kl_fs[i], (960, 540), interpolation=cv2.INTER_AREA)
        kl_full_fs.append(kl_960)
        # Slightly dilated mask (3px) for Kling so natural finger edges aren't clipped if shifted 1-2px
        hm_d = cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        a_k = cv2.GaussianBlur(hm_d.astype(np.float32), (0, 0), 1.5)[..., None]
        m2 = np.clip(kl_960.astype(np.float32) * a_k + bg * (1.0 - a_k), 0, 255).astype(np.uint8)
        m2_fs.append(m2)

    # Render 2x2 5-second shootout MP4 (1280x960 zoomed tightly on the hand box -> 640x480 per quadrant!)
    # Zooming into the smooth hand crop makes every finger/knuckle/string huge and crystal clear!
    vid_path = ART + "hand_upscale_shootout.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "1280x960", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", vid_path
    ], stdin=subprocess.PIPE)

    sheet_rows = []
    kling_audit_rows = []
    sheet_fids = [444, 470, 505, 538]

    for i in range(N_FRAMES):
        fi = F0 + i
        x0, y0, cw, ch = boxes[i]
        panels = [
            (f"Baseline: Clean Board + FlashVSR (f={fi})", base_fs[i][y0:y0 + ch, x0:x0 + cw]),
            (f"#3 Local: Mask MFSR + Blue-Ch (zero AI)", m3_fs[i][y0:y0 + ch, x0:x0 + cw]),
            (f"#1 SeedVR2: Hand-Crop 3x + Mask", m1_fs[i][y0:y0 + ch, x0:x0 + cw]),
            (f"#2 Kling O1 + NB Ref + Mask", m2_fs[i][y0:y0 + ch, x0:x0 + cw]),
        ]
        quads = []
        for lbl, crop in panels:
            q = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_CUBIC)
            cv2.putText(q, lbl, (12, 30), 0, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(q, lbl, (12, 30), 0, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
            quads.append(q)
        grid = np.vstack([np.hstack([quads[0], quads[1]]), np.hstack([quads[2], quads[3]])])
        ff.stdin.write(grid.tobytes())

        if fi in sheet_fids:
            # 4 columns x 4 rows sheet (480x360 per tile -> 1920x1440)
            row_tiles = [cv2.resize(q, (480, 360), interpolation=cv2.INTER_AREA) for q in quads]
            sheet_rows.append(np.hstack(row_tiles))

            # Kling fingertip accuracy check: Baseline | Kling Raw + SAM2 yellow outline | Kling Masked
            hm = hand_ms[i]
            cnts, _ = cv2.findContours(hm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            kl_ov = kl_full_fs[i].copy()
            cv2.drawContours(kl_ov, cnts, -1, (0, 255, 255), 2)
            a_tiles = []
            for lbl, im in [
                (f"f={fi} Baseline (True Pose)", base_fs[i][y0:y0 + ch, x0:x0 + cw]),
                (f"f={fi} Kling Raw + True SAM2 Outline", kl_ov[y0:y0 + ch, x0:x0 + cw]),
                (f"f={fi} Kling Masked onto Clean Board", m2_fs[i][y0:y0 + ch, x0:x0 + cw]),
            ]:
                t = cv2.resize(im, (480, 360), interpolation=cv2.INTER_CUBIC)
                cv2.putText(t, lbl, (10, 26), 0, 0.60, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(t, lbl, (10, 26), 0, 0.60, (0, 255, 255), 2, cv2.LINE_AA)
                a_tiles.append(t)
            kling_audit_rows.append(np.hstack(a_tiles))

    ff.stdin.close(); ff.wait()
    print("wrote", vid_path, f"({os.path.getsize(vid_path)/1e6:.2f} MB)", flush=True)

    sheet_path = ART + "hand_upscale_shootout_sheet.jpg"
    cv2.imwrite(sheet_path, np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", sheet_path, flush=True)

    audit_path = OUT + "kling_fidelity_audit.jpg"
    cv2.imwrite(audit_path, np.vstack(kling_audit_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", audit_path, flush=True)

if __name__ == "__main__":
    main()
