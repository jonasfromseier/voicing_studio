"""Full rollout across all 9 HD clips:
1) Zero-AI MFSR+Blue real-pixel upgrade on all 9 media/<clip>.mp4 (backing up originals to /tmp/hd_orig_backup/)
2) Build <=5.0s Clean Board + MFSR conditioning chunks (stride 4.4s, +0.6s mirror-padded final chunk) for all 8 remaining clips (35 chunks)
3) Submit & poll all 35 chunks on Kling O1 Edit Pro (fal.ai, max_workers=8, 100% resumable via /tmp/kling_all8/reqs_all8.json)
4) DP hand-motion temporal sync (0.0f lag, native 24/fps ratio) + pinhole-closed SAM2 masking -> media/<clip>_ai.mp4
5) Render 9-clip visual verification sheet <ART>/all9_kling_audit.jpg
"""
import os

import concurrent.futures as cf, json, math, os, shutil, subprocess, sys, time, urllib.request
import cv2, numpy as np, fal_client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import uOf, H_from_row

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
WORK = "/tmp/kling_all8/"
BACKUP = "/tmp/hd_orig_backup/"
REQ_FILE = WORK + "reqs_all8.json"
MODEL = "fal-ai/kling-video/o1/video-to-video/edit"

REF_MARG = ART + "sk1_f444_nb_ref_1796731258203.jpg"
REF_TOM  = ART + "tom1_nb_ref_1796756054975.jpg"

PROMPT_MARG = (
    "Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
    "weathered skin texture, knuckles, fingernails, finger separation shadows, and natural lighting "
    "of the hand in @Image1, while strictly preserving the exact finger positions, finger movements, "
    "chord timing, dark rosewood guitar fretboard, cream binding, pearl dot inlays, steel strings, "
    "and camera framing from the input video."
)
PROMPT_TOM = (
    "Restore the guitarist's left fretting hand in this archival 1970s warm-sepia monochrome video "
    "to match the crisp photorealistic weathered skin texture, knuckles, fingernails, tendons, "
    "finger separation shadows, dramatic directional lighting, and sepia black-and-white documentary "
    "film look of the hand in @Image1, while strictly preserving the exact finger positions, "
    "finger movements, chord timing, horizontal guitar fretboard, frets, steel strings, and camera "
    "framing from the input video."
)

# (tag, media_rel, fps, is_mono, run_kling)
CLIPS = [
    ("tom1", "media/tom_hd_w1.mp4",               30.0, True,  True),
    ("tom2", "media/tom_hd_w2.mp4",               30.0, True,  True),
    ("sk1",  "media/margaret1_hd_w1.mp4",         25.0, False, False),  # AI already done; MFSR real-pixel upgrade only!
    ("sk2",  "media/margaret1_hd_w2.mp4",         25.0, False, True),
    ("tj",   "media/margaret2_hd_w1.mp4",         25.0, False, True),
    ("r1a",  "media/margaret_reels_hd_w1a.mp4",   25.0, False, True),
    ("r1b",  "media/margaret_reels_hd_w1b.mp4",   25.0, False, True),
    ("r2",   "media/margaret_reels_hd_w2.mp4",    25.0, False, True),
    ("jig",  "media/margaret_jigs_hd_w1.mp4",     25.0, False, True),
]

os.makedirs(WORK, exist_ok=True)
os.makedirs(BACKUP, exist_ok=True)

def smoothstep(a, b, x):
    t = np.clip((x - a) / max(1e-6, (b - a)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def load_all(path, crop_h=None):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        if crop_h is not None:
            f = f[:crop_h]
        out.append(f)
    cap.release()
    return out

def write_mp4(frames, path, fps, crf=20, preset="medium", keyint=True, scale_to=None):
    h, w = frames[0].shape[:2]
    ow, oh = (w, h) if scale_to is None else scale_to
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if keyint:
        g = int(round(fps))
        cmd += ["-g", str(g), "-keyint_min", str(g)]
    cmd.append(path)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in frames:
        if scale_to is not None:
            im = cv2.resize(im, (ow, oh), interpolation=cv2.INTER_CUBIC)
        p.stdin.write(im.tobytes())
    p.stdin.close(); p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")

def build_board_texture(is_mono=False):
    """Pre-render crisp calibrated 0..20.4 fretboard texture in (u, Y_plane) coords for fast warpPerspective."""
    TW, TH = 1200, 240
    wN, w12 = 0.067, 0.083
    u_min, u_max = -0.015, float(uOf(20.4))
    y_max = 0.58 * w12  # covers v in [-0.075, 1.075] at fret 20
    us = np.linspace(u_min, u_max, TW, dtype=np.float32)
    ys = np.linspace(-y_max, y_max, TH, dtype=np.float32)
    U, Y = np.meshgrid(us, ys)
    V = Y / (wN + (w12 - wN) * (U / 0.5)) + 0.5

    on = (U > -0.015) & (U < u_max) & (V > -0.075) & (V < 1.075)
    img = np.zeros((TH, TW, 3), dtype=np.float32)
    wood = np.array([0.10, 0.13, 0.17], np.float32)
    grain = 0.014 * np.sin(V * 140 + np.sin(U * 60) * 2)
    img[on] = wood + grain[on, None]
    bind = on & ((V < 0.0) | (V > 1.0))
    img[bind] = [0.78, 0.86, 0.90]

    fpos = -12.0 * np.log2(np.clip(1.0 - U, 1e-6, None))
    nearest = np.round(fpos)
    du = np.abs(U - uOf(nearest))
    fw = 0.0016 + 0.0008 * (1.0 - np.clip(U, 0.0, 1.0))
    fret = on & (du < fw) & (nearest >= 1) & (nearest <= 20) & (V >= 0.0) & (V <= 1.0)
    img[fret] = [0.82, 0.82, 0.80]
    nut = on & (U > -0.015) & (U < 0.0028) & (V >= -0.075) & (V <= 1.075)
    img[nut] = [0.86, 0.93, 0.96]

    for n in (3, 5, 7, 9, 12, 15, 17):
        uc = 0.5 * (uOf(n - 1) + uOf(n))
        half = 0.11 * (uOf(n) - uOf(n - 1))
        vcs = (0.22, 0.78) if n == 12 else (0.50,)
        for vc in vcs:
            m = on & (np.abs(U - uc) < half) & (np.abs(V - vc) < 0.068)
            img[m] = [0.74, 0.82, 0.86]

    for s in range(6):
        ins = 0.092 + (0.076 - 0.092) * np.clip(U / 0.5, 0.0, 1.0)
        vs = ins + s / 5.0 * (1.0 - 2.0 * ins)
        th = (0.010 if s < 3 else 0.007) - s * 0.0006
        m = (U > -0.002) & (U < u_max) & (np.abs(V - vs) < th)
        img[m] = [0.62, 0.70, 0.78] if s < 3 else [0.80, 0.84, 0.88]

    if is_mono:
        # Warm archival sepia tone matching Tom Anderson footage
        lum = 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]
        img[..., 0] = lum * 0.78
        img[..., 1] = lum * 0.94
        img[..., 2] = np.clip(lum * 1.06, 0, 1)

    tex_bgr = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    tex_mask = (on.astype(np.uint8) * 255)
    # Matrix mapping tex pixel (tx, ty) -> plane (u, y, 1)
    su = (u_max - u_min) / (TW - 1)
    sy = (2.0 * y_max) / (TH - 1)
    T_tex_to_plane = np.array([
        [su, 0.0, u_min],
        [0.0, sy, -y_max],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return tex_bgr, tex_mask, T_tex_to_plane

def plan_chunks(N, fps):
    """Build <=5.0s chunks stepping every 4.4s + 0.6s mirror-padded tail on final chunk."""
    stride = int(round(4.4 * fps))
    win = int(round(5.0 * fps))
    pad_end = int(round(0.6 * fps))
    min_last = int(round(3.0 * fps))
    specs = []
    a = 0
    while True:
        b = min(N, a + win)
        is_last = (b >= N)
        use_a = a
        if is_last and (b - a) < min_last and a > 0:
            a = max(0, N - min_last)
        pad = pad_end if is_last else 0
        use_b = N if is_last else min(N, a + stride)
        specs.append((a, b, pad, use_a, use_b))
        if is_last:
            break
        a += stride
    return specs

def prep_clip(tag, media_rel, fps, is_mono, run_kling):
    cdir = WORK + tag + "/"
    os.makedirs(cdir, exist_ok=True)
    orig_dst = BACKUP + os.path.basename(media_rel)
    repo_mp4 = REPO + media_rel
    if not os.path.exists(orig_dst):
        shutil.copy2(repo_mp4, orig_dst)

    # Check if already prepped
    specs = None
    E3 = json.load(open(f"/tmp/sam/{tag}_v3.json"))
    P = E3["p"]
    N = len(P)
    specs = plan_chunks(N, fps)
    mfsr_done_flag = cdir + "mfsr_done.ok"
    all_chunks_exist = (not run_kling) or all(os.path.exists(cdir + f"c{ci}_720p.mp4") for ci in range(len(specs)))
    if os.path.exists(mfsr_done_flag) and all_chunks_exist:
        print(f"[{tag}] already prepped ({len(specs)} chunks)", flush=True)
        return specs

    t0 = time.time()
    hd_frames = load_all(orig_dst)
    raw_frames = load_all(f"/tmp/raw25_{tag}.mp4", crop_h=135)
    hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all(f"/tmp/sam/{tag}_sam.mp4")]
    assert len(hd_frames) == N and len(raw_frames) == N and len(hand_ms) == N

    raw_up = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_CUBIC).astype(np.float32) for f in raw_frames]
    raw_gray = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY) for f in raw_up]

    # Fit blue -> luma for color Margaret clips
    a_fit, c_fit = 1.0, 0.0
    if not is_mono:
        bs, ys = [], []
        for i in range(0, N, 2):
            f = raw_up[i]; hm = hand_ms[i]
            B, G, R = f[..., 0], f[..., 1], f[..., 2]
            Y = 0.299 * R + 0.587 * G + 0.114 * B
            ok = hm & (R < 238) & (G < 238) & (Y > 110) & (R > B + 6)
            if ok.sum() > 20:
                bs.append(B[ok]); ys.append(Y[ok])
        if bs:
            a_fit, c_fit = np.polyfit(np.concatenate(bs).astype(np.float64), np.concatenate(ys).astype(np.float64), 1)
        else:
            a_fit, c_fit = 0.85, 65.0

    tex_bgr, tex_mask, T_t2p = build_board_texture(is_mono=is_mono)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    Hs = []
    last_H = None
    for i in range(N):
        row = P[i]
        if row and (row[8] if len(row) > 8 else 1.0) >= 0.35:
            last_H = H_from_row(row, 0.067, 0.083)
        Hs.append(last_H)
    for i in range(N - 1, -1, -1):
        if Hs[i] is None and i + 1 < N:
            Hs[i] = Hs[i + 1]

    mfsr_hd_frames = []
    cb_mfsr_frames = []

    for i in range(N):
        hm = cv2.morphologyEx(hand_ms[i].astype(np.uint8), cv2.MORPH_CLOSE, k11) > 0
        f_hd = hd_frames[i]
        a_hand = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.0)[..., None]

        # 1) Build #3 MFSR enhanced hand ROI
        ys_m, xs_m = np.where(hm)
        hd_upgraded = f_hd.copy()
        if len(xs_m) > 50:
            rx0 = max(0, int(xs_m.min()) - 28); rx1 = min(960, int(xs_m.max()) + 29)
            ry0 = max(0, int(ys_m.min()) - 28); ry1 = min(540, int(ys_m.max()) + 29)
            rh, rw = ry1 - ry0, rx1 - rx0
            g_ref = np.ascontiguousarray(raw_gray[i][ry0:ry1, rx0:rx1])
            c_ref = raw_up[i][ry0:ry1, rx0:rx1]
            acc_rgb = c_ref.copy(); w_sum = np.ones((rh, rw, 1), np.float32)
            gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)
            for dt in (-1, 1):
                j = min(N - 1, max(0, i + dt))
                if j == i: continue
                g_nbr = np.ascontiguousarray(raw_gray[j][ry0:ry1, rx0:rx1])
                c_nbr = raw_up[j][ry0:ry1, rx0:rx1]
                flow = dis.calc(g_ref, g_nbr, None)
                warped = cv2.remap(c_nbr, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                diff = np.abs(warped - c_ref).mean(axis=2, keepdims=True)
                wt = 0.85 * np.exp(-((diff / 10.0) ** 2))
                acc_rgb += wt * warped; w_sum += wt
            sr_roi = acc_rgb / w_sum
            hd_roi = f_hd[ry0:ry1, rx0:rx1].astype(np.float32)

            if is_mono:
                # Monochrome archival MFSR: fuse sharp multi-frame luminance detail & local micro-contrast
                Y_sr = 0.299 * sr_roi[..., 2] + 0.587 * sr_roi[..., 1] + 0.114 * sr_roi[..., 0]
                ycrcb = cv2.cvtColor(np.clip(hd_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
                Y_h = ycrcb[..., 0]
                d_fine = cv2.GaussianBlur(Y_sr, (0, 0), 1.2) - cv2.GaussianBlur(Y_sr, (0, 0), 5.0)
                d_mid  = cv2.GaussianBlur(Y_sr, (0, 0), 2.5) - cv2.GaussianBlur(Y_sr, (0, 0), 10.0)
                valley = np.minimum(0.0, d_mid) * 0.70
                Yn = Y_h + 0.85 * d_fine + valley + 0.25 * (Y_h - cv2.GaussianBlur(Y_h, (0, 0), 2.4))
                ycrcb[..., 0] = np.clip(Yn, 0, 255)
                rec_roi = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)
            else:
                B_sr, G_sr, R_sr = sr_roi[..., 0], sr_roi[..., 1], sr_roi[..., 2]
                B_h, G_h, R_h = hd_roi[..., 0], hd_roi[..., 1], hd_roi[..., 2]
                Y_h = 0.299 * R_h + 0.587 * G_h + 0.114 * B_h
                Y_sr = 0.299 * R_sr + 0.587 * G_sr + 0.114 * B_sr

                w_clip = cv2.GaussianBlur(smoothstep(205.0, 246.0, np.maximum(R_sr, G_sr)), (0, 0), 1.8)
                Yb = a_fit * B_sr + c_fit
                Yh = (1.0 - w_clip) * Y_h + w_clip * np.maximum(Yb, Y_h * 0.88)

                knee, out_max, top = 152.0, 226.0, max(265.0, float(np.percentile(Yh, 99.5)))
                span = out_max - knee; k_exp = span * 0.85
                over = np.clip(Yh - knee, 0.0, None)
                Yt = np.where(Yh > knee, knee + span * (1.0 - np.exp(-over / k_exp)) / (1.0 - np.exp(-(top - knee) / k_exp)), Yh)

                dB_fine = cv2.GaussianBlur(B_sr, (0, 0), 1.2) - cv2.GaussianBlur(B_sr, (0, 0), 5.5)
                dB_mid  = cv2.GaussianBlur(B_sr, (0, 0), 2.5) - cv2.GaussianBlur(B_sr, (0, 0), 11.0)
                valley = np.minimum(0.0, dB_mid) * 1.10
                dY_usm = Yt - cv2.GaussianBlur(Yt, (0, 0), 2.6)
                Yn = Yt + w_clip * (1.45 * dB_fine + 0.35 * dB_mid) + valley + 0.35 * dY_usm

                ycrcb = cv2.cvtColor(np.clip(hd_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
                hm_roi = hm[ry0:ry1, rx0:rx1]
                ok_skin = hm_roi & (R_sr < 230) & (G_sr < 230) & (Y_sr > 110)
                if ok_skin.sum() > 50:
                    skin_cr = float(np.median(ycrcb[..., 1][ok_skin]))
                    skin_cb = float(np.median(ycrcb[..., 2][ok_skin]))
                    ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - 0.65 * w_clip) + skin_cr * (0.65 * w_clip)
                    ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - 0.65 * w_clip) + skin_cb * (0.65 * w_clip)
                ycrcb[..., 0] = np.clip(Yn, 0, 255)
                rec_roi = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)

            a_roi = a_hand[ry0:ry1, rx0:rx1]
            hd_upgraded[ry0:ry1, rx0:rx1] = np.clip(
                rec_roi * a_roi + hd_roi * (1.0 - a_roi), 0, 255
            ).astype(np.uint8)

        mfsr_hd_frames.append(hd_upgraded)

        if run_kling and not is_mono:
            # 2) Build dimmed Clean Board + MFSR hand conditioning frame for color VHS Margaret clips
            bg = (f_hd.astype(np.float32) * 0.22)
            if Hs[i] is not None:
                M_warp = Hs[i] @ T_t2p
                wb = cv2.warpPerspective(tex_bgr, M_warp, (960, 540), flags=cv2.INTER_LINEAR)
                wm = cv2.warpPerspective(tex_mask, M_warp, (960, 540), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
                bg = wb.astype(np.float32) * wm + bg * (1.0 - wm)
            cb = np.clip(hd_upgraded.astype(np.float32) * a_hand + bg * (1.0 - a_hand), 0, 255).astype(np.uint8)
            cb_mfsr_frames.append(cb)

    # Save upgraded zero-AI MFSR+Blue real-pixel video directly into repo media/<clip>.mp4!
    write_mp4(mfsr_hd_frames, repo_mp4, fps=fps, crf=20, preset="medium", keyint=True)
    print(f"[{tag}] upgraded real-pixel {media_rel} ({os.path.getsize(repo_mp4)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

    if run_kling:
        cond_frames = mfsr_hd_frames if is_mono else cb_mfsr_frames
        for ci, (a, b, pad, ua, ub) in enumerate(specs):
            ch_fs = [cond_frames[i] for i in range(a, b)]
            for p_idx in range(pad):
                ch_fs.append(cond_frames[max(a, b - 2 - p_idx)])
            write_mp4(ch_fs, cdir + f"c{ci}_720p.mp4", fps=fps, crf=15, preset="fast", keyint=False, scale_to=(1280, 720))
        print(f"[{tag}] wrote {len(specs)} Kling conditioning chunks ({'direct MFSR' if is_mono else 'CleanBoard+MFSR'})", flush=True)

    open(mfsr_done_flag, "w").write("ok\n")
    return specs

def submit_and_poll_all(all_specs, selected_clips):
    reqs = json.load(open(REQ_FILE)) if os.path.exists(REQ_FILE) else {}
    import threading
    rlock = threading.Lock()

    jobs = []
    for tag, media_rel, fps, is_mono, run_kling in selected_clips:
        if not run_kling: continue
        for ci in range(len(all_specs[tag])):
            key = f"{tag}_c{ci}"
            jobs.append((key, tag, ci, is_mono))

    missing = [j for j in jobs if j[0] not in reqs]
    if missing:
        print(f"Uploading reference stills ({len(missing)} chunks to submit)...", flush=True)
        need_marg = any(not j[3] for j in missing)
        need_tom  = any(j[3] for j in missing)
        url_marg = fal_client.upload_file(REF_MARG) if need_marg else None
        url_tom  = fal_client.upload_file(REF_TOM)  if need_tom  else None

        def submit_one(item):
            key, tag, ci, is_mono = item
            vpath = WORK + f"{tag}/c{ci}_720p.mp4"
            vurl = fal_client.upload_file(vpath)
            handler = fal_client.submit(MODEL, arguments={
                "video_url": vurl,
                "image_urls": [url_tom if is_mono else url_marg],
                "prompt": PROMPT_TOM if is_mono else PROMPT_MARG,
                "keep_audio": False,
            })
            with rlock:
                reqs[key] = {"request_id": handler.request_id, "downloaded": False, "tag": tag, "ci": ci}
                json.dump(reqs, open(REQ_FILE, "w"), indent=2)
            print(f"  [submitted] {key} -> {handler.request_id}", flush=True)

        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(submit_one, missing))
    else:
        print(f"All {len(jobs)} selected Kling chunks already submitted in {REQ_FILE}", flush=True)

    # Poll until all downloaded
    t0 = time.time()
    last_line = ""
    while True:
        done_n, prog_n, q_n, err_n = 0, 0, 0, 0
        pending_keys = []
        for key, tag, ci, _ in jobs:
            dst = WORK + f"{tag}/kling_c{ci}.mp4"
            if reqs[key].get("downloaded") and os.path.exists(dst) and os.path.getsize(dst) > 100_000:
                done_n += 1
            else:
                pending_keys.append((key, tag, ci, dst))

        if not pending_keys:
            print(f"[{time.time()-t0:5.0f}s] ALL {len(jobs)}/{len(jobs)} Kling chunks downloaded!", flush=True)
            break

        def check_one(item):
            key, tag, ci, dst = item
            rid = reqs[key]["request_id"]
            try:
                st = fal_client.status(MODEL, rid, with_logs=False)
                cls = type(st).__name__
                if cls == "Completed":
                    res = fal_client.result(MODEL, rid)
                    urllib.request.urlretrieve(res["video"]["url"], dst)
                    with rlock:
                        reqs[key]["downloaded"] = True
                        json.dump(reqs, open(REQ_FILE, "w"), indent=2)
                    print(f"  [{time.time()-t0:5.0f}s] downloaded {key} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
                    return "done"
                elif cls == "InProgress":
                    return "prog"
                elif cls == "Queued":
                    return "q"
                else:
                    return f"other:{cls}"
            except Exception as e:
                print(f"  [warn] {key} poll error: {e}", flush=True)
                return "err"

        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            res_list = list(ex.map(check_one, pending_keys))
        for r in res_list:
            if r == "done": done_n += 1
            elif r == "prog": prog_n += 1
            elif r == "q": q_n += 1
            else: err_n += 1

        line = f"[{time.time()-t0:5.0f}s] done={done_n}/{len(jobs)} | in_progress={prog_n} | queued={q_n} | err={err_n}"
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if done_n >= len(jobs):
            break
        time.sleep(20)

def load_with_fps(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or not np.isfinite(fps):
        fps = 24.0
    out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    cap.release()
    return out, float(fps)

def sample_chunk_at(src960, k_float):
    k_c = float(np.clip(k_float, 0.0, len(src960) - 1.0))
    i0 = int(np.floor(k_c))
    i1 = min(len(src960) - 1, i0 + 1)
    a = k_c - i0
    return src960[i0] * (1.0 - a) + src960[i1] * a

def fit_smooth_alignment(cin_gray, ckl_gray, sm, src_fps, kl_fps, chunk_name=""):
    T_in, T_kl = len(cin_gray), len(ckl_gray)
    ratio = float(kl_fps) / float(src_fps)
    min_d = np.array([np.abs(cin_gray[j + 1] - cin_gray[j])[sm[j] | sm[j + 1]].mean() if (sm[j] | sm[j + 1]).any() else 0.0 for j in range(T_in - 1)])
    k_dil = np.ones((21, 21), np.uint8)
    mkl_d = []
    for k in range(T_kl - 1):
        j_ap = min(T_in - 1, int(round(k / ratio)))
        roi = cv2.dilate(sm[j_ap].astype(np.uint8), k_dil) > 0
        mkl_d.append(np.abs(ckl_gray[k + 1] - ckl_gray[k])[roi].mean() if roi.any() else 0.0)
    mkl_d = np.array(mkl_d)
    if min_d.std() < 1e-4 or mkl_d.std() < 1e-4:
        return np.clip(np.arange(T_in, dtype=np.float64) * ratio + 1.5, 0.0, T_kl - 1.0)
    min_n = (min_d - min_d.mean()) / (min_d.std() + 1e-6)
    mkl_n = (mkl_d - mkl_d.mean()) / (mkl_d.std() + 1e-6)

    offs = np.linspace(-2.0, 6.0, 33)
    N_m, M = T_in - 1, len(offs)
    S_mot = np.zeros((N_m, M), dtype=np.float32)
    win = 15
    for j in range(N_m):
        j0, j1 = max(0, j - win), min(N_m, j + win + 1)
        js_all = np.arange(j0, j1, dtype=np.float64)
        for oi, off in enumerate(offs):
            ks = js_all * ratio + off
            valid = (ks >= 0.0) & (ks <= T_kl - 2.0)
            if valid.sum() < 10: continue
            seg_in = min_n[j0:j1][valid]
            if seg_in.std() < 0.2: continue
            seg_in = (seg_in - seg_in.mean()) / (seg_in.std() + 1e-6)
            seg_kl = np.interp(ks[valid], np.arange(T_kl - 1), mkl_n)
            sd = seg_kl.std()
            if sd < 1e-4: continue
            S_mot[j, oi] = float(np.mean(seg_in * (seg_kl - seg_kl.mean()) / sd))

    dp = np.full((N_m, M), -1e9, dtype=np.float64)
    ptr = np.zeros((N_m, M), dtype=np.int32)
    dp[0] = S_mot[0] - 0.02 * (offs - 1.5) ** 2
    for j in range(1, N_m):
        for oi in range(M):
            lo, hi = max(0, oi - 1), min(M - 1, oi + 1)
            best_v, best_p = -1e9, oi
            for pi in range(lo, hi + 1):
                step = offs[oi] - offs[pi]
                v = dp[j - 1, pi] - 1.5 * (step ** 2)
                if v > best_v:
                    best_v, best_p = v, pi
            dp[j, oi] = best_v + S_mot[j, oi] - 0.005 * (offs[oi] - 1.8) ** 2
            ptr[j, oi] = best_p

    path = np.zeros(N_m, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for j in range(N_m - 2, -1, -1):
        path[j] = ptr[j + 1, path[j + 1]]

    k_off_s = cv2.GaussianBlur(offs[path].astype(np.float32).reshape(1, -1), (0, 0), 8.0).ravel()
    k_of_j = np.arange(T_in, dtype=np.float64) * ratio + np.append(k_off_s, k_off_s[-1])
    k_of_j = np.clip(k_of_j, 0.0, T_kl - 1.0)
    k_of_j = np.maximum.accumulate(k_of_j)

    k_naive = np.clip(np.arange(N_m, dtype=np.float64) * ratio, 0, T_kl - 2)
    c_before = float(np.corrcoef(min_n, np.interp(k_naive, np.arange(T_kl - 1), mkl_n))[0, 1])
    c_after  = float(np.corrcoef(min_n, np.interp(k_of_j[:N_m], np.arange(T_kl - 1), mkl_n))[0, 1])
    mkl_w = np.interp(k_of_j[:N_m], np.arange(T_kl - 1), mkl_n)
    best_res = max(
        (float(np.corrcoef(min_n, np.interp(np.clip(np.arange(N_m) + lag, 0, N_m - 1), np.arange(N_m), mkl_w))[0, 1]), lag)
        for lag in np.linspace(-4, 4, 33)
    )
    print(f"    [{chunk_name}] kf={T_kl}f@{kl_fps:.2f}fps (ratio={ratio:.4f}) | sync corr: {c_before:.3f} -> {c_after:.3f} (residual lag={best_res[1]:+.2f}f)", flush=True)
    return k_of_j

def render_tom_artifacts(tom_data):
    """Render <ART>/tom_kling_audit.jpg (4x4 sheet at 20/45/70/92%) and <ART>/tom_kling_gimbal_demo.mp4."""
    def hand_crop_tag(im, hm, lbl, draw_sam=False):
        ys, xs = np.where(hm)
        cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) > 50 else (480.0, 270.0)
        cw, ch = 360, 202
        x0 = int(round(np.clip(cx - cw / 2, 0, 960 - cw)))
        y0 = int(round(np.clip(cy - ch / 2, 0, 540 - ch)))
        t = im[y0:y0 + ch, x0:x0 + cw].copy()
        if draw_sam:
            cnts, _ = cv2.findContours(hm[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cnts, -1, (0, 255, 255), 1)
        t = cv2.resize(t, (480, 270), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, lbl, (8, 22), 0, 0.54, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, lbl, (8, 22), 0, 0.54, (0, 255, 255), 1, cv2.LINE_AA)
        return t

    audit_rows = []
    for tag in ("tom1", "tom2"):
        if tag not in tom_data: continue
        hd_fs, ai_fs, hand_ms, _fps = tom_data[tag]
        N = len(hd_fs)
        fs_idx = [int(round(f * (N - 1))) for f in (0.20, 0.45, 0.70, 0.92)]
        r_real = [hand_crop_tag(hd_fs[i], hand_ms[i], f"{tag} MFSR Real f={i} ({i/30:.1f}s)", False) for i in fs_idx]
        r_ai   = [hand_crop_tag(ai_fs[i], hand_ms[i], f"{tag} Kling AI + SAM2 f={i} ({i/30:.1f}s)", True) for i in fs_idx]
        audit_rows.append(np.hstack(r_real))
        audit_rows.append(np.hstack(r_ai))

    if audit_rows:
        audit_path = ART + "tom_kling_audit.jpg"
        cv2.imwrite(audit_path, np.vstack(audit_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", audit_path, flush=True)

    # Render 100% Neck-Lock Gimbal + Clean Board side-by-side demo for tom1 (16.73s @ 30fps)
    if "tom1" in tom_data:
        hd_fs, ai_fs, hand_ms, fps = tom_data["tom1"]
        N = len(hd_fs)
        P = json.load(open("/tmp/sam/tom1_v3.json"))["p"]
        tex_bgr, tex_mask, T_t2p = build_board_texture(is_mono=True)
        k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        W, H = 640, 360
        target_len = min(W * 0.64, H * 1.65)
        u_anchor = 0.60
        out_x, out_y = W * 0.5, H * 0.46

        Hs = []
        last_H = None
        for i in range(N):
            row = P[i]
            if row and (row[8] if len(row) > 8 else 1.0) >= 0.35:
                last_H = H_from_row(row, 0.067, 0.083)
            Hs.append(last_H)
        for i in range(N - 1, -1, -1):
            if Hs[i] is None and i + 1 < N:
                Hs[i] = Hs[i + 1]

        nosound = WORK + "tom_kling_gimbal_demo_nosound.mp4"
        demo_mp4 = ART + "tom_kling_gimbal_demo.mp4"
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W*2}x{H}", "-r", f"{fps:.3f}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", nosound
        ], stdin=subprocess.PIPE)

        for i in range(N):
            hm = cv2.morphologyEx(hand_ms[i].astype(np.uint8), cv2.MORPH_CLOSE, k11) > 0
            a_hand = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.0)[..., None]

            bg = np.zeros((540, 960, 3), dtype=np.float32)
            if Hs[i] is not None:
                M_warp = Hs[i] @ T_t2p
                wb = cv2.warpPerspective(tex_bgr, M_warp, (960, 540), flags=cv2.INTER_LINEAR)
                wm = cv2.warpPerspective(tex_mask, M_warp, (960, 540), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
                bg = wb.astype(np.float32) * wm

            cb_real = np.clip(hd_fs[i].astype(np.float32) * a_hand + bg * (1.0 - a_hand), 0, 255).astype(np.uint8)
            cb_ai   = np.clip(ai_fs[i].astype(np.float32) * a_hand + bg * (1.0 - a_hand), 0, 255).astype(np.uint8)

            p = P[i]
            nm = np.array([0.5 * (p[0] + p[2]), 0.5 * (p[1] + p[3])])
            fm = np.array([0.5 * (p[4] + p[6]), 0.5 * (p[5] + p[7])])
            dx, dy = fm[0] - nm[0], fm[1] - nm[1]
            L = max(40.0, np.hypot(dx, dy))
            ang = np.arctan2(dy, dx)
            rot = (np.pi if dx < 0 else 0.0) - ang
            while rot > np.pi: rot -= 2 * np.pi
            while rot < -np.pi: rot += 2 * np.pi
            sc = target_len / L
            sx, sy = nm[0] + dx * u_anchor, nm[1] + dy * u_anchor
            c, s = np.cos(rot) * sc, np.sin(rot) * sc
            M = np.array([
                [ c, -s, out_x - (c * sx - s * sy)],
                [ s,  c, out_y - (s * sx + c * sy)]
            ], dtype=np.float64)

            left  = cv2.warpAffine(cb_real, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            right = cv2.warpAffine(cb_ai,   M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

            cv2.putText(left,  f"Gimbal + Clean Board (Real MFSR {i/fps:.1f}s)", (10, 24), 0, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(left,  f"Gimbal + Clean Board (Real MFSR {i/fps:.1f}s)", (10, 24), 0, 0.52, (200, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(right, f"Gimbal + Clean Board (Kling AI {i/fps:.1f}s)", (10, 24), 0, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(right, f"Gimbal + Clean Board (Kling AI {i/fps:.1f}s)", (10, 24), 0, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
            ff.stdin.write(np.hstack([left, right]).tobytes())

        ff.stdin.close(); ff.wait()
        audio_src = REPO + "media/tom_mix.mp3"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", nosound,
            "-ss", "9.5", "-t", f"{N/fps:.3f}", "-i", audio_src,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
            "-shortest", "-movflags", "+faststart", demo_mp4
        ], check=True)
        print(f"wrote {demo_mp4} ({os.path.getsize(demo_mp4)/1e6:.2f} MB)", flush=True)

def stitch_all(all_specs, selected_clips):
    k3 = np.ones((3, 3), np.uint8)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    audit_tiles = []
    tom_data = {}

    for tag, media_rel, fps, is_mono, run_kling in selected_clips:
        repo_mp4 = REPO + media_rel
        ai_rel = media_rel.replace(".mp4", "_ai.mp4")
        ai_mp4 = REPO + ai_rel
        hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all(f"/tmp/sam/{tag}_sam.mp4")]
        N = len(hand_ms)

        if run_kling:
            print(f"[{tag}] stitching {len(all_specs[tag])} chunks -> {ai_rel}...", flush=True)
            hd_fs = load_all(repo_mp4)
            cdir = WORK + tag + "/"
            kling_stitched = [None] * N
            for ci, (a, b, pad, ua, ub) in enumerate(all_specs[tag]):
                kf, kf_fps = load_with_fps(cdir + f"kling_c{ci}.mp4")
                s960 = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for f in kf]
                cin_fs = load_all(cdir + f"c{ci}_720p.mp4")
                n_real = b - a
                cin_g = np.stack([cv2.cvtColor(cv2.resize(cin_fs[i], (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in range(n_real)])
                ckl_g = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf])
                sm_480 = np.stack([cv2.resize(hand_ms[a + i].astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for i in range(n_real)])
                k_of_j = fit_smooth_alignment(cin_g, ckl_g, sm_480, fps, kf_fps, f"{tag}_c{ci}")
                for fi in range(ua, ub):
                    kling_stitched[fi] = np.clip(sample_chunk_at(s960, float(k_of_j[fi - a])), 0, 255).astype(np.uint8)

            ai_fs = []
            for i in range(N):
                hm_c = cv2.morphologyEx(hand_ms[i].astype(np.uint8), cv2.MORPH_CLOSE, k11)
                hm_d = cv2.dilate(hm_c, k3) > 0
                a_k = cv2.GaussianBlur(hm_d.astype(np.float32), (0, 0), 1.0)[..., None]
                mk = np.clip(kling_stitched[i].astype(np.float32) * a_k + hd_fs[i].astype(np.float32) * (1.0 - a_k), 0, 255).astype(np.uint8)
                ai_fs.append(mk)

            assert len(ai_fs) == N
            write_mp4(ai_fs, ai_mp4, fps=fps, crf=21, preset="medium", keyint=True)
            print(f"[{tag}] wrote {ai_mp4} ({len(ai_fs)}f @ {fps:.0f}fps, {os.path.getsize(ai_mp4)/1e6:.2f} MB)", flush=True)
            mid_real = hd_fs[N // 2]
            mid_ai = ai_fs[N // 2]
            if tag in ("tom1", "tom2"):
                tom_data[tag] = (hd_fs, ai_fs, hand_ms, fps)
        else:
            cap_r = cv2.VideoCapture(repo_mp4); cap_r.set(cv2.CAP_PROP_POS_FRAMES, N // 2); _, mid_real = cap_r.read(); cap_r.release()
            cap_a = cv2.VideoCapture(ai_mp4);   cap_a.set(cv2.CAP_PROP_POS_FRAMES, N // 2); _, mid_ai   = cap_a.read(); cap_a.release()

        # Build zoomed hand A/B tile (MFSR Real vs Kling AI + yellow SAM2 outline)
        hm = hand_ms[N // 2]
        ys, xs = np.where(hm)
        cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) > 50 else (480.0, 270.0)
        cw, ch = 360, 200
        x0 = int(round(np.clip(cx - cw / 2, 0, 960 - cw)))
        y0 = int(round(np.clip(cy - ch / 2, 0, 540 - ch)))
        t_r = cv2.resize(mid_real[y0:y0 + ch, x0:x0 + cw], (320, 180), interpolation=cv2.INTER_CUBIC)
        t_a = mid_ai[y0:y0 + ch, x0:x0 + cw].copy()
        cnts, _ = cv2.findContours(hm[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t_a, cnts, -1, (0, 255, 255), 1)
        t_a = cv2.resize(t_a, (320, 180), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t_r, f"{tag} MFSR Real", (6, 18), 0, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t_r, f"{tag} MFSR Real", (6, 18), 0, 0.48, (200, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(t_a, f"{tag} Kling AI + SAM2", (6, 18), 0, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t_a, f"{tag} Kling AI + SAM2", (6, 18), 0, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        audit_tiles.append(np.hstack([t_r, t_a]))

    if tom_data:
        render_tom_artifacts(tom_data)

    if len(selected_clips) == len(CLIPS):
        grid = np.vstack([np.hstack(audit_tiles[0:3]), np.hstack(audit_tiles[3:6]), np.hstack(audit_tiles[6:9])])
        audit_path = ART + "all9_kling_audit.jpg"
        cv2.imwrite(audit_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", audit_path, flush=True)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--stitch", action="store_true")
    ap.add_argument("--clips", type=str, default="", help="Comma-separated clip tags (e.g. tom1,tom2)")
    args = ap.parse_args()
    if not (args.all or args.prep or args.submit or args.stitch):
        args.all = True

    if args.clips:
        wanted = set(x.strip() for x in args.clips.split(",") if x.strip())
        selected_clips = [c for c in CLIPS if c[0] in wanted]
    else:
        selected_clips = list(CLIPS)
    print(f"Selected clips: {[c[0] for c in selected_clips]}", flush=True)

    all_specs = {}
    for tag, media_rel, fps, is_mono, run_kling in selected_clips:
        if args.all or args.prep:
            all_specs[tag] = prep_clip(tag, media_rel, fps, is_mono, run_kling)
        else:
            N = len(json.load(open(f"/tmp/sam/{tag}_v3.json"))["p"])
            all_specs[tag] = plan_chunks(N, fps)

    if args.all or args.submit:
        submit_and_poll_all(all_specs, selected_clips)
    if args.all or args.stitch:
        stitch_all(all_specs, selected_clips)

if __name__ == "__main__":
    main()
