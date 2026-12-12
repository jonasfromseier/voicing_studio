"""Generate 2 short (~4s) Kling O1 Edit Pro tail chunks for sk1 (0:21.4..0:27.8),
splice with existing 0..227 (c0), 228..424 (c1), and 425..539 (already-paid 5.0s shootout chunk),
run automatic DP hand-motion sync on all 5 segments, and render:
- /tmp/sk1_kling_full/sk1_kling_v2_cleanboard.mp4 (960x540, Clean Board + Kling hand)
- /tmp/sk1_kling_full/sk1_kling_v2_hdswap.mp4 (960x540, margaret1_hd_w1 with Kling hand inside SAM2 mask, for live app)
- <ART>/sk1_kling_v2_demo.mp4 (~5MB 1280x360 side-by-side with synced audio)
- <ART>/sk1_kling_v2_audit.jpg (dense 0:16..0:27.5 visual audit)
"""
import os

import concurrent.futures as cf, json, os, subprocess, sys, time, urllib.request
import cv2, numpy as np, fal_client

OUT = "/tmp/sk1_kling_full/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
REQ_FILE = OUT + "tail_reqs.json"
MODEL = "fal-ai/kling-video/o1/video-to-video/edit"
NB_REF = ART + "sk1_f444_nb_ref_1796731258203.jpg"
N = 694

# Two short tail chunks (<4.1s each) to eliminate 9.6s temporal drift
TAIL_SPECS = {
    "tailA": (535, 635, 0),   # 100f = 4.00s (we use 540..621, discarding last 14f)
    "tailB": (618, 694, 20),  # 76f + 20f mirrored tail = 96f = 3.84s (we use 622..693)
}

def load_all(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fs = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fs.append(f)
    cap.release()
    print(f"Loaded {path}: {len(fs)}f @ {fps:.2f}fps, shape={fs[0].shape if fs else None}", flush=True)
    return fs

def prep_tail_inputs():
    m3 = load_all(OUT + "sk1_m3_cleanboard.mp4")
    assert len(m3) == N
    for name, (a, b, mirror_pad) in TAIL_SPECS.items():
        dst = OUT + f"{name}_720p.mp4"
        if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
            print(f"{dst} already exists", flush=True)
            continue
        frames = [m3[i] for i in range(a, b)]
        for p in range(mirror_pad):
            idx = max(a, b - 2 - p)
            frames.append(m3[idx])
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "25", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst
        ], stdin=subprocess.PIPE)
        for fr in frames:
            ff.stdin.write(cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_CUBIC).tobytes())
        ff.stdin.close(); ff.wait()
        print(f"Prepared {dst}: {len(frames)}f ({len(frames)/25:.2f}s, {os.path.getsize(dst)/1e6:.2f} MB)", flush=True)

def submit_or_load():
    reqs = json.load(open(REQ_FILE)) if os.path.exists(REQ_FILE) else {}
    missing = [name for name in TAIL_SPECS if name not in reqs]
    if not missing:
        print("Tail requests already submitted:", {k: v["request_id"] for k, v in reqs.items()}, flush=True)
        return reqs

    print(f"Uploading single medium-shot ref: {os.path.basename(NB_REF)}", flush=True)
    iurl = fal_client.upload_file(NB_REF)
    prompt = (
        "Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
        "weathered skin texture, knuckles, fingernails, finger separation shadows, and natural lighting "
        "of the hand in @Image1, while strictly preserving the exact finger positions, finger movements, "
        "chord timing, dark rosewood guitar fretboard, cream binding, pearl dot inlays, steel strings, "
        "and camera framing from the input video."
    )

    def submit_one(name):
        vpath = OUT + f"{name}_720p.mp4"
        print(f"[{name}] Uploading {vpath}...", flush=True)
        vurl = fal_client.upload_file(vpath)
        handler = fal_client.submit(MODEL, arguments={
            "video_url": vurl,
            "image_urls": [iurl],
            "prompt": prompt,
            "keep_audio": False,
        })
        print(f"[{name}] Submitted request_id={handler.request_id}", flush=True)
        return name, handler.request_id

    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        for name, rid in ex.map(submit_one, missing):
            reqs[name] = {"request_id": rid, "downloaded": False}
            json.dump(reqs, open(REQ_FILE, "w"), indent=2)
    return reqs

def poll_and_download(reqs):
    t0 = time.time()
    last_summary = ""
    while True:
        statuses = {}
        all_done = True
        for name in TAIL_SPECS:
            dst = OUT + f"kling_{name}.mp4"
            if reqs[name].get("downloaded") and os.path.exists(dst) and os.path.getsize(dst) > 100_000:
                statuses[name] = "Downloaded"
                continue
            all_done = False
            rid = reqs[name]["request_id"]
            st = fal_client.status(MODEL, rid, with_logs=False)
            cls = type(st).__name__
            pos = getattr(st, "position", None)
            statuses[name] = f"{cls}({pos})" if pos is not None else cls
            if cls == "Completed":
                res = fal_client.result(MODEL, rid)
                urllib.request.urlretrieve(res["video"]["url"], dst)
                reqs[name]["downloaded"] = True
                json.dump(reqs, open(REQ_FILE, "w"), indent=2)
                statuses[name] = f"Downloaded({os.path.getsize(dst)/1e6:.1f}MB)"
                print(f"[{time.time()-t0:5.0f}s] {name} downloaded -> {dst}", flush=True)
        summary = " | ".join(f"{name}:{statuses[name]}" for name in TAIL_SPECS)
        if summary != last_summary:
            print(f"[{time.time()-t0:5.0f}s] {summary}", flush=True)
            last_summary = summary
        if all_done:
            break
        time.sleep(15)

def sample_chunk_at(src960, k_float):
    k_c = float(np.clip(k_float, 0.0, len(src960) - 1.0))
    i0 = int(np.floor(k_c))
    i1 = min(len(src960) - 1, i0 + 1)
    a = k_c - i0
    return src960[i0] * (1.0 - a) + src960[i1] * a

def fit_smooth_alignment(cin_gray, ckl_gray, sm, chunk_name=""):
    T_in, T_kl = len(cin_gray), len(ckl_gray)
    min_d = np.array([np.abs(cin_gray[j + 1] - cin_gray[j])[sm[j] | sm[j + 1]].mean() for j in range(T_in - 1)])
    k_dil = np.ones((21, 21), np.uint8)
    mkl_d = []
    for k in range(T_kl - 1):
        j_ap = min(T_in - 1, int(round(k * 25.0 / 24.0)))
        roi = cv2.dilate(sm[j_ap].astype(np.uint8), k_dil) > 0
        mkl_d.append(np.abs(ckl_gray[k + 1] - ckl_gray[k])[roi].mean())
    mkl_d = np.array(mkl_d)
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
            ks = js_all * (24.0 / 25.0) + off
            valid = (ks >= 0.0) & (ks <= T_kl - 2.0)
            if valid.sum() < 10:
                continue
            seg_in = min_n[j0:j1][valid]
            if seg_in.std() < 0.2:
                continue
            seg_in = (seg_in - seg_in.mean()) / (seg_in.std() + 1e-6)
            seg_kl = np.interp(ks[valid], np.arange(T_kl - 1), mkl_n)
            sd = seg_kl.std()
            if sd < 1e-4:
                continue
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
    k_of_j = np.arange(T_in, dtype=np.float64) * (24.0 / 25.0) + np.append(k_off_s, k_off_s[-1])
    k_of_j = np.clip(k_of_j, 0.0, T_kl - 1.0)
    k_of_j = np.maximum.accumulate(k_of_j)

    k_naive = np.clip(np.arange(N_m, dtype=np.float64) * (24.0 / 25.0), 0, T_kl - 2)
    c_before = float(np.corrcoef(min_n, np.interp(k_naive, np.arange(T_kl - 1), mkl_n))[0, 1])
    c_after = float(np.corrcoef(min_n, np.interp(k_of_j[:N_m], np.arange(T_kl - 1), mkl_n))[0, 1])
    mkl_w = np.interp(k_of_j[:N_m], np.arange(T_kl - 1), mkl_n)
    best_res = max(
        (float(np.corrcoef(min_n, np.interp(np.clip(np.arange(N_m) + lag, 0, N_m - 1), np.arange(N_m), mkl_w))[0, 1]), lag)
        for lag in np.linspace(-4, 4, 33)
    )
    print(f"  [{chunk_name}] sync corr: {c_before:.4f} -> {c_after:.4f} (residual lag={best_res[1]:+.2f}f)", flush=True)
    return k_of_j

def stitch_v2():
    base_fs = load_all(OUT + "sk1_baseline_cleanboard.mp4")
    hd_orig = load_all(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4"))
    hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all("/tmp/sam/sk1_sam.mp4")]
    assert len(base_fs) == N and len(hand_ms) == N and len(hd_orig) == N

    # 5 segments covering 0..693 with zero tail drift:
    # (name, kling_path, input_path, src_start_f, use_start_f, use_end_f_exclusive)
    segs = [
        ("c0",       OUT + "kling_chunk0.mp4",               OUT + "chunk0_720p.mp4",                  0,   0, 228),
        ("c1",       OUT + "kling_chunk1.mp4",               OUT + "chunk1_720p.mp4",                228, 228, 425),
        ("shoot5s",  "/tmp/hand_shootout/raw_kling_out.mp4", "/tmp/hand_shootout/input_kling_720p.mp4", 425, 425, 540),
        ("tailA",    OUT + "kling_tailA.mp4",                OUT + "tailA_720p.mp4",                 535, 540, 622),
        ("tailB",    OUT + "kling_tailB.mp4",                OUT + "tailB_720p.mp4",                 618, 622, 694),
    ]

    kling_stitched = [None] * N
    for name, kpath, ipath, a, u0, u1 in segs:
        kf = load_all(kpath)
        s960 = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for f in kf]
        cin_fs = load_all(ipath)
        # Only use real (non-mirrored) frames for alignment
        n_real = min(len(cin_fs), N - a)
        cin_g = np.stack([cv2.cvtColor(cv2.resize(cin_fs[i], (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in range(n_real)])
        ckl_g = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf])
        sm_480 = np.stack([cv2.resize(hand_ms[a + i].astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for i in range(n_real)])
        k_of_j = fit_smooth_alignment(cin_g, ckl_g, sm_480, f"{name}[{u0}..{u1-1}]")
        for fi in range(u0, u1):
            j = fi - a
            k_sync = float(k_of_j[j])
            kling_stitched[fi] = np.clip(sample_chunk_at(s960, k_sync), 0, 255).astype(np.uint8)
        del kf, s960, cin_fs, cin_g, ckl_g, sm_480

    # Render:
    # 1) sk1_kling_v2_cleanboard.mp4 (Clean Board + Kling hand)
    # 2) sk1_kling_v2_hdswap.mp4 (margaret1_hd_w1 with Kling hand inside SAM2 mask -> works with ALL live app modes!)
    # 3) sk1_kling_v2_demo.mp4 (~5MB 1280x360 side-by-side with synced audio)
    cb_path = OUT + "sk1_kling_v2_cleanboard.mp4"
    hd_swap_path = OUT + "sk1_kling_v2_hdswap.mp4"
    demo_nosound = OUT + "sk1_kling_v2_demo_nosound.mp4"
    demo_web = ART + "sk1_kling_v2_demo.mp4"
    audio_src = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_mix.mp3")

    ff_cb = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "960x540", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", cb_path
    ], stdin=subprocess.PIPE)
    ff_hd = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "960x540", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", hd_swap_path
    ], stdin=subprocess.PIPE)
    ff_d = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "1280x360", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", demo_nosound
    ], stdin=subprocess.PIPE)

    k3 = np.ones((3, 3), np.uint8)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    audit_fs = [400, 425, 438, 450, 465, 490, 515, 540, 570, 600, 635, 675]
    saved_cb = {}

    for i in range(N):
        # Close all interior SAM2 pinholes (even up to 10px like f=675) without bloating outer edges
        hm_c = cv2.morphologyEx(hand_ms[i].astype(np.uint8), cv2.MORPH_CLOSE, k11)
        hm_d = cv2.dilate(hm_c, k3) > 0
        a_k = cv2.GaussianBlur(hm_d.astype(np.float32), (0, 0), 1.0)[..., None]

        kl = kling_stitched[i].astype(np.float32)
        cb_mk = np.clip(kl * a_k + base_fs[i].astype(np.float32) * (1.0 - a_k), 0, 255).astype(np.uint8)
        hd_mk = np.clip(kl * a_k + hd_orig[i].astype(np.float32) * (1.0 - a_k), 0, 255).astype(np.uint8)

        ff_cb.stdin.write(cb_mk.tobytes())
        ff_hd.stdin.write(hd_mk.tobytes())

        left = cv2.resize(base_fs[i], (640, 360), interpolation=cv2.INTER_AREA)
        right = cv2.resize(cb_mk, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(left, f"Baseline Clean Board ({i/25:.1f}s)", (10, 24), 0, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(left, f"Baseline Clean Board ({i/25:.1f}s)", (10, 24), 0, 0.58, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(right, f"Kling O1 Pro v2 5s-Tail ({i/25:.1f}s)", (10, 24), 0, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(right, f"Kling O1 Pro v2 5s-Tail ({i/25:.1f}s)", (10, 24), 0, 0.58, (0, 255, 255), 1, cv2.LINE_AA)
        ff_d.stdin.write(np.hstack([left, right]).tobytes())

        if i in audit_fs:
            saved_cb[i] = cb_mk

    ff_cb.stdin.close(); ff_cb.wait()
    ff_hd.stdin.close(); ff_hd.wait()
    ff_d.stdin.close(); ff_d.wait()

    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", demo_nosound,
        "-ss", "57.0", "-t", f"{N/25.0:.3f}", "-i", audio_src,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
        "-shortest", "-movflags", "+faststart", demo_web
    ], check=True)

    print(f"wrote {cb_path} ({os.path.getsize(cb_path)/1e6:.2f} MB)", flush=True)
    print(f"wrote {hd_swap_path} ({os.path.getsize(hd_swap_path)/1e6:.2f} MB)", flush=True)
    print(f"wrote {demo_web} ({os.path.getsize(demo_web)/1e6:.2f} MB)", flush=True)

    # Dense 0:16..0:27.5 visual audit (exact same 12 timestamps as audit_17s_to_end.jpg!)
    def crop_tag(im, hm, lbl, draw_sam=False):
        ys, xs = np.where(hm)
        cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) > 50 else (480.0, 270.0)
        cw, ch = 360, 200
        x0 = int(round(np.clip(cx - cw / 2, 0, 960 - cw)))
        y0 = int(round(np.clip(cy - ch / 2, 0, 540 - ch)))
        t = im[y0:y0 + ch, x0:x0 + cw].copy()
        if draw_sam:
            cnts, _ = cv2.findContours(hm[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cnts, -1, (0, 255, 255), 1)
        cv2.putText(t, lbl, (6, 18), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, lbl, (6, 18), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return t

    rows = []
    for grp in [audit_fs[:6], audit_fs[6:]]:
        rows.append(np.hstack([crop_tag(base_fs[f], hand_ms[f], f"Base {f/25:.1f}s (f={f})") for f in grp]))
        rows.append(np.hstack([crop_tag(saved_cb[f], hand_ms[f], f"Kling v2 {f/25:.1f}s (f={f})", True) for f in grp]))
    audit_path = ART + "sk1_kling_v2_audit.jpg"
    cv2.imwrite(audit_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", audit_path, flush=True)

def main():
    if "--stitch-only" not in sys.argv:
        prep_tail_inputs()
        reqs = submit_or_load()
        poll_and_download(reqs)
    stitch_v2()

if __name__ == "__main__":
    main()
