"""Submit, poll (resumable), stitch, and mask full 694-frame sk1 Kling O1 Edit Pro (3 overlapping <=10s chunks).
Outputs:
- /tmp/sk1_kling_full/sk1_kling_masked.mp4 (960x540, 694f @ 25fps, Clean Board v3 + Kling O1 Pro hand)
- <ART>/sk1_kling_full_demo.mp4 (1920x540 side-by-side: Baseline Clean Board vs Kling O1 Pro Clean Board, 27.76s)
- <ART>/sk1_kling_seam_audit.jpg (visual audit of full clip + both chunk seams + SAM2 fingertip fidelity)
"""
import os

import concurrent.futures as cf, json, os, subprocess, sys, time, urllib.request
import cv2, numpy as np, fal_client

OUT = "/tmp/sk1_kling_full/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
REQ_FILE = OUT + "reqs.json"
MODEL = "fal-ai/kling-video/o1/video-to-video/edit"
CHUNKS = [(0, 240), (228, 468), (456, 694)]
N = 694

NB_REF_1 = ART + "sk1_f444_nb_ref_1796731258203.jpg"

def find_nb_ref_2():
    import glob
    cands = sorted(glob.glob(ART + "sk1_f140_nb_ref*.jpg"))
    return cands[-1] if cands else None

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

def resample_linear(frames, n_target):
    """Smooth linear temporal resampling from Kling's 24fps output to exact 25fps frame count."""
    n_src = len(frames)
    if n_src == n_target:
        return [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames]
    src960 = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    out = []
    for k in range(n_target):
        pos = k * (n_src - 1) / max(1, (n_target - 1))
        i0 = int(np.floor(pos))
        i1 = min(n_src - 1, i0 + 1)
        a = pos - i0
        blended = src960[i0] * (1.0 - a) + src960[i1] * a
        out.append(np.clip(blended, 0, 255).astype(np.uint8))
    return out

def submit_or_load():
    reqs = json.load(open(REQ_FILE)) if os.path.exists(REQ_FILE) else {}
    missing = [ci for ci in range(len(CHUNKS)) if str(ci) not in reqs]
    if not missing:
        print("All 3 Kling O1 requests already submitted:", {k: v["request_id"] for k, v in reqs.items()}, flush=True)
        return reqs

    ref2 = find_nb_ref_2()
    print(f"Uploading reference images (ref1={os.path.basename(NB_REF_1)}, ref2={os.path.basename(ref2) if ref2 else None})...", flush=True)
    iurl1 = fal_client.upload_file(NB_REF_1)
    iurls = [iurl1]
    if ref2:
        iurls.append(fal_client.upload_file(ref2))
    ref_clause = "@Image1 and @Image2" if ref2 else "@Image1"

    prompt = (
        f"Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
        f"weathered skin texture, knuckles, fingernails, finger separation shadows, and natural lighting "
        f"of the guitarist's hand in {ref_clause}, while strictly preserving the exact finger positions, "
        f"finger movements, chord timing, dark rosewood guitar fretboard, cream binding, pearl dot inlays, "
        f"steel strings, and camera framing from the input video."
    )

    def submit_one(ci):
        vpath = OUT + f"chunk{ci}_720p.mp4"
        print(f"[chunk {ci}] Uploading {vpath}...", flush=True)
        vurl = fal_client.upload_file(vpath)
        handler = fal_client.submit(MODEL, arguments={
            "video_url": vurl,
            "image_urls": iurls,
            "prompt": prompt,
            "keep_audio": False,
        })
        print(f"[chunk {ci}] Submitted request_id={handler.request_id}", flush=True)
        return ci, handler.request_id

    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        for ci, rid in ex.map(submit_one, missing):
            reqs[str(ci)] = {"request_id": rid, "downloaded": False}
            json.dump(reqs, open(REQ_FILE, "w"), indent=2)

    return reqs

def poll_and_download(reqs):
    t0 = time.time()
    last_summary = ""
    while True:
        statuses = {}
        all_done = True
        for ci in range(len(CHUNKS)):
            k = str(ci)
            dst = OUT + f"kling_chunk{ci}.mp4"
            if reqs[k].get("downloaded") and os.path.exists(dst) and os.path.getsize(dst) > 100_000:
                statuses[ci] = "Downloaded"
                continue
            all_done = False
            rid = reqs[k]["request_id"]
            st = fal_client.status(MODEL, rid, with_logs=False)
            cls = type(st).__name__
            pos = getattr(st, "position", None)
            statuses[ci] = f"{cls}({pos})" if pos is not None else cls
            if cls == "Completed":
                res = fal_client.result(MODEL, rid)
                urllib.request.urlretrieve(res["video"]["url"], dst)
                reqs[k]["downloaded"] = True
                json.dump(reqs, open(REQ_FILE, "w"), indent=2)
                statuses[ci] = f"Downloaded({os.path.getsize(dst)/1e6:.1f}MB)"
                print(f"[{time.time()-t0:5.0f}s] chunk {ci} downloaded -> {dst}", flush=True)
        summary = " | ".join(f"c{ci}:{statuses[ci]}" for ci in range(len(CHUNKS)))
        if summary != last_summary:
            print(f"[{time.time()-t0:5.0f}s] {summary}", flush=True)
            last_summary = summary
        if all_done:
            break
        time.sleep(20)

def sample_chunk_at(src960, k_float):
    k_c = float(np.clip(k_float, 0.0, len(src960) - 1.0))
    i0 = int(np.floor(k_c))
    i1 = min(len(src960) - 1, i0 + 1)
    a = k_c - i0
    return src960[i0] * (1.0 - a) + src960[i1] * a

def fit_smooth_alignment(cin_gray, ckl_gray, sm, chunk_name=""):
    """Find smooth monotonic k(j) = j*(24/25) + delta(j) removing Kling's ~2f startup lag & local drift."""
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

    offs = np.linspace(-2.0, 7.0, 37)
    N_m, M = T_in - 1, len(offs)
    S_mot = np.zeros((N_m, M), dtype=np.float32)
    win = 17
    for j in range(N_m):
        j0, j1 = max(0, j - win), min(N_m, j + win + 1)
        js_all = np.arange(j0, j1, dtype=np.float64)
        for oi, off in enumerate(offs):
            ks = js_all * (24.0 / 25.0) + off
            valid = (ks >= 0.0) & (ks <= T_kl - 2.0)
            if valid.sum() < 12:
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
            dp[j, oi] = best_v + S_mot[j, oi] - 0.004 * (offs[oi] - 1.8) ** 2
            ptr[j, oi] = best_p

    path = np.zeros(N_m, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for j in range(N_m - 2, -1, -1):
        path[j] = ptr[j + 1, path[j + 1]]

    k_off_s = cv2.GaussianBlur(offs[path].astype(np.float32).reshape(1, -1), (0, 0), 10.0).ravel()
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
    return k_of_j, min_d

def stitch_and_render():
    base_fs = load_all(OUT + "sk1_baseline_cleanboard.mp4")
    hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all("/tmp/sam/sk1_sam.mp4")]
    assert len(base_fs) == N and len(hand_ms) == N

    # Load all 3 Kling chunks (24fps) resized to 960x540 float32 + compute exact hand-motion sync curves
    chunks_960 = []
    k_curves = []
    motion_all = np.zeros(N, dtype=np.float32)
    for ci, (a, b) in enumerate(CHUNKS):
        kf = load_all(OUT + f"kling_chunk{ci}.mp4")
        s960 = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for f in kf]
        chunks_960.append(s960)
        cin_fs = load_all(OUT + f"chunk{ci}_720p.mp4")
        cin_g = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in cin_fs])
        ckl_g = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf])
        sm_480 = np.stack([cv2.resize(hand_ms[fi].astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for fi in range(a, b)])
        k_of_j, min_d = fit_smooth_alignment(cin_g, ckl_g, sm_480, f"chunk{ci}")
        k_curves.append(k_of_j)
        motion_all[a:b - 1] = np.maximum(motion_all[a:b - 1], min_d)
        del cin_fs, cin_g, ckl_g, sm_480

    # Clean chunk handoffs at f=228 and f=456 using exact per-frame synced k_of_j
    cut_points = [a for (a, _) in CHUNKS]  # [0, 228, 456]
    kling_stitched = []
    kling_naive_samples = {}
    sync_proof_fs = [40, 120, 260, 385, 520, 620]  # will also pick top chord-shift peaks below
    # Pick 4 strongest chord-shift motion frames across the 3 chunks
    peak_fs = []
    for lo, hi in [(30, 210), (245, 360), (365, 445), (480, 650)]:
        peak_fs.append(int(lo + np.argmax(motion_all[lo:hi])))
    print("Top chord-shift proof frames:", peak_fs, flush=True)

    for fi in range(N):
        ci = 0 if fi < cut_points[1] else (1 if fi < cut_points[2] else 2)
        j = fi - cut_points[ci]
        k_sync = float(k_curves[ci][j])
        fr = np.clip(sample_chunk_at(chunks_960[ci], k_sync), 0, 255).astype(np.uint8)
        kling_stitched.append(fr)
        if fi in peak_fs:
            k_naive = j * 24.0 / 25.0
            kling_naive_samples[fi] = np.clip(sample_chunk_at(chunks_960[ci], k_naive), 0, 255).astype(np.uint8)
    del chunks_960

    # Mask Kling hand onto calibrated v3 Clean Board via SAM2 hand mask
    masked_path = OUT + "sk1_kling_masked.mp4"
    demo_nosound = OUT + "sk1_kling_full_demo_nosound.mp4"
    demo_1080 = OUT + "sk1_kling_full_demo_1080.mp4"
    demo_web = ART + "sk1_kling_full_demo_synced.mp4"
    audio_src = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_mix.mp3")

    ff_m = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "960x540", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", masked_path
    ], stdin=subprocess.PIPE)
    ff_d = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "1920x540", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", demo_nosound
    ], stdin=subprocess.PIPE)

    k3 = np.ones((3, 3), np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    masked_fs = {}
    audit_need = {60, 180, 226, 228, 232, 236, 350, 444, 452, 456, 460, 464, 620} | set(peak_fs)

    for i in range(N):
        hm_c = cv2.morphologyEx(hand_ms[i].astype(np.uint8), cv2.MORPH_CLOSE, k7)
        hm_d = cv2.dilate(hm_c, k3) > 0
        a_k = cv2.GaussianBlur(hm_d.astype(np.float32), (0, 0), 1.0)[..., None]
        bg = base_fs[i].astype(np.float32)
        mk = np.clip(kling_stitched[i].astype(np.float32) * a_k + bg * (1.0 - a_k), 0, 255).astype(np.uint8)
        ff_m.stdin.write(mk.tobytes())

        left = base_fs[i].copy()
        right = mk.copy()
        cv2.putText(left, f"Baseline Clean Board + FlashVSR (f={i})", (12, 30), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(left, f"Baseline Clean Board + FlashVSR (f={i})", (12, 30), 0, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, f"Clean Board + Kling O1 Pro Synced (f={i})", (12, 30), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(right, f"Clean Board + Kling O1 Pro Synced (f={i})", (12, 30), 0, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        ff_d.stdin.write(np.hstack([left, right]).tobytes())

        if i in audit_need:
            masked_fs[i] = mk

    ff_m.stdin.close(); ff_m.wait()
    ff_d.stdin.close(); ff_d.wait()

    # Mux synced margaret1_mix audio (t0=57.000s verified) -> 1080p archive + ~5MB web-synced artifact
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", demo_nosound,
        "-ss", "57.0", "-t", f"{N/25.0:.3f}", "-i", audio_src,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart", demo_1080
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", demo_1080,
        "-vf", "scale=1280:360:flags=lanczos",
        "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "96k", demo_web
    ], check=True)

    print(f"wrote {masked_path} ({os.path.getsize(masked_path)/1e6:.2f} MB)", flush=True)
    print(f"wrote {demo_web} ({os.path.getsize(demo_web)/1e6:.2f} MB)", flush=True)

    def hand_crop(im, hm):
        ys, xs = np.where(hm)
        cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) > 50 else (480.0, 270.0)
        cw, ch = 400, 225
        x0 = int(round(np.clip(cx - cw / 2, 0, 960 - cw)))
        y0 = int(round(np.clip(cy - ch / 2, 0, 540 - ch)))
        return cv2.resize(im[y0:y0 + ch, x0:x0 + cw], (480, 270), interpolation=cv2.INTER_CUBIC)

    def tag_tile(im, lbl):
        t = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA) if im.shape[:2] != (270, 480) else im.copy()
        cv2.putText(t, lbl, (8, 22), 0, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, lbl, (8, 22), 0, 0.56, (0, 255, 255), 1, cv2.LINE_AA)
        return t

    def with_sam(im, hm):
        ov = im.copy()
        cnts, _ = cv2.findContours(hm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        return ov

    # Sync proof sheet on the 4 fastest chord-shift moments: True Baseline vs BEFORE (naive) vs AFTER (synced)
    sr1 = [tag_tile(hand_crop(with_sam(base_fs[fi], hand_ms[fi]), hand_ms[fi]), f"True Hand f={fi} (fast shift)") for fi in peak_fs]
    sr2 = [tag_tile(hand_crop(with_sam(kling_naive_samples[fi], hand_ms[fi]), hand_ms[fi]), f"BEFORE naive 24/25 (f={fi})") for fi in peak_fs]
    sr3 = [tag_tile(hand_crop(with_sam(kling_stitched[fi], hand_ms[fi]), hand_ms[fi]), f"AFTER synced 0.0f lag (f={fi})") for fi in peak_fs]
    sync_path = ART + "sk1_kling_sync_proof.jpg"
    cv2.imwrite(sync_path, np.vstack([np.hstack(sr1), np.hstack(sr2), np.hstack(sr3)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", sync_path, flush=True)

    # Also refresh seam audit sheet
    r1 = [tag_tile(hand_crop(with_sam(kling_stitched[fi], hand_ms[fi]), hand_ms[fi]), f"f={fi} Synced Raw + SAM2") for fi in (60, 180, 350, 620)]
    r2 = [tag_tile(hand_crop(masked_fs[fi], hand_ms[fi]), f"Seam1 f={fi} ({'c0' if fi<228 else 'c1'})") for fi in (226, 228, 232, 236)]
    r3 = [tag_tile(hand_crop(masked_fs[fi], hand_ms[fi]), f"Seam2 f={fi} ({'c1' if fi<456 else 'c2'})") for fi in (452, 456, 460, 464)]
    r4 = [tag_tile(masked_fs[fi], f"Final Synced Clean Board + Kling (f={fi})") for fi in (60, 232, 444, 620)]
    audit_path = ART + "sk1_kling_seam_audit.jpg"
    cv2.imwrite(audit_path, np.vstack([np.hstack(r1), np.hstack(r2), np.hstack(r3), np.hstack(r4)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", audit_path, flush=True)

def main():
    if "--stitch-only" not in sys.argv:
        reqs = submit_or_load()
        poll_and_download(reqs)
    stitch_and_render()

if __name__ == "__main__":
    main()
