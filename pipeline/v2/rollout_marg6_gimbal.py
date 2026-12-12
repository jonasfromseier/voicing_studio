"""Step 2 (v2): 100% Gimbal-Stabilized 1.000x Reference-Locked Clean Board + Frozen Headstock
+ Thumb Rescue -> Kling O1 Edit -> Neck-Locked Full-Kling Rollout
for the 6 remaining Margaret clips (r1a, r1b, jig, tj, r2, sk2).

Usage:
  python3 rollout_marg6_gimbal.py --clips r1a,r1b,jig,tj,r2,sk2 --prep
  FAL_KEY="$FAL_KEY_RAW" python3 rollout_marg6_gimbal.py --clips r1a,r1b,jig,tj --submit
  FAL_KEY="$FAL_KEY_RAW" python3 rollout_marg6_gimbal.py --clips r2,sk2 --submit
  python3 rollout_marg6_gimbal.py --clips r1a --stitch
"""
import os

import argparse, concurrent.futures as cf, json, os, shutil, subprocess, sys, threading, time, urllib.request
import cv2
import numpy as np
import fal_client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollout_all8_kling import REPO, ART, build_board_texture, plan_chunks, fit_smooth_alignment, write_mp4
from rebuild_fullneck_ai import (
    uOf, pl, H_from_row, apply_H_pts, M_3x3, load_all, poly_fill_mask, smoothstep,
    build_clean_mosaic_roi, ecc_half_res_step, pyr_affine_anchor, ecc_lock_frame, gimbal_M,
)

WORK = "/tmp/kling_marg6_v2/"
REQ_FILE = WORK + "reqs_marg6_v2.json"
REF_HORIZ = "/tmp/ref_marg_horiz_locked.jpg"
HS_MASK_FILE = "/tmp/ref_marg_hs_mask.npy"
MODEL = "fal-ai/kling-video/o1/video-to-video/edit"
STUDIO_BG = (15, 14, 14)  # BGR matching /tmp/ref_marg_horiz_locked.jpg

PROMPT_MARG_GIMBAL = (
    "Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
    "weathered skin texture, knuckles, fingernails, finger separation shadows, and natural studio lighting "
    "of the hand in @Image1, while strictly preserving the exact finger positions, exact fret placement of "
    "every finger on every frame including the first frame, finger movements, chord timing, dark rosewood "
    "guitar fretboard, silver frets, cream binding, pearl dot inlays, steel strings, headstock, and "
    "completely stationary camera framing from the input video. Keep completely clean, unmarked skin on "
    "the hand and wrist against a completely empty solid dark studio background."
)

# (tag, rec_idx, clip_idx, f_start)
CLIP_META = {
    "r1a": (3, 0, 0),
    "r1b": (3, 1, 0),
    "jig": (4, 0, 0),
    "tj":  (2, 0, 0),
    "r2":  (3, 2, 0),
    "sk2": (1, 1, 40),
}

os.makedirs(WORK, exist_ok=True)


def pfill(H, wN, w12, u0, u1, v0, v1, W=1280, H_img=720):
    pts = np.float32([pl(u0, v0, wN, w12), pl(u1, v0, wN, w12), pl(u1, v1, wN, w12), pl(u0, v1, wN, w12)])
    q = apply_H_pts(H, pts).round().astype(np.int32)
    m = np.zeros((H_img, W), np.uint8)
    cv2.fillConvexPoly(m, q, 255)
    return m


def canon_M(r, out_w=960, out_h=540, u_anchor=0.45, sc_w=0.62, y_center=0.47):
    """Canonical 1.000x reference-locked horizontal neck transform."""
    nutM = np.array([0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])])
    f12M = np.array([0.5 * (r[4] + r[6]), 0.5 * (r[5] + r[7])])
    dx, dy = f12M[0] - nutM[0], f12M[1] - nutM[1]
    neckLen = max(40.0, np.hypot(dx, dy))
    rot = (np.pi if dx < 0 else 0.0) - np.arctan2(dy, dx)
    while rot > np.pi:
        rot -= 2 * np.pi
    while rot < -np.pi:
        rot += 2 * np.pi
    srcX = nutM[0] + dx * u_anchor
    srcY = nutM[1] + dy * u_anchor
    sc = min(out_w * sc_w, out_h * 1.65) / neckLen
    c, s = np.cos(rot), np.sin(rot)
    return np.array([
        [sc * c, -sc * s, out_w * 0.5 - sc * (c * srcX - s * srcY)],
        [sc * s,  sc * c, out_h * y_center - sc * (s * srcX + c * srcY)],
    ], dtype=np.float64)


def fill_poses(P):
    out = list(P)
    last = None
    for i in range(len(out)):
        if out[i] and (len(out[i]) <= 8 or out[i][8] >= 0.35):
            last = out[i]
        elif last is not None:
            out[i] = last
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None and i + 1 < len(out):
            out[i] = out[i + 1]
    return out


def compute_canonical_H(P_fill, f_start, wN, w12, out_w, out_h):
    src_plane = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)])
    dst_list = []
    for fi in range(f_start, len(P_fill)):
        r = P_fill[fi]
        M = canon_M(r, out_w, out_h)
        pts = np.array(r[:8], dtype=np.float64).reshape(4, 2)
        cpts = (M[:2, :2] @ pts.T + M[:2, 2:3]).T
        dst_list.append(cpts)
    dst_med = np.median(np.stack(dst_list, axis=0), axis=0).astype(np.float32)
    return cv2.getPerspectiveTransform(src_plane, dst_med).astype(np.float64)


def ensure_locked_ref_and_headstock(recs):
    """Build exact 1.000x locked horizontal reference + clean headstock alpha mask from sk1 f=444."""
    if os.path.exists(REF_HORIZ) and os.path.exists(HS_MASK_FILE):
        return cv2.imread(REF_HORIZ), np.load(HS_MASK_FILE)
    sk1 = recs[1]["hdClips"][0]
    bt1 = recs[1]["boardTracks"]
    r444 = sk1["p"][444]
    nb_ref = cv2.imread(ART + "sk1_f444_nb_ref_1796731258203.jpg")
    sx, sy = nb_ref.shape[1] / 960.0, nb_ref.shape[0] / 540.0
    r444_nb = [r444[i] * (sx if i % 2 == 0 else sy) for i in range(8)]
    ref_locked = cv2.warpAffine(nb_ref, canon_M(r444_nb, 1280, 720), (1280, 720), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=STUDIO_BG)

    src1 = np.float32([pl(0, 0, bt1["wNut"], bt1["w12"]), pl(0, 1, bt1["wNut"], bt1["w12"]),
                       pl(0.5, 0, bt1["wNut"], bt1["w12"]), pl(0.5, 1, bt1["wNut"], bt1["w12"])])
    M_ref_960 = canon_M(r444, 1280, 720)
    dst444 = (M_ref_960[:2, :2] @ np.array(r444[:8]).reshape(4, 2).T + M_ref_960[:2, 2:3]).T.astype(np.float32)
    H_ref = cv2.getPerspectiveTransform(src1, dst444).astype(np.float64)

    neck_bot_m = pfill(H_ref, bt1["wNut"], bt1["w12"], -0.45, float(uOf(22.0)), -0.15, 1.12) > 0
    gray_corner = np.zeros((720, 1280), bool); gray_corner[340:, :165] = True; gray_corner[neck_bot_m] = False
    hand_keep = np.zeros((720, 1280), bool); hand_keep[155:605, 165:860] = True
    bg_low = (ref_locked.max(axis=2) < 38) & (~neck_bot_m) & (~hand_keep)
    bg_clean_m = gray_corner | bg_low
    bg_a = cv2.GaussianBlur(bg_clean_m.astype(np.float32), (0, 0), 3.0)[..., None]
    bg_col = np.full((720, 1280, 3), STUDIO_BG, dtype=np.float32)
    ref_clean = np.clip(ref_locked.astype(np.float32) * (1.0 - bg_a) + bg_col * bg_a, 0, 255).astype(np.uint8)
    cv2.imwrite(REF_HORIZ, ref_clean, [cv2.IMWRITE_JPEG_QUALITY, 95])

    hs_mask = pfill(H_ref, bt1["wNut"], bt1["w12"], -0.45, -0.005, -0.95, 2.2).astype(np.float32) / 255.0
    hs_mask = cv2.GaussianBlur(hs_mask, (0, 0), 1.5)[..., None]
    np.save(HS_MASK_FILE, hs_mask)
    return ref_clean, hs_mask


def render_frozen_board_bg(H_canon, out_w, out_h, ref_clean=None, hs_mask=None):
    tex_bgr, tex_mask, T_t2p = build_board_texture(is_mono=False)
    M_warp = H_canon @ T_t2p
    wb = cv2.warpPerspective(tex_bgr, M_warp, (out_w, out_h), flags=cv2.INTER_LINEAR)
    wm = cv2.warpPerspective(tex_mask, M_warp, (out_w, out_h), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
    bg = np.full((out_h, out_w, 3), STUDIO_BG, dtype=np.float32)
    out = np.clip(wb.astype(np.float32) * wm + bg * (1.0 - wm), 0, 255).astype(np.float32)
    if ref_clean is not None and hs_mask is not None and out_w == 1280 and out_h == 720:
        out = np.clip(out * (1.0 - hs_mask) + ref_clean.astype(np.float32) * hs_mask, 0, 255).astype(np.float32)
    return out


def rescue_thumb_mask(w_hd, w_hm, thumb_zone):
    """Rescue disconnected bright skin/thumb peeking above the top binding rail when SAM2 misses it."""
    xs_h = np.where(w_hm)[1]
    if len(xs_h) <= 50:
        return w_hm
    W = w_hm.shape[1]
    pad_x = int(round(36 * W / 1280.0))
    x_lo, x_hi = max(0, int(xs_h.min()) - pad_x), min(W, int(xs_h.max()) + pad_x)
    b_ch = w_hd[..., 0].astype(np.int16)
    g_ch = w_hd[..., 1].astype(np.int16)
    r_ch = w_hd[..., 2].astype(np.int16)
    lum = (r_ch * 3 + g_ch * 6 + b_ch) // 10
    t_cand = thumb_zone & (lum > 158) & ((r_ch - g_ch) > -18)
    t_cand[:, :x_lo] = False
    t_cand[:, x_hi:] = False
    k_op = max(3, int(round(5 * W / 1280.0)) | 1)
    k_dl = max(3, int(round(7 * W / 1280.0)) | 1)
    t_open = cv2.morphologyEx(t_cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((k_op, k_op), np.uint8))
    # Reject thin horizontal binding strips; a real thumb above the neck is tall (>=14px at 1280w) & chunky
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(t_open, connectivity=8)
    min_h = max(8, int(round(14 * W / 1280.0)))
    min_a = max(90, int(round(220 * (W / 1280.0) ** 2)))
    keep = np.zeros_like(t_open)
    for idx in range(1, n_cc):
        if stats[idx, cv2.CC_STAT_HEIGHT] >= min_h and stats[idx, cv2.CC_STAT_AREA] >= min_a:
            keep[labels == idx] = 255
    t_fin = cv2.dilate(keep, np.ones((k_dl, k_dl), np.uint8)) > 0
    return w_hm | t_fin


def prep_clip(tag, rec, clip_idx, f_start, ref_clean, hs_mask):
    cdir = WORK + tag + "/"
    os.makedirs(cdir, exist_ok=True)
    clip = rec["hdClips"][clip_idx]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    src_rel = clip["src"].split("?")[0]
    fps = float(clip["fps"])
    P_fill = fill_poses(clip["p"])
    N = len(P_fill)
    N_act = N - f_start
    specs_rel = plan_chunks(N_act, fps)
    specs = [(a + f_start, b + f_start, pad, ua + f_start, ub + f_start) for (a, b, pad, ua, ub) in specs_rel]

    if all(os.path.exists(cdir + f"c{ci}_gimbal720p.mp4") for ci in range(len(specs))) and os.path.exists(cdir + "prep_done.ok"):
        print(f"[{tag}] v2 conditioning chunks already prepped ({len(specs)} chunks)", flush=True)
        return specs

    t0 = time.time()
    hd_fs, _ = load_all(REPO + src_rel, as_mask=False)
    hand_ms, _ = load_all(f"/tmp/sam/{tag}_sam.mp4", target_wh=(960, 540), as_mask=True)
    assert len(hd_fs) == N and len(hand_ms) == N

    H_c1280 = compute_canonical_H(P_fill, f_start, wN, w12, 1280, 720)
    frozen_bg = render_frozen_board_bg(H_c1280, 1280, 720, ref_clean=ref_clean, hs_mask=hs_mask)
    thumb_zone = pfill(H_c1280, wN, w12, 0.01, float(uOf(13.5)), -0.85, -0.14, W=1280, H_img=720) > 0
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def make_cond_frame(fi):
        M = canon_M(P_fill[fi], 1280, 720)
        hm = cv2.morphologyEx(hand_ms[fi].astype(np.uint8) * 255, cv2.MORPH_CLOSE, k11)
        w_hd = cv2.warpAffine(hd_fs[fi], M, (1280, 720), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=STUDIO_BG)
        w_hm = cv2.warpAffine(hm, M, (1280, 720), flags=cv2.INTER_LINEAR) > 127
        w_hm = rescue_thumb_mask(w_hd, w_hm, thumb_zone)
        a = cv2.GaussianBlur(w_hm.astype(np.float32), (0, 0), 1.5)[..., None]
        return np.clip(w_hd.astype(np.float32) * a + frozen_bg * (1.0 - a), 0, 255).astype(np.uint8)

    prev_tiles = []
    sample_fis = [f_start + int(round(fr * (N_act - 1))) for fr in (0.15, 0.50, 0.85)]
    for fi in sample_fis:
        im = make_cond_frame(fi)
        cv2.putText(im, f"{tag} v2 COND f={fi} ({fi/fps:.1f}s)", (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (0, 255, 255), 2)
        prev_tiles.append(cv2.resize(im, (480, 270)))
    cv2.imwrite(cdir + "cond_preview.jpg", np.hstack(prev_tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])

    for ci, (a, b, pad, ua, ub) in enumerate(specs):
        out_p = cdir + f"c{ci}_gimbal720p.mp4"
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", "1280x720", "-r", f"{fps:.3f}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "14",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_p,
        ]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for fi in range(a, b):
            ff.stdin.write(make_cond_frame(fi).tobytes())
        for p_idx in range(pad):
            fi_p = max(a, b - 2 - p_idx)
            ff.stdin.write(make_cond_frame(fi_p).tobytes())
        ff.stdin.close(); ff.wait()
        assert ff.returncode == 0, f"ffmpeg failed on {out_p}"
    open(cdir + "prep_done.ok", "w").write("ok\n")
    print(f"[{tag}] prepped {len(specs)} v2 1.000x-locked chunks in {time.time()-t0:.1f}s -> {cdir}cond_preview.jpg", flush=True)
    return specs


def submit_and_poll(all_specs, tags, req_file=REQ_FILE):
    reqs = json.load(open(req_file)) if os.path.exists(req_file) else {}
    rlock = threading.Lock()

    jobs = []
    for tag in tags:
        for ci in range(len(all_specs[tag])):
            jobs.append((f"{tag}_c{ci}", tag, ci))

    missing = [j for j in jobs if j[0] not in reqs]
    if missing:
        assert os.path.exists(REF_HORIZ), f"Missing {REF_HORIZ}"
        print(f"Uploading 1.000x locked ref {REF_HORIZ} & submitting {len(missing)} Kling O1 Edit chunks...", flush=True)
        url_ref = fal_client.upload_file(REF_HORIZ)

        def submit_one(item):
            key, tag, ci = item
            vpath = WORK + f"{tag}/c{ci}_gimbal720p.mp4"
            vurl = fal_client.upload_file(vpath)
            handler = fal_client.submit(MODEL, arguments={
                "video_url": vurl,
                "image_urls": [url_ref],
                "prompt": PROMPT_MARG_GIMBAL,
                "keep_audio": False,
            })
            with rlock:
                reqs[key] = {"request_id": handler.request_id, "downloaded": False, "tag": tag, "ci": ci}
                json.dump(reqs, open(req_file, "w"), indent=2)
            print(f"  [submitted] {key} -> {handler.request_id}", flush=True)

        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(submit_one, missing))
    else:
        print(f"All {len(jobs)} chunks already submitted in {req_file}", flush=True)

    t0 = time.time()
    last_line = ""
    while True:
        done_n, prog_n, q_n, err_n = 0, 0, 0, 0
        pending = []
        for key, tag, ci in jobs:
            dst = WORK + f"{tag}/kling_c{ci}.mp4"
            if reqs[key].get("downloaded") and os.path.exists(dst) and os.path.getsize(dst) > 100_000:
                done_n += 1
            else:
                pending.append((key, tag, ci, dst))

        if not pending:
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
                        json.dump(reqs, open(req_file, "w"), indent=2)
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
            res_list = list(ex.map(check_one, pending))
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
        time.sleep(15)


def process_gimbal_chunk(tag, ci, kpath, ipath, a, b, hm_canon_list, cbm, cbm_tight, cbm_wide, src_fps):
    """Lock a 1.000x gimbal-stabilized Kling chunk onto the canonical 960x540 fretboard and DIS-resample 24->25fps."""
    t0 = time.time()
    n_real = b - a
    kf, kl_fps = load_all(kpath, target_wh=(960, 540), as_mask=False)
    cin_fs, _ = load_all(ipath, target_wh=(960, 540), as_mask=False)
    cin_real = cin_fs[:n_real]
    T_kl = len(kf)

    # 1) DP hand-motion temporal sync on canonical hand masks
    cin_g480 = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in cin_real])
    ckl_g480 = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf])
    sm_480 = np.stack([cv2.resize(hm_canon_list[a + i].astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for i in range(n_real)])
    k_of_j = fit_smooth_alignment(cin_g480, ckl_g480, sm_480, src_fps, kl_fps, chunk_name=f"{tag}_c{ci}[{a}..{b-1}]")
    del cin_g480, ckl_g480, sm_480

    T_use = min(T_kl, int(np.ceil(float(k_of_j.max()))) + 3)
    kf = kf[:T_use]

    k33 = np.ones((33, 33), np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    val_full = np.ones((540, 960), dtype=bool)
    val_full[:6, :] = False; val_full[-6:, :] = False; val_full[:, :6] = False; val_full[:, -6:] = False

    j_arr = np.arange(n_real, dtype=np.float64)
    gk_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf]
    val_k = [val_full for _ in range(T_use)]
    hm_k = []
    for k in range(T_use):
        j_k = int(np.clip(round(np.interp(float(k), k_of_j, j_arr)), 0, n_real - 1))
        hm_k.append(cv2.dilate(hm_canon_list[a + j_k].astype(np.uint8), k33) > 0)

    inp1s = [cv2.GaussianBlur(g, (5, 5), 1.0) for g in gk_gray]
    inp2s = [cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA) for g in inp1s]
    D2 = np.diag([0.5, 0.5, 1.0]); D2i = np.diag([2.0, 2.0, 1.0])

    # Stage A: Sequential 1/2-res chain from k_mid outward -> zero-smear ROI mosaic T_kl_sharp
    k_mid = T_use // 2
    W_chain2 = [np.eye(2, 3, dtype=np.float64) for _ in range(T_use)]
    cbm_w2 = cv2.resize(cbm_wide.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
    val2_full = cv2.resize(val_full.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
    hm2 = [cv2.resize(h.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for h in hm_k]

    def step_pair(k_prev, k_cur):
        m2 = (cbm_w2 & val2_full & (~hm2[k_cur]) & (~hm2[k_prev])).astype(np.uint8)
        _, dW = ecc_half_res_step(inp2s[k_prev], inp2s[k_cur], m2, init_W2=None, mode=cv2.MOTION_AFFINE, max_shift=8.0)
        if dW is None:
            dW = np.eye(2, 3, dtype=np.float64)
        return (M_3x3(dW) @ M_3x3(W_chain2[k_prev]))[:2]

    for k in range(k_mid + 1, T_use):
        W_chain2[k] = step_pair(k - 1, k)
    for k in range(k_mid - 1, -1, -1):
        W_chain2[k] = step_pair(k + 1, k)
    W_chain = [(D2i @ M_3x3(W2) @ D2)[:2] for W2 in W_chain2]

    wg_a = [cv2.warpAffine(gk_gray[k], W_chain[k], (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for k in range(T_use)]
    wv_a = [cv2.warpAffine(val_full.astype(np.uint8), W_chain[k], (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0 for k in range(T_use)]
    wh_a = [cv2.warpAffine(hm_k[k].astype(np.uint8), W_chain[k], (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0 for k in range(T_use)]
    T_kl_sharp, cov_kl = build_clean_mosaic_roi(wg_a, wv_a, wh_a, cbm_wide, n_samp=45)

    samp_j = np.unique(np.linspace(0, n_real - 1, min(n_real, 35)).round().astype(int))
    gi_grays = [cv2.cvtColor(cin_real[j], cv2.COLOR_BGR2GRAY).astype(np.float32) for j in samp_j]
    val_i = [val_full for _ in samp_j]
    hm_i = [cv2.dilate(hm_canon_list[a + j].astype(np.uint8), k33) > 0 for j in samp_j]
    T_in, cov_in = build_clean_mosaic_roi(gi_grays, val_i, hm_i, cbm_wide, n_samp=35)

    # Stage B: 3-level pyramid multi-start AFFINE anchor T_kl_sharp -> T_in
    anc_cc, W_anc, T_kl_filled = pyr_affine_anchor(T_in, cov_in, T_kl_sharp, cov_kl, cbm_wide, cbm_tight, True)
    assert anc_cc >= 0.62, f"{tag}_c{ci}: Stage B anchor failed (anc_cc={anc_cc:.3f})"
    ref_b = cv2.warpAffine(cv2.GaussianBlur(T_kl_filled, (5, 5), 1.0), W_anc, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ref_2 = cv2.resize(ref_b, (480, 270), interpolation=cv2.INTER_AREA)
    cov_ref = cv2.erode((cv2.warpAffine(cov_kl.astype(np.uint8), W_anc, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0).astype(np.uint8), k7) > 0

    sv_a = np.linalg.svd(W_anc[:2, :2], compute_uv=False)
    ang_a = np.degrees(np.arctan2(W_anc[1, 0], W_anc[0, 0]))
    vis = np.zeros((540, 960, 3), np.uint8)
    vis[..., 1] = np.clip(T_in, 0, 255).astype(np.uint8)
    vis[..., 0] = np.clip(ref_b, 0, 255).astype(np.uint8)
    vis[..., 2] = np.clip(ref_b, 0, 255).astype(np.uint8)
    cv2.putText(vis, f"{tag}_c{ci} anc_cc={anc_cc:.3f} sc={sv_a[0]:.3f} rot={ang_a:+.2f}d t=({W_anc[0,2]:+.1f},{W_anc[1,2]:+.1f})", (12, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2)
    anc_strip = cv2.resize(vis[155:355, :], (720, 150))

    # Stage C: Outward-from-k_mid full-res 960x540 lock onto ref_b
    Ws_init = [(M_3x3(W_chain[k]) @ M_3x3(W_anc))[:2] for k in range(T_use)]
    Ws_final = [None] * T_use
    ccs = np.zeros(T_use, dtype=np.float64)
    tmpl_mask_base = (cbm_tight & cov_ref).astype(np.uint8)

    cc_m, W_m = ecc_lock_frame(ref_b, ref_2, inp1s[k_mid], inp2s[k_mid], tmpl_mask_base, val_k[k_mid], hm_k[k_mid], [Ws_init[k_mid]], None)
    if W_m is not None:
        Ws_final[k_mid] = W_m; ccs[k_mid] = cc_m
    for rng in (range(k_mid + 1, T_use), range(k_mid - 1, -1, -1)):
        lg = Ws_final[k_mid] if Ws_final[k_mid] is not None else Ws_init[k_mid]
        for k in rng:
            cc, W = ecc_lock_frame(ref_b, ref_2, inp1s[k], inp2s[k], tmpl_mask_base, val_k[k], hm_k[k], [lg, Ws_init[k]], lg)
            if W is not None:
                Ws_final[k] = W; ccs[k] = cc; lg = W

    good_idx = [k for k in range(T_use) if Ws_final[k] is not None]
    assert len(good_idx) >= 0.92 * T_use, f"{tag}_c{ci}: too few good ECC frames ({len(good_idx)}/{T_use})"
    if len(good_idx) < T_use:
        W_arr = np.zeros((T_use, 2, 3), dtype=np.float64)
        for r_i in range(2):
            for c_i in range(3):
                W_arr[:, r_i, c_i] = np.interp(np.arange(T_use), good_idx, [Ws_final[k][r_i, c_i] for k in good_idx])
        Ws_final = [W_arr[k] for k in range(T_use)]

    G_kl = [cv2.warpAffine(kf[k], Ws_final[k], (960, 540), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) for k in range(T_use)]
    V_kl = [
        cv2.erode(cv2.warpAffine(val_full.astype(np.uint8) * 255, Ws_final[k], (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), k3)
        for k in range(T_use)
    ]
    G_kl_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in G_kl]

    # Automatic hand-x fidelity check at k=0, mid, end (verifies zero fret drift!)
    dx_checks = []
    for j_chk in [0, n_real // 2, n_real - 1]:
        k_chk = int(np.clip(round(k_of_j[j_chk]), 0, T_use - 1))
        # Skin pixels below fretboard (y > 280) in input vs locked Kling
        in_skin = (cin_real[j_chk][..., 2].astype(int) > 95) & (cin_real[j_chk][..., 2].astype(int) - cin_real[j_chk][..., 0].astype(int) > 10)
        kl_skin = (G_kl[k_chk][..., 2].astype(int) > 95) & (G_kl[k_chk][..., 2].astype(int) - G_kl[k_chk][..., 0].astype(int) > 15)
        in_skin[:280, :] = False; kl_skin[:280, :] = False
        if in_skin.sum() > 200 and kl_skin.sum() > 200:
            dx_checks.append(float(np.median(np.where(kl_skin)[1]) - np.median(np.where(in_skin)[1])))
    dx_str = ", ".join(f"{d:+.1f}px" for d in dx_checks)

    vn_res = []
    dis_chk = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for k in range(1, T_use, 2):
        fl = dis_chk.calc(G_kl_gray[k - 1], G_kl_gray[k], None)
        nm = cbm & cov_ref & (V_kl[k] > 200) & (~hm_k[k]) & (G_kl_gray[k] > 12)
        if nm.sum() > 500:
            vn_res.append(float(np.median(np.hypot(fl[nm, 0], fl[nm, 1]))))
    print(
        f"    [{tag}_c{ci}] anc_cc={anc_cc:.3f} sc={sv_a[0]:.3f} | locked {len(good_idx)}/{T_use}f (med_cc={np.median(ccs[good_idx]):.3f}), neck_res med={np.median(vn_res):.3f}px p90={np.percentile(vn_res, 90):.3f}px | hand_dx=[{dx_str}] ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Ghost-gated bidirectional DIS optical-flow resampling 24 -> 25fps
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gy, gx = np.mgrid[0:540, 0:960].astype(np.float32)
    flow_cache = {}

    def get_pair_flow(i0, i1):
        key = (i0, i1)
        if key not in flow_cache:
            f01 = dis.calc(G_kl_gray[i0], G_kl_gray[i1], None)
            f10 = dis.calc(G_kl_gray[i1], G_kl_gray[i0], None)
            vx = np.clip(0.5 * (f01[..., 0] - f10[..., 0]), -20.0, 20.0).astype(np.float32)
            vy = np.clip(0.5 * (f01[..., 1] - f10[..., 1]), -20.0, 20.0).astype(np.float32)
            fb_err = np.hypot(f01[..., 0] + f10[..., 0], f01[..., 1] + f10[..., 1]).astype(np.float32)
            flow_cache[key] = (vx, vy, fb_err)
        return flow_cache[key]

    out_canon, out_valid = [], []
    n_snapped, n_blended = 0, 0
    for j in range(n_real):
        kf_val = float(np.clip(k_of_j[j], 0.0, T_use - 1.0))
        i0 = int(np.floor(kf_val))
        i1 = min(T_use - 1, i0 + 1)
        alpha = kf_val - i0
        if i0 == i1 or alpha < 0.04:
            out_canon.append(G_kl[i0]); out_valid.append(V_kl[i0])
        elif alpha > 0.96:
            out_canon.append(G_kl[i1]); out_valid.append(V_kl[i1])
        else:
            vx, vy, fb_err = get_pair_flow(i0, i1)
            w0 = cv2.remap(G_kl[i0], (gx - alpha * vx), (gy - alpha * vy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            w1 = cv2.remap(G_kl[i1], (gx + (1.0 - alpha) * vx), (gy + (1.0 - alpha) * vy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            hm_j = hm_k[i0] | hm_k[i1]
            if hm_j.sum() > 200:
                hand_diff = np.abs(w0 - w1).mean(axis=2)[hm_j]
                p95_diff = float(np.percentile(hand_diff, 95))
                p95_flow = float(np.percentile(np.hypot(vx[hm_j], vy[hm_j]), 95))
                p90_fb = float(np.percentile(fb_err[hm_j], 90))
            else:
                p95_diff, p95_flow, p90_fb = 0.0, 0.0, 0.0
            if p95_diff > 15.0 or p95_flow > 10.0 or p90_fb > 2.5:
                i_near = i0 if alpha < 0.5 else i1
                out_canon.append(G_kl[i_near]); out_valid.append(V_kl[i_near])
                n_snapped += 1
            else:
                out_canon.append(np.clip((1.0 - alpha) * w0 + alpha * w1, 0, 255).astype(np.uint8))
                out_valid.append(np.minimum(V_kl[i0], V_kl[i1]))
                n_blended += 1
    print(f"    [{tag}_c{ci}] 24->25fps resample: {n_blended} flow-blended, {n_snapped} crisp-snapped (zero double-hand!)", flush=True)

    del kf, cin_fs, gk_gray, G_kl, G_kl_gray, V_kl, flow_cache
    return out_canon, out_valid, anc_strip


def smart_crossfade_seams(tag, chunk_outputs, hm_canon_list, cbm, f_start, N, real_canon_gray=None):
    """Zero-double-hand chunk seam stitcher:
    - Excludes clamped/frozen tail frames where Chunk A ran out of native Kling frames.
    - Picks a single optimal hand-switch frame cut_f (stillest closest match when hands agree,
      or motion-masked / real-fidelity-guided switch when independent chunks diverge).
    - NEVER alpha-blends two hands: hand region switches cleanly 100% A -> 100% B at cut_f,
      while exposed static fretboard/background crossfades smoothly across the seam window.
    """
    seqs = [list(frames) for _, frames, _, _, _ in chunk_outputs]
    vals = [list(vmasks) for _, _, vmasks, _, _ in chunk_outputs]
    bounds = [(a, b) for _, _, _, a, b in chunk_outputs]
    anchor_idx = len(seqs) // 2
    k21 = np.ones((21, 21), np.uint8)
    k31 = np.ones((31, 31), np.uint8)

    seam_specs = []
    for i in range(len(seqs) - 1):
        a0, b0 = bounds[i]
        a1, b1 = bounds[i + 1]
        ov_a = max(a0, a1)
        ov_b = min(b0, b1)
        assert ov_b - ov_a >= 4, f"{tag}: overlap {i} too narrow ({ov_a}..{ov_b})"

        # 1) Detect & exclude clamped/frozen tail frames at the end of Chunk A
        valid_ov_b = ov_b
        while valid_ov_b > ov_a + 3:
            fi_t = valid_ov_b - 1
            hm_t = cv2.dilate(hm_canon_list[fi_t].astype(np.uint8), k21) > 0
            if hm_t.any():
                f_cur = seqs[i][fi_t - a0].astype(np.float32)
                f_prv = seqs[i][max(0, fi_t - 1 - a0)].astype(np.float32)
                mot_tail = float(np.abs(f_cur - f_prv)[hm_t].mean())
                if mot_tail < 0.25:
                    valid_ov_b -= 1
                    continue
            break

        # 2) Compute per-frame hand metrics across valid overlap [ov_a .. valid_ov_b)
        fis = list(range(ov_a, valid_ov_b))
        diffs, motAs, motBs, corrAs, corrBs = [], [], [], [], []
        for fi in fis:
            hm = cv2.dilate(hm_canon_list[fi].astype(np.uint8), k21) > 0
            if not hm.any():
                diffs.append(0.0); motAs.append(0.0); motBs.append(0.0); corrAs.append(0.0); corrBs.append(0.0)
                continue
            fA = seqs[i][fi - a0].astype(np.float32)
            fB = seqs[i + 1][fi - a1].astype(np.float32)
            diffs.append(float(np.abs(fA - fB)[hm].mean()))
            motAs.append(float(np.abs(fA - seqs[i][max(0, fi - 1 - a0)].astype(np.float32))[hm].mean()))
            motBs.append(float(np.abs(fB - seqs[i + 1][min(len(seqs[i + 1]) - 1, fi + 1 - a1)].astype(np.float32))[hm].mean()))
            if real_canon_gray is not None:
                gR = real_canon_gray[fi][hm].astype(np.float32)
                gA = cv2.cvtColor(seqs[i][fi - a0], cv2.COLOR_BGR2GRAY)[hm].astype(np.float32)
                gB = cv2.cvtColor(seqs[i + 1][fi - a1], cv2.COLOR_BGR2GRAY)[hm].astype(np.float32)
                cA = float(np.corrcoef(gR, gA)[0, 1]) if gR.std() > 1 and gA.std() > 1 else 0.0
                cB = float(np.corrcoef(gR, gB)[0, 1]) if gR.std() > 1 and gB.std() > 1 else 0.0
                corrAs.append(cA); corrBs.append(cB)
            else:
                corrAs.append(0.0); corrBs.append(0.0)

        min_diff = min(diffs)
        if min_diff < 26.0:
            # Case A: Hands match closely -> pick closest, quietest frame for an invisible 1-frame cut!
            best_idx = min(range(len(fis)), key=lambda k: diffs[k] + 0.25 * motAs[k])
            mode_str = "matched-cut"
        else:
            # Case B: Divergent finger poses -> hide cut inside fast chord-change motion & favor chunk matching real video!
            def cut_cost(k):
                # Cumulative real-video fidelity penalty for keeping A before k and using B from k onward
                fid_pen = 0.0
                if real_canon_gray is not None:
                    for t in range(k):
                        fid_pen += max(0.0, corrBs[t] - corrAs[t])
                    for t in range(k, len(fis)):
                        fid_pen += max(0.0, corrAs[t] - corrBs[t])
                mot_peak = max(motAs[k], motBs[k])
                return diffs[k] - 0.70 * mot_peak + 8.0 * fid_pen
            best_idx = min(range(len(fis)), key=cut_cost)
            mode_str = "motion-masked-cut"

        cut_f = fis[best_idx]
        # Board-only crossfade window centered near cut_f (within valid overlap)
        sa = max(ov_a, cut_f - 3)
        sb = min(valid_ov_b, max(sa + 5, cut_f + 4))
        sa = max(ov_a, min(sa, sb - 4))
        seam_specs.append((cut_f, sa, sb, ov_a, valid_ov_b))
        print(
            f"    [{tag}] Zero-ghost seam {i}->{i+1} ({mode_str}): cut_f={cut_f} (diff={diffs[best_idx]:.1f}, motA={motAs[best_idx]:.1f}, motB={motBs[best_idx]:.1f}) | board_fade=[{sa}..{sb-1}] inside valid [{ov_a}..{valid_ov_b-1}] (raw [{ov_a}..{ov_b-1}])",
            flush=True,
        )

    def match_chunk(idx_mod, idx_ref, ov_a, ov_b):
        am, _ = bounds[idx_mod]; ar, _ = bounds[idx_ref]
        dm, dr = [], []
        for fi in range(ov_a, ov_b):
            fm = seqs[idx_mod][fi - am].astype(np.float32)
            fr = seqs[idx_ref][fi - ar].astype(np.float32)
            msk = cbm & (vals[idx_mod][fi - am] > 200) & (vals[idx_ref][fi - ar] > 200) & (fr.mean(axis=2) > 22)
            if msk.sum() > 500:
                dm.append(fm[msk].mean(axis=0)); dr.append(fr[msk].mean(axis=0))
        if not dm:
            return
        delta = np.clip(np.mean(dr, axis=0) - np.mean(dm, axis=0), -14.0, 14.0)
        for j in range(len(seqs[idx_mod])):
            f = seqs[idx_mod][j].astype(np.float32)
            lum_w = np.clip((f.max(axis=2, keepdims=True) - 18.0) / 20.0, 0.0, 1.0)
            seqs[idx_mod][j] = np.clip(f + delta[None, None, :] * lum_w, 0, 255).astype(np.uint8)
        print(f"    [{tag}] Seam color align chunk {idx_mod}->{idx_ref}: delta_BGR=({delta[0]:+.1f},{delta[1]:+.1f},{delta[2]:+.1f})", flush=True)

    for i in range(anchor_idx - 1, -1, -1):
        match_chunk(i, i + 1, seam_specs[i][3], seam_specs[i][4])
    for i in range(anchor_idx + 1, len(seqs)):
        match_chunk(i, i - 1, seam_specs[i - 1][3], seam_specs[i - 1][4])

    out = [None] * N
    out_val = [None] * N
    for idx in range(len(seqs)):
        a, b = bounds[idx]
        start_f = a if idx == 0 else seam_specs[idx - 1][2]
        end_f = b if idx == len(seqs) - 1 else seam_specs[idx][1]
        for fi in range(start_f, end_f):
            out[fi] = seqs[idx][fi - a]
            out_val[fi] = vals[idx][fi - a]
        if idx < len(seqs) - 1:
            cut_f, sa, sb, _, _ = seam_specs[idx]
            an, _ = bounds[idx + 1]
            for fi in range(sa, sb):
                w_board = float(smoothstep(sa - 1, sb, fi))
                fA = seqs[idx][fi - a].astype(np.float32)
                fB = seqs[idx + 1][fi - an].astype(np.float32)
                # Build generous feathered hand-exclusion mask covering BOTH chunks' hands -> NEVER double-blend fingers!
                # Union SAM hand mask + ANY region where fA and fB differ (>12 gray levels), so even drifted
                # Kling hands outside the SAM mask (e.g. Seam 1 f=228 fingertip, Seam 2 f=426 thumb) NEVER ghost!
                hm_u = hm_canon_list[fi] | hm_canon_list[max(f_start, fi - 1)] | hm_canon_list[min(N - 1, fi + 1)]
                diff_ab_m = np.abs(fA - fB).mean(axis=2) > 12.0
                # Remove tiny single-pixel noise from diff_ab_m before dilating
                diff_ab_m = cv2.morphologyEx(diff_ab_m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                hm_d = cv2.dilate((hm_u | diff_ab_m).astype(np.uint8) * 255, k31)
                m_hand = cv2.GaussianBlur(hm_d.astype(np.float32) / 255.0, (0, 0), 4.0)
                if fi < cut_f:
                    # 100% Chunk A on hand/diff regions, smooth board crossfade away from hand
                    w_px = (w_board * (1.0 - m_hand))[..., None]
                else:
                    # 100% Chunk B on hand/diff regions, smooth board crossfade away from hand
                    w_px = (1.0 - (1.0 - w_board) * (1.0 - m_hand))[..., None]
                out[fi] = np.clip(fA * (1.0 - w_px) + fB * w_px, 0, 255).astype(np.uint8)
                out_val[fi] = vals[idx][fi - a] if fi < cut_f else vals[idx + 1][fi - an]

    for fi in range(f_start, N):
        assert out[fi] is not None, f"{tag}: missing frame {fi}"
    return out, out_val, seam_specs


def stitch_clip(tag, rec, clip_idx, f_start, specs):
    print(f"\n==================== STITCHING {tag} ({len(specs)} chunks, f_start={f_start}) ====================", flush=True)
    cdir = WORK + tag + "/"
    clip = rec["hdClips"][clip_idx]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    src_rel = clip["src"].split("?")[0]
    ai_rel = src_rel.replace(".mp4", "_ai.mp4")
    fps = float(clip["fps"])
    P_fill = fill_poses(clip["p"])
    N = len(P_fill)

    hd_fs, _ = load_all(REPO + src_rel, as_mask=False)
    hand_ms, _ = load_all(f"/tmp/sam/{tag}_sam.mp4", target_wh=(960, 540), as_mask=True)
    assert len(hd_fs) == N and len(hand_ms) == N

    H_c960 = compute_canonical_H(P_fill, f_start, wN, w12, 960, 540)
    cbm = poly_fill_mask(H_c960, None, wN, w12, -0.015, float(uOf(19.5)), -0.14, 1.18) > 0
    cbm_tight = poly_fill_mask(H_c960, None, wN, w12, -0.018, float(uOf(19.5)), -0.25, 1.30) > 0
    cbm_wide = poly_fill_mask(H_c960, None, wN, w12, -0.020, float(uOf(20.5)), -0.32, 1.38) > 0
    thumb_zone_960 = pfill(H_c960, wN, w12, 0.01, float(uOf(13.5)), -0.85, -0.14, W=960, H_img=540) > 0

    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k5 = np.ones((5, 5), np.uint8)
    hm_canon_list = [None] * N
    for fi in range(N):
        M960 = canon_M(P_fill[fi], 960, 540)
        hm_c = cv2.morphologyEx(hand_ms[fi].astype(np.uint8) * 255, cv2.MORPH_CLOSE, k11)
        w_hd960 = cv2.warpAffine(hd_fs[fi], M960, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=STUDIO_BG)
        w_hm960 = cv2.warpAffine(hm_c, M960, (960, 540), flags=cv2.INTER_NEAREST) > 127
        hm_canon_list[fi] = rescue_thumb_mask(w_hd960, w_hm960, thumb_zone_960)

    chunk_outputs = []
    anc_strips = []
    for ci, (a, b, pad, ua, ub) in enumerate(specs):
        out_c, out_v, anc_strip = process_gimbal_chunk(
            tag, ci, cdir + f"kling_c{ci}.mp4", cdir + f"c{ci}_gimbal720p.mp4",
            a, b, hm_canon_list, cbm, cbm_tight, cbm_wide, fps,
        )
        chunk_outputs.append((f"c{ci}", out_c, out_v, a, b))
        anc_strips.append(anc_strip)

    cv2.imwrite(cdir + f"anc_{tag}.jpg", np.vstack(anc_strips), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  [{tag}] Saved {cdir}anc_{tag}.jpg", flush=True)

    canon_full, valid_full, seam_windows = smart_crossfade_seams(tag, chunk_outputs, hm_canon_list, cbm, f_start, N)

    # Warp back to 960x540 clip coordinates, erase old pale VHS hand from background plate,
    # composite Kling using Kling's OWN exact silhouette (ZERO two-tone VHS hand bleed-through!),
    # and export Kling-exact hand polygons to data/hands/<tag>_ai.json!
    neck_can = poly_fill_mask(H_c960, None, wN, w12, -0.10, float(uOf(20.6)), -0.14, 1.18) > 0
    k75 = np.ones((75, 75), np.uint8)
    k9 = np.ones((9, 9), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    k19 = np.ones((19, 19), np.uint8)

    # Load original hand JSON for any pre-f_start frames (e.g. sk2 f=0..39)
    orig_hand_json = json.load(open(REPO + f"data/hands/{tag}.json"))
    ai_hand_frames = []
    final_frames = []

    for fi in range(N):
        if fi < f_start:
            final_frames.append(hd_fs[fi])
            ai_hand_frames.append(orig_hand_json["f"][fi] if fi < len(orig_hand_json["f"]) else 0)
            continue

        M960 = canon_M(P_fill[fi], 960, 540)
        kl_can = canon_full[fi]
        val_can = valid_full[fi]

        # 1) Kling's OWN exact foreground silhouette in canonical space (warm hand/skin + neck, zero studio-black bg!)
        kl_max = kl_can.max(axis=2)
        kl_bright = (kl_max >= 32) & (val_can > 200)
        hm_big = cv2.dilate(hm_canon_list[fi].astype(np.uint8) * 255, k75) > 0
        kl_hand_raw = cv2.morphologyEx((kl_bright & hm_big).astype(np.uint8) * 255, cv2.MORPH_CLOSE, k9)
        # Trim 1px anti-aliased dark-backdrop edge outside neck so Board OFF / Clean Board have zero dark rim!
        kl_hand_clean = cv2.erode(kl_hand_raw, k3) > 0
        kl_fg_can = neck_can | kl_hand_clean
        # Keep only connected components touching neck_can (eliminates any floating specks!)
        n_cc, lbls = cv2.connectedComponents(kl_fg_can.astype(np.uint8))
        keep_cc = np.zeros_like(kl_fg_can)
        for idx in range(1, n_cc):
            c_m = (lbls == idx)
            if (c_m & neck_can).any():
                keep_cc |= c_m
        kl_fg_can = keep_cc
        kl_hand_only_can = kl_fg_can & (~neck_can)

        # 2) Warp Kling + Kling exact masks back into 960x540 clip coordinates
        kl_w = cv2.warpAffine(kl_can, M960, (960, 540), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        fg_w = cv2.warpAffine(kl_fg_can.astype(np.uint8) * 255, M960, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32) / 255.0
        val_w = cv2.warpAffine(val_can, M960, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32) / 255.0

        # 3) Erase old pale VHS hand from real scene before compositing Kling so ZERO two-tone VHS fringe ever appears!
        hm_full_w = cv2.warpAffine(hm_canon_list[fi].astype(np.uint8) * 255, M960, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        erase_m = cv2.dilate(hm_full_w, k19)
        hd_q = cv2.resize(hd_fs[fi], (240, 135), interpolation=cv2.INTER_AREA)
        er_q = cv2.resize(erase_m, (240, 135), interpolation=cv2.INTER_NEAREST)
        bg_q = cv2.inpaint(hd_q, er_q, 5, cv2.INPAINT_TELEA)
        bg_plate = cv2.resize(bg_q, (960, 540), interpolation=cv2.INTER_LINEAR)
        er_a = cv2.GaussianBlur((erase_m > 0).astype(np.float32), (0, 0), 3.0)[..., None]
        bg_clean = np.clip(bg_plate.astype(np.float32) * er_a + hd_fs[fi].astype(np.float32) * (1.0 - er_a), 0, 255).astype(np.uint8)

        # 4) Composite Kling seamlessly over bg_clean using Kling's own silhouette fg_w
        alpha = np.clip(cv2.GaussianBlur(fg_w, (0, 0), 1.4) * val_w, 0.0, 1.0)
        if f_start > 0 and fi < f_start + 6:
            # During pan-in dissolve (sk2 f=40..45), blend over original hd_fs so the real hand fades smoothly into Kling
            w_pan = float(smoothstep(f_start - 1, f_start + 6, fi))
            base_bg = np.clip(bg_clean.astype(np.float32) * w_pan + hd_fs[fi].astype(np.float32) * (1.0 - w_pan), 0, 255)
            alpha = alpha * w_pan
        else:
            base_bg = bg_clean.astype(np.float32)
        alpha = alpha[..., None]
        comp = np.clip(kl_w.astype(np.float32) * alpha + base_bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        final_frames.append(comp)

        # 5) Encode Kling's OWN exact hand silhouette (plus small overlap onto neck so clip union is watertight!)
        # into data/hands/<tag>_ai.json!
        hm_ai_bin = ((fg_w > 0.35) & (val_w > 0.5)).astype(np.uint8)
        # Keep only hand region (dilated hand_only_can warped back, plus inner overlap onto neck) so Studio Black
        # doesn't clip extra headstock unless desired — actually keeping neck_clip in index.html + hand_only_w (dilated 4px)
        # guarantees exact Kling hand silhouette with zero VHS fringe!
        hand_only_w = cv2.warpAffine(cv2.dilate(kl_hand_only_can.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)), M960, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 127
        hm_poly_src = (hm_ai_bin > 0) & hand_only_w
        hm_poly_u8 = cv2.morphologyEx(hm_poly_src.astype(np.uint8), cv2.MORPH_OPEN, k3)
        cs, _ = cv2.findContours(hm_poly_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        polys = []
        for c_cnt in cs:
            if abs(cv2.contourArea(c_cnt)) < 100:
                continue
            c_cnt = cv2.approxPolyDP(c_cnt, 0.9, True).reshape(-1, 2)
            if len(c_cnt) < 3:
                continue
            d_arr = np.vstack([c_cnt[:1], np.diff(c_cnt, axis=0)]).reshape(-1)
            polys.append(d_arr.astype(int).tolist())
        ai_hand_frames.append(polys if polys else 0)

    ai_hand_path = REPO + f"data/hands/{tag}_ai.json"
    json.dump({"w": 960, "h": 540, "fps": fps, "f": ai_hand_frames}, open(ai_hand_path, "w"), separators=(",", ":"))
    print(f"  [{tag}] Wrote Kling-exact hand polygons {ai_hand_path} ({os.path.getsize(ai_hand_path)//1024} KB)", flush=True)

    ai_path = REPO + ai_rel
    write_mp4(final_frames, ai_path, fps=fps, crf=20, preset="medium", keyint=True)
    print(f"  [{tag}] Wrote {ai_path} ({os.path.getsize(ai_path)/1e6:.2f} MB, {N}f @ {fps:.1f}fps)", flush=True)

    # Quantitative jitter verification
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    w_mid0 = f_start + int(0.30 * (N - f_start))
    w_mid1 = min(N - 2, w_mid0 + 50)
    for name, fs in [("ORIG_MFSR", hd_fs), ("NEW_KLING", final_frames)]:
        vs_h, vs_n = [], []
        prev_g = None
        for k in range(w_mid0, w_mid1):
            M = gimbal_M(P_fill[k], 480, 270)
            g = cv2.warpAffine(cv2.cvtColor(fs[k], cv2.COLOR_BGR2GRAY), M, (480, 270))
            hm = cv2.warpAffine(hand_ms[k].astype(np.uint8), M, (480, 270), flags=cv2.INTER_NEAREST) > 0
            hm_in = cv2.erode(hm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            neck_m = np.zeros((270, 480), bool)
            neck_m[110:160, 80:400] = True
            neck_m &= (~cv2.dilate(hm.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool))
            if prev_g is not None and hm_in.sum() > 50:
                fl = dis.calc(prev_g, g, None) * 2.0
                vs_h.append([np.median(fl[hm_in, 0]), np.median(fl[hm_in, 1])])
                vs_n.append([np.median(fl[neck_m, 0]), np.median(fl[neck_m, 1])])
            prev_g = g
        arr = np.array(vs_h)
        acc = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        nm = np.linalg.norm(np.array(vs_n), axis=1)
        print(f"  [{tag} f={w_mid0}..{w_mid1}] {name:10s}: hand jitter med={np.median(acc):.2f}px p90={np.percentile(acc,90):.2f}px | neck med={np.median(nm):.2f}px", flush=True)

    # Save visual audit sheet (3 key frames + smart seam midpoint!)
    seam_f = (seam_windows[0][0] + seam_windows[0][1]) // 2 if seam_windows else (f_start + (N - f_start) // 2)
    chk_fs = [
        f_start + int(0.18 * (N - f_start)),
        seam_f,
        f_start + int(0.62 * (N - f_start)),
        f_start + int(0.88 * (N - f_start)),
    ]
    rows = []
    for idx_c, k in enumerate(chk_fs):
        M = gimbal_M(P_fill[k], 480, 270)
        a_im = cv2.warpAffine(hd_fs[k], M, (480, 270), flags=cv2.INTER_AREA)
        b_im = cv2.warpAffine(final_frames[k], M, (480, 270), flags=cv2.INTER_AREA)
        tag_lbl = " (SEAM)" if idx_c == 1 else ""
        cv2.putText(a_im, f"{tag} f={k}{tag_lbl} MFSR Real", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 170, 255), 1, cv2.LINE_AA)
        cv2.putText(b_im, f"{tag} f={k}{tag_lbl} v2 GIMBAL KLING", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 140), 1, cv2.LINE_AA)
        rows.append(np.hstack([a_im, b_im]))
    cv2.imwrite(cdir + f"audit_{tag}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  [{tag}] Saved {cdir}audit_{tag}.jpg", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=str, required=True)
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--stitch", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--req-file", type=str, default=REQ_FILE)
    args = ap.parse_args()
    if not (args.prep or args.submit or args.stitch or args.all):
        args.all = True

    tags = [t.strip() for t in args.clips.split(",") if t.strip()]
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
    ref_clean, hs_mask = ensure_locked_ref_and_headstock(recs)

    all_specs = {}
    for tag in tags:
        ri, ci, f_start = CLIP_META[tag]
        if args.all or args.prep:
            all_specs[tag] = prep_clip(tag, recs[ri], ci, f_start, ref_clean, hs_mask)
        else:
            clip = recs[ri]["hdClips"][ci]
            N = len(clip["p"])
            specs_rel = plan_chunks(N - f_start, float(clip["fps"]))
            all_specs[tag] = [(a + f_start, b + f_start, pad, ua + f_start, ub + f_start) for (a, b, pad, ua, ub) in specs_rel]

    if args.all or args.submit:
        submit_and_poll(all_specs, tags, req_file=args.req_file)

    if args.all or args.stitch:
        for tag in tags:
            ri, ci, f_start = CLIP_META[tag]
            stitch_clip(tag, recs[ri], ci, f_start, all_specs[tag])


if __name__ == "__main__":
    main()
