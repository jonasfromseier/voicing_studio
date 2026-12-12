"""$0 Neck-Locked Full-Kling (Neck + Hand) Rebuild for sk1, tom1, and tom2.

Fixes:
1. Locks every native 24fps Kling frame's fretboard onto a single canonical 12-TET gimbaled
   fretboard (via per-frame 2-level AFFINE ECC on board-minus-hand), removing the +/-6-10px
   camera-shake slip between Kling and original frames.
2. Uses motion-compensated bidirectional DIS optical flow in the frozen-neck canonical space
   to resample 24fps -> 25/30fps cleanly without hand blur or 24fps stutter.
3. Matches chunk seam color gently and crossfades in canonical space across chunk overlaps.
4. Warps back to clip coordinates and composites OUTER (neck + headstock + hand) for sk1
   (no cutout seam between fingers & frets!) and full valid frame for tom1/tom2.
5. Measures BEFORE vs AFTER gimbaled hand jitter & Kling neck residual motion, writes audit
   sheet /tmp/fullneck_v2_diag.jpg and slow-mo side-by-side <ART>/sk1_fullneck_jitter_fix.mp4.
"""
import os

import argparse, json, os, shutil, subprocess, sys, time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollout_all8_kling import fit_smooth_alignment, plan_chunks

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
AI_BAK = "/tmp/ai_orig_backup/"
os.makedirs(AI_BAK, exist_ok=True)


def uOf(f):
    return 1.0 - 2.0 ** (-f / 12.0)


def pl(u, v, wN, w12):
    return np.array([u, (v - 0.5) * (wN + (w12 - wN) * (u / 0.5))], dtype=np.float64)


def H_from_row(r, wN, w12):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)])
    dst = np.float32(r[:8]).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def apply_H_pts(H, pts):
    p = np.c_[np.asarray(pts, dtype=np.float64), np.ones(len(pts))]
    q = (H @ p.T).T
    return q[:, :2] / q[:, 2:3]


def gimbal_M(r, out_w=960, out_h=540):
    nutM = np.array([0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])])
    f12M = np.array([0.5 * (r[4] + r[6]), 0.5 * (r[5] + r[7])])
    dx, dy = f12M[0] - nutM[0], f12M[1] - nutM[1]
    neckLen = max(40.0, np.hypot(dx, dy))
    rot = (np.pi if dx < 0 else 0.0) - np.arctan2(dy, dx)
    while rot > np.pi:
        rot -= 2 * np.pi
    while rot < -np.pi:
        rot += 2 * np.pi
    srcX = nutM[0] + dx * 0.60
    srcY = nutM[1] + dy * 0.60
    sc = min(out_w * 0.64, out_h * 1.65) / neckLen
    c, s = np.cos(rot), np.sin(rot)
    return np.array([
        [sc * c, -sc * s, out_w * 0.5 - sc * (c * srcX - s * srcY)],
        [sc * s,  sc * c, out_h * 0.5 - sc * (s * srcX + c * srcY)],
    ], dtype=np.float64)


def M_3x3(W2x3):
    return np.vstack([W2x3.astype(np.float64), [0.0, 0.0, 1.0]])


def load_all(path, target_wh=None, as_mask=False):
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if target_wh is not None and (f.shape[1], f.shape[0]) != target_wh:
            interp = cv2.INTER_NEAREST if as_mask else cv2.INTER_AREA
            f = cv2.resize(f, target_wh, interpolation=interp)
        if as_mask:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127
        out.append(f)
    cap.release()
    return out, fps


def write_mp4(frames, path, fps, crf=20, preset="medium"):
    h, w = frames[0].shape[:2]
    g = int(round(fps))
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-g", str(g), "-keyint_min", str(g), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in frames:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def poly_fill_mask(H, M_g, wN, w12, u0, u1, v0, v1, shape=(540, 960)):
    pts_plane = [pl(u0, v0, wN, w12), pl(u1, v0, wN, w12), pl(u1, v1, wN, w12), pl(u0, v1, wN, w12)]
    pts_img = apply_H_pts(H, pts_plane)
    if M_g is not None:
        pts_img = (M_g[:2, :2] @ pts_img.T + M_g[:2, 2:3]).T
    m = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(m, [np.round(pts_img).astype(np.int32)], 255)
    return m


def grad_mag(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def smoothstep(a, b, x):
    t = np.clip((x - a) / max(1e-6, (b - a)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def warp_ok(W, ref_W=None, max_shift=58.0, sv_lo=0.84, sv_hi=1.16, max_jump=None, prev_W=None):
    probe = np.array([[150.0, 220.0, 1.0], [800.0, 220.0, 1.0], [150.0, 320.0, 1.0], [800.0, 320.0, 1.0]])
    q = (M_3x3(W) @ probe.T).T
    base = probe[:, :2] if ref_W is None else (M_3x3(ref_W) @ probe.T).T[:, :2]
    if float(np.abs(q[:, :2] - base).max()) >= max_shift:
        return False
    if max_jump is not None and prev_W is not None:
        qp = (M_3x3(prev_W) @ probe.T).T[:, :2]
        if float(np.abs(q[:, :2] - qp).max()) >= max_jump:
            return False
    sv = np.linalg.svd(W[:2, :2], compute_uv=False)
    return (sv_lo <= sv[1] and sv[0] <= sv_hi)


def build_clean_mosaic_roi(grays, valids, hand_ms, roi_mask, n_samp=45):
    T = len(grays)
    idxs = np.unique(np.linspace(0, T - 1, min(T, n_samp)).round().astype(int))
    ys, xs = np.where(roi_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rh, rw = y1 - y0, x1 - x0
    stack = np.full((len(idxs), rh, rw), np.nan, dtype=np.float32)
    for si, k in enumerate(idxs):
        ok = valids[k][y0:y1, x0:x1] & (~hand_ms[k][y0:y1, x0:x1])
        stack[si][ok] = grays[k][y0:y1, x0:x1][ok]
    cnt = np.sum(np.isfinite(stack), axis=0)
    cov_sub = cnt >= max(2, min(4, len(idxs) // 4))
    mos = np.zeros((540, 960), dtype=np.float32)
    cov = np.zeros((540, 960), dtype=bool)
    if cov_sub.any():
        sub_mos = np.zeros((rh, rw), dtype=np.float32)
        sub_mos[cov_sub] = np.nanmedian(stack[:, cov_sub], axis=0)
        mos[y0:y1, x0:x1] = sub_mos
        cov[y0:y1, x0:x1] = cov_sub
    return mos, cov


def ecc_half_res_step(tmpl_2, inp_2, mask_2, init_W2=None, mode=cv2.MOTION_AFFINE, max_shift=8.0):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 5e-4)
    W = np.eye(2, 3, dtype=np.float64) if init_W2 is None else init_W2.copy()
    if mask_2.sum() < 150:
        return -1.0, None
    modes = [mode] if mode == cv2.MOTION_TRANSLATION else [mode, cv2.MOTION_EUCLIDEAN, cv2.MOTION_TRANSLATION]
    probe2 = np.array([[75.0, 110.0, 1.0], [400.0, 110.0, 1.0], [75.0, 160.0, 1.0], [400.0, 160.0, 1.0]])
    for m_try in modes:
        try:
            Wi = W.copy()
            if m_try == cv2.MOTION_TRANSLATION:
                Wi = np.array([[1.0, 0.0, W[0, 2]], [0.0, 1.0, W[1, 2]]], dtype=np.float64)
            elif m_try == cv2.MOTION_EUCLIDEAN:
                U, _, Vt = np.linalg.svd(W[:2, :2])
                R = U @ Vt
                if np.linalg.det(R) < 0:
                    U[:, -1] *= -1
                    R = U @ Vt
                Wi = np.hstack([R, W[:2, 2:3]])
            cc, Wo = cv2.findTransformECC(tmpl_2, inp_2, Wi.astype(np.float32), m_try, crit, mask_2, 3)
            Wo = Wo.astype(np.float64)
            q = (M_3x3(Wo) @ probe2.T).T
            sv = np.linalg.svd(Wo[:2, :2], compute_uv=False)
            if cc >= 0.45 and float(np.abs(q[:, :2] - probe2[:, :2]).max()) < max_shift and 0.94 <= sv[1] and sv[0] <= 1.06:
                return float(cc), Wo
        except cv2.error:
            continue
    return -1.0, None


def pyr_affine_anchor(T_in, cov_in, T_kl, cov_kl, cbm_wide, cbm_tight, is_cleanboard):
    def clean_fill(im, cov):
        out = im.copy()
        if cov.any():
            out[~cov] = float(np.median(im[cov]))
        return out

    def norm_img(im, cov):
        f = clean_fill(im, cov)
        v = f[cov & cbm_wide]
        lo, hi = np.percentile(v, [2, 98])
        return np.clip((f - lo) / max(10.0, hi - lo) * 255.0, 0, 255).astype(np.float32)

    in_n = norm_img(T_in, cov_in)
    kl_n = norm_img(T_kl, cov_kl)

    in4 = cv2.GaussianBlur(cv2.resize(in_n, (240, 135), interpolation=cv2.INTER_AREA), (7, 7), 1.8)
    kl4 = cv2.GaussianBlur(cv2.resize(kl_n, (240, 135), interpolation=cv2.INTER_AREA), (7, 7), 1.8)

    in_g = cv2.GaussianBlur(grad_mag(in_n), (5, 5), 1.0)
    kl_g = cv2.GaussianBlur(grad_mag(kl_n), (5, 5), 1.0)
    in_b = cv2.GaussianBlur(in_n, (5, 5), 1.0)
    kl_b = cv2.GaussianBlur(kl_n, (5, 5), 1.0)

    w_g = 0.65 if is_cleanboard else 0.35

    def comb(b, g):
        gn = g * (255.0 / max(10.0, float(np.percentile(g[cbm_wide], 99))))
        return ((1.0 - w_g) * b + w_g * np.clip(gn, 0, 255)).astype(np.float32)

    in1 = comb(in_b, in_g)
    kl1 = comb(kl_b, kl_g)
    in2 = cv2.GaussianBlur(cv2.resize(in1, (480, 270), interpolation=cv2.INTER_AREA), (5, 5), 1.0)
    kl2 = cv2.GaussianBlur(cv2.resize(kl1, (480, 270), interpolation=cv2.INTER_AREA), (5, 5), 1.0)

    k9 = np.ones((9, 9), np.uint8)
    m_in_1 = cv2.erode((cbm_wide & cov_in).astype(np.uint8), k9) > 0
    m_kl_1 = cv2.erode((cbm_wide & cov_kl).astype(np.uint8), k9) > 0
    m_in_t = cv2.erode((cbm_tight & cov_in).astype(np.uint8), k9) > 0

    crit4 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
    crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    crit1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)

    D4 = np.diag([0.25, 0.25, 1.0])
    D4i = np.diag([4.0, 4.0, 1.0])
    D2 = np.diag([0.5, 0.5, 1.0])
    D2i = np.diag([2.0, 2.0, 1.0])

    m4_in = cv2.resize(m_in_1.astype(np.uint8), (240, 135), interpolation=cv2.INTER_NEAREST)
    m4_kl = cv2.resize(m_kl_1.astype(np.uint8), (240, 135), interpolation=cv2.INTER_NEAREST)
    m2_in = cv2.resize(m_in_1.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST)
    m2_kl = cv2.resize(m_kl_1.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST)

    W_L4 = np.eye(2, 3, dtype=np.float64)
    W4 = np.eye(2, 3, dtype=np.float64)
    for mode in (cv2.MOTION_TRANSLATION, cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):
        m4 = ((cv2.warpAffine(m4_in, W4, (240, 135), flags=cv2.INTER_NEAREST) > 0) & (m4_kl > 0)).astype(np.uint8)
        if m4.sum() < 80:
            break
        try:
            _, W4_new = cv2.findTransformECC(in4, kl4, W4.astype(np.float32), mode, crit4, m4, 3)
            Wc = (D4i @ M_3x3(W4_new.astype(np.float64)) @ D4)[:2]
            if warp_ok(Wc, max_shift=85.0, sv_lo=0.72, sv_hi=1.55):
                W4 = W4_new.astype(np.float64)
                W_L4 = Wc
        except cv2.error:
            pass

    def refine_from(W_start):
        Wc = W_start.copy()
        W2 = (D2 @ M_3x3(Wc) @ D2i)[:2]
        m2 = ((cv2.warpAffine(m2_in, W2, (480, 270), flags=cv2.INTER_NEAREST) > 0) & (m2_kl > 0)).astype(np.uint8)
        if m2.sum() > 250:
            try:
                _, W2n = cv2.findTransformECC(in2, kl2, W2.astype(np.float32), cv2.MOTION_AFFINE, crit2, m2, 3)
                cand = (D2i @ M_3x3(W2n.astype(np.float64)) @ D2)[:2]
                if warp_ok(cand, max_shift=85.0, sv_lo=0.72, sv_hi=1.55):
                    Wc = cand
            except cv2.error:
                pass
        m1 = ((cv2.warpAffine(m_in_t.astype(np.uint8), Wc, (960, 540), flags=cv2.INTER_NEAREST) > 0) & m_kl_1).astype(np.uint8)
        if m1.sum() > 800:
            try:
                cc1, W1n = cv2.findTransformECC(in1, kl1, Wc.astype(np.float32), cv2.MOTION_AFFINE, crit1, m1, 3)
                W1n = W1n.astype(np.float64)
                if warp_ok(W1n, max_shift=85.0, sv_lo=0.72, sv_hi=1.55):
                    return float(cc1), W1n
            except cv2.error:
                pass
        return -1.0, Wc

    best_cc, best_W = refine_from(W_L4)
    if best_cc < 0.78:
        candidates = []
        for dx_off in (-24.0, -14.0, 14.0, 24.0):
            Wt = W_L4.copy()
            Wt[0, 2] += dx_off
            candidates.append(Wt)
        for sx in (0.94, 0.97, 1.00, 1.03, 1.06):
            for dx in (-12.0, 0.0, 12.0):
                candidates.append(np.array([[sx, 0.0, 800.0 * (1.0 - sx) + dx], [0.0, 1.0, 0.0]], dtype=np.float64))
        for sy in (1.15, 1.30, 1.42):
            for sh in (0.0, 0.10):
                candidates.append(np.array([[1.0, sh, -254.0 * sh], [0.0, sy, 254.0 * (1.0 - sy)]], dtype=np.float64))
        candidates.append(np.eye(2, 3, dtype=np.float64))
        for Wcand in candidates:
            cc_t, W_t = refine_from(Wcand)
            if cc_t > best_cc:
                best_cc, best_W = cc_t, W_t

    return best_cc, best_W, clean_fill(T_kl, cov_kl)


def ecc_lock_frame(ref_b, ref_2, inp_1, inp_2, tmpl_mask_base, val_1, hm_1, init_list, last_good_W, ref_anc_W=None):
    crit1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 4e-4)
    crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 5e-4)
    D2 = np.diag([0.5, 0.5, 1.0])
    D2i = np.diag([2.0, 2.0, 1.0])
    canon_m = ((tmpl_mask_base > 0) & (~hm_1)).astype(np.uint8)
    A_anc_inv = np.linalg.inv(ref_anc_W[:2, :2]) if ref_anc_W is not None else None
    M_anc3 = M_3x3(ref_anc_W) if ref_anc_W is not None else None
    M_anc3_inv = np.linalg.inv(M_anc3) if M_anc3 is not None else None

    def scale_locked(W):
        if A_anc_inv is None:
            return True
        sv_rel = np.linalg.svd(W[:2, :2] @ A_anc_inv, compute_uv=False)
        if sv_rel[1] < 0.72 or sv_rel[0] > 1.50:
            return False
        return (sv_rel[0] / max(1e-6, sv_rel[1])) <= 1.055

    # Lazy W_anc-prewarped rigid fallback cache (preserves exact W_anc aspect ratio -> ZERO neck squash!)
    pre_cache = {}
    def get_pre(s_iso_q):
        if s_iso_q not in pre_cache and ref_anc_W is not None:
            S_iso = np.array([[s_iso_q, 0.0, 480.0 * (1.0 - s_iso_q)], [0.0, s_iso_q, 270.0 * (1.0 - s_iso_q)], [0.0, 0.0, 1.0]], dtype=np.float64)
            M_base3 = M_anc3 @ S_iso
            W_base = M_base3[:2]
            inp_pre = cv2.warpAffine(inp_1, W_base, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            val_pre = cv2.warpAffine(val_1.astype(np.uint8), W_base, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            hm_pre = cv2.warpAffine(hm_1.astype(np.uint8), W_base, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            pre_cache[s_iso_q] = (M_base3, np.linalg.inv(M_base3), inp_pre, val_pre, hm_pre)
        return pre_cache.get(s_iso_q)

    def try_rigid_on_anc(Wi):
        if ref_anc_W is None:
            return -1.0, None
        W_rel0 = (M_anc3_inv @ M_3x3(Wi))[:2]
        s_iso = float(np.clip(np.sqrt(max(0.5, abs(np.linalg.det(W_rel0[:2, :2])))), 0.75, 1.45))
        s_iso_q = round(s_iso, 2)
        pre = get_pre(s_iso_q)
        if pre is None:
            return -1.0, None
        M_base3, M_base3_inv, inp_pre, val_pre, hm_pre = pre
        W_rel = (M_base3_inv @ M_3x3(Wi))[:2]
        U, _, Vt = np.linalg.svd(W_rel[:2, :2])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        W_e0 = np.hstack([R, W_rel[:2, 2:3]])
        m_pre = ((cv2.warpAffine(tmpl_mask_base, W_e0, (960, 540), flags=cv2.INTER_NEAREST) > 0) & val_pre & (~hm_pre)).astype(np.uint8)
        if m_pre.sum() < 500:
            return -1.0, None
        for mode in (cv2.MOTION_EUCLIDEAN, cv2.MOTION_TRANSLATION):
            try:
                Wt = np.array([[1.0, 0.0, W_e0[0, 2]], [0.0, 1.0, W_e0[1, 2]]], dtype=np.float64) if mode == cv2.MOTION_TRANSLATION else W_e0.copy()
                cc, We = cv2.findTransformECC(ref_b, inp_pre, Wt.astype(np.float32), mode, crit1, m_pre, 3)
                Wo = (M_base3 @ M_3x3(We.astype(np.float64)))[:2]
                if cc >= 0.52 and warp_ok(Wo, max_shift=140.0, sv_lo=0.72, sv_hi=1.55, max_jump=26.0 if last_good_W is not None else None, prev_W=last_good_W):
                    return float(cc), Wo
            except cv2.error:
                continue
        return -1.0, None

    def try_full(Wi):
        m_in_inp = ((cv2.warpAffine(canon_m, Wi, (960, 540), flags=cv2.INTER_NEAREST) > 0) & val_1 & (~hm_1)).astype(np.uint8)
        if m_in_inp.sum() >= 500:
            try:
                cc, Wo = cv2.findTransformECC(ref_b, inp_1, Wi.astype(np.float32), cv2.MOTION_AFFINE, crit1, m_in_inp, 3)
                Wo = Wo.astype(np.float64)
                if (
                    cc >= 0.52
                    and scale_locked(Wo)
                    and warp_ok(Wo, max_shift=140.0, sv_lo=0.72, sv_hi=1.55, max_jump=26.0 if last_good_W is not None else None, prev_W=last_good_W)
                ):
                    return float(cc), Wo
            except cv2.error:
                pass
        # Rigid fallback in W_anc-prewarped space (guaranteed zero Y-squash!)
        cc_r, Wo_r = try_rigid_on_anc(Wi)
        if Wo_r is not None:
            return cc_r, Wo_r
        if ref_anc_W is None and m_in_inp.sum() >= 500:
            for mode in (cv2.MOTION_EUCLIDEAN, cv2.MOTION_TRANSLATION):
                try:
                    W_try = Wi.copy()
                    if mode == cv2.MOTION_TRANSLATION:
                        W_try = np.array([[1.0, 0.0, Wi[0, 2]], [0.0, 1.0, Wi[1, 2]]], dtype=np.float64)
                    else:
                        U, _, Vt = np.linalg.svd(Wi[:2, :2])
                        R = U @ Vt
                        if np.linalg.det(R) < 0:
                            U[:, -1] *= -1; R = U @ Vt
                        W_try = np.hstack([R, Wi[:2, 2:3]])
                    cc, Wo = cv2.findTransformECC(ref_b, inp_1, W_try.astype(np.float32), mode, crit1, m_in_inp, 3)
                    Wo = Wo.astype(np.float64)
                    if cc >= 0.52 and warp_ok(Wo, max_shift=95.0, sv_lo=0.72, sv_hi=1.55, max_jump=22.0 if last_good_W is not None else None, prev_W=last_good_W):
                        return float(cc), Wo
                except cv2.error:
                    continue
        return -1.0, None

    for Wi in init_list:
        if Wi is None:
            continue
        cc, Wo = try_full(Wi)
        if Wo is not None:
            return cc, Wo

    # 1/2-res recovery from last_good_W (or first valid init) then retry 1/1-res
    W_rec_base = last_good_W if last_good_W is not None else init_list[0]
    if W_rec_base is not None:
        canon2 = cv2.resize(canon_m, (480, 270), interpolation=cv2.INTER_NEAREST)
        val2 = cv2.resize(val_1.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
        hm2 = cv2.resize(hm_1.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
        W2 = (D2 @ M_3x3(W_rec_base) @ D2i)[:2]
        for mode in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
            m2 = ((cv2.warpAffine(canon2, W2, (480, 270), flags=cv2.INTER_NEAREST) > 0) & val2 & (~hm2)).astype(np.uint8)
            if m2.sum() < 150:
                break
            try:
                W_try2 = np.array([[1.0, 0.0, W2[0, 2]], [0.0, 1.0, W2[1, 2]]], dtype=np.float64) if mode == cv2.MOTION_TRANSLATION else W2
                _, W2n = cv2.findTransformECC(ref_2, inp_2, W_try2.astype(np.float32), mode, crit2, m2, 3)
                Wc = (D2i @ M_3x3(W2n.astype(np.float64)) @ D2)[:2]
                if scale_locked(Wc) and warp_ok(Wc, max_shift=140.0, sv_lo=0.72, sv_hi=1.55):
                    W2 = W2n.astype(np.float64)
            except cv2.error:
                pass
        W_rec = (D2i @ M_3x3(W2) @ D2)[:2]
        cc, Wo = try_full(W_rec)
        if Wo is not None:
            return cc, Wo
    return -1.0, None


def process_chunk(tag, ch_name, kpath, ipath, a, b, hand_ms, M_gs, H_mid, wN, w12, src_fps, is_cleanboard):
    t0 = time.time()
    n_real = b - a
    kf, kl_fps = load_all(kpath, target_wh=(960, 540), as_mask=False)
    cin_fs, _ = load_all(ipath, target_wh=(960, 540), as_mask=False)
    cin_real = cin_fs[:n_real]
    T_kl = len(kf)

    # 1) DP hand-motion temporal alignment (24fps -> clip fps) on real non-mirrored frames
    cin_g480 = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in cin_real])
    ckl_g480 = np.stack([cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in kf])
    sm_480 = np.stack([cv2.resize(hand_ms[a + i].astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for i in range(n_real)])
    k_of_j = fit_smooth_alignment(cin_g480, ckl_g480, sm_480, src_fps, kl_fps, chunk_name=f"{tag}_{ch_name}[{a}..{b-1}]")
    del cin_g480, ckl_g480, sm_480

    # Trim mirrored padding frames beyond real clip end (e.g. sk1_tailB frames 73..88)
    T_use = min(T_kl, int(np.ceil(float(k_of_j.max()))) + 3)
    kf = kf[:T_use]
    if T_use < T_kl:
        print(f"    [{tag}_{ch_name}] Trimmed mirrored tail frames {T_use}..{T_kl-1} -> T_use={T_use}", flush=True)

    # Canonical board masks (fixed in canonical space since gimbal freezes nut..f12!)
    M_mid = M_gs[len(M_gs) // 2]
    u_min_w = -0.020 if is_cleanboard else -0.055
    cbm = poly_fill_mask(H_mid, M_mid, wN, w12, -0.015, float(uOf(19.5)), -0.14, 1.18) > 0
    cbm_tight = poly_fill_mask(H_mid, M_mid, wN, w12, -0.018, float(uOf(19.5)), -0.25, 1.30) > 0
    cbm_wide = poly_fill_mask(H_mid, M_mid, wN, w12, u_min_w, float(uOf(20.5)), -0.75, 1.80) > 0

    k33 = np.ones((33, 33), np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    ones_src = np.ones((540, 960), np.uint8) * 255
    ones_src[:8, :] = 0; ones_src[-8:, :] = 0; ones_src[:, :8] = 0; ones_src[:, -8:] = 0

    # 2) Warp every native 24fps Kling frame into initial canonical gimbaled frame + track valid/hand masks
    j_arr = np.arange(n_real, dtype=np.float64)
    gk_inits_bgr = []
    gk_inits_gray = []
    val_k = []
    hm_k = []
    for k in range(T_use):
        j_k = int(np.clip(round(np.interp(float(k), k_of_j, j_arr)), 0, n_real - 1))
        fi = a + j_k
        M = M_gs[fi]
        wk = cv2.warpAffine(kf[k], M, (960, 540), flags=cv2.INTER_LINEAR)
        vk = cv2.warpAffine(ones_src, M, (960, 540), flags=cv2.INTER_NEAREST) > 127
        wh = cv2.dilate(cv2.warpAffine(hand_ms[fi].astype(np.uint8), M, (960, 540), flags=cv2.INTER_NEAREST), k33) > 0
        gk_inits_bgr.append(wk)
        gk_inits_gray.append(cv2.cvtColor(wk, cv2.COLOR_BGR2GRAY).astype(np.float32))
        val_k.append(vk)
        hm_k.append(wh)

    inp1s = [cv2.GaussianBlur(g, (5, 5), 1.0) for g in gk_inits_gray]
    inp2s = [cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA) for g in inp1s]
    D2 = np.diag([0.5, 0.5, 1.0])
    D2i = np.diag([2.0, 2.0, 1.0])

    # Stage A: Sequential 1/2-res chain from k_mid outward -> zero-smear ROI mosaic T_kl_sharp
    k_mid = T_use // 2
    W_chain2 = [np.eye(2, 3, dtype=np.float64) for _ in range(T_use)]
    cbm_w2 = cv2.resize(cbm_wide.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
    val2 = [cv2.resize(v.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for v in val_k]
    hm2 = [cv2.resize(h.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0 for h in hm_k]

    def step_pair(k_prev, k_cur):
        m2 = (cbm_w2 & val2[k_cur] & val2[k_prev] & (~hm2[k_cur]) & (~hm2[k_prev])).astype(np.uint8)
        _, dW = ecc_half_res_step(inp2s[k_prev], inp2s[k_cur], m2, init_W2=None, mode=cv2.MOTION_AFFINE, max_shift=8.0)
        if dW is None:
            dW = np.eye(2, 3, dtype=np.float64)
        return (M_3x3(dW) @ M_3x3(W_chain2[k_prev]))[:2]

    for k in range(k_mid + 1, T_use):
        W_chain2[k] = step_pair(k - 1, k)
    for k in range(k_mid - 1, -1, -1):
        W_chain2[k] = step_pair(k + 1, k)
    W_chain = [(D2i @ M_3x3(W2) @ D2)[:2] for W2 in W_chain2]

    wg_a = [cv2.warpAffine(gk_inits_gray[k], W_chain[k], (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for k in range(T_use)]
    wv_a = [cv2.warpAffine(val_k[k].astype(np.uint8), W_chain[k], (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0 for k in range(T_use)]
    wh_a = [cv2.warpAffine(hm_k[k].astype(np.uint8), W_chain[k], (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0 for k in range(T_use)]
    T_kl_sharp, cov_kl = build_clean_mosaic_roi(wg_a, wv_a, wh_a, cbm_wide, n_samp=45)

    # Clean T_in mosaic from cin_real
    gi_grays, val_i, hm_i = [], [], []
    samp_j = np.unique(np.linspace(0, n_real - 1, min(n_real, 40)).round().astype(int))
    for j in samp_j:
        M = M_gs[a + j]
        wi = cv2.warpAffine(cv2.cvtColor(cin_real[j], cv2.COLOR_BGR2GRAY), M, (960, 540), flags=cv2.INTER_LINEAR).astype(np.float32)
        vi = cv2.warpAffine(ones_src, M, (960, 540), flags=cv2.INTER_NEAREST) > 127
        wh = cv2.dilate(cv2.warpAffine(hand_ms[a + j].astype(np.uint8), M, (960, 540), flags=cv2.INTER_NEAREST), k33) > 0
        gi_grays.append(wi); val_i.append(vi); hm_i.append(wh)
    T_in, cov_in = build_clean_mosaic_roi(gi_grays, val_i, hm_i, cbm_wide, n_samp=40)

    # Stage B: 3-level pyramid multi-start AFFINE anchor T_kl_sharp -> T_in
    anc_cc, W_anc, T_kl_filled = pyr_affine_anchor(T_in, cov_in, T_kl_sharp, cov_kl, cbm_wide, cbm_tight, is_cleanboard)
    assert anc_cc >= 0.62, f"{tag}_{ch_name}: Stage B anchor failed (anc_cc={anc_cc:.3f})"
    ref_b = cv2.warpAffine(cv2.GaussianBlur(T_kl_filled, (5, 5), 1.0), W_anc, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ref_2 = cv2.resize(ref_b, (480, 270), interpolation=cv2.INTER_AREA)
    cov_ref = cv2.erode((cv2.warpAffine(cov_kl.astype(np.uint8), W_anc, (960, 540), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0).astype(np.uint8), k7) > 0

    sv_a = np.linalg.svd(W_anc[:2, :2], compute_uv=False)
    ang_a = np.degrees(np.arctan2(W_anc[1, 0], W_anc[0, 0]))
    vis = np.zeros((540, 960, 3), np.uint8)
    vis[..., 1] = np.clip(T_in, 0, 255).astype(np.uint8)
    vis[..., 0] = np.clip(ref_b, 0, 255).astype(np.uint8)
    vis[..., 2] = np.clip(ref_b, 0, 255).astype(np.uint8)
    cv2.putText(vis, f"{tag}_{ch_name} anc_cc={anc_cc:.3f} sc={sv_a[0]:.3f} rot={ang_a:+.2f}d", (12, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    anc_strip = cv2.resize(vis[175:365, :], (720, 142))

    # Stage C: Outward-from-k_mid full-res 960x540 lock onto ref_b using input-space mask
    Ws_init = [(M_3x3(W_chain[k]) @ M_3x3(W_anc))[:2] for k in range(T_use)]
    Ws_final = [None] * T_use
    ccs = np.zeros(T_use, dtype=np.float64)
    tmpl_mask_base = (cbm_tight & cov_ref).astype(np.uint8)

    cc_m, W_m = ecc_lock_frame(ref_b, ref_2, inp1s[k_mid], inp2s[k_mid], tmpl_mask_base, val_k[k_mid], hm_k[k_mid], [Ws_init[k_mid]], None, ref_anc_W=W_anc)
    if W_m is not None:
        Ws_final[k_mid] = W_m
        ccs[k_mid] = cc_m
    last_good = Ws_final[k_mid] if Ws_final[k_mid] is not None else Ws_init[k_mid]
    for k in range(k_mid + 1, T_use):
        cc, W = ecc_lock_frame(ref_b, ref_2, inp1s[k], inp2s[k], tmpl_mask_base, val_k[k], hm_k[k], [last_good, Ws_init[k]], last_good, ref_anc_W=W_anc)
        if W is not None:
            Ws_final[k] = W; ccs[k] = cc; last_good = W
    last_good = Ws_final[k_mid] if Ws_final[k_mid] is not None else Ws_init[k_mid]
    for k in range(k_mid - 1, -1, -1):
        cc, W = ecc_lock_frame(ref_b, ref_2, inp1s[k], inp2s[k], tmpl_mask_base, val_k[k], hm_k[k], [last_good, Ws_init[k]], last_good, ref_anc_W=W_anc)
        if W is not None:
            Ws_final[k] = W; ccs[k] = cc; last_good = W

    good_idx = [k for k in range(T_use) if Ws_final[k] is not None]
    print(f"    [{tag}_{ch_name}] scale-locked ECC good={len(good_idx)}/{T_use} (med_cc={np.median(ccs[good_idx]) if good_idx else 0:.3f})", flush=True)
    assert len(good_idx) >= 0.85 * T_use, f"{tag}_{ch_name}: too few good ECC frames ({len(good_idx)}/{T_use})"
    if len(good_idx) < T_use:
        W_arr = np.zeros((T_use, 2, 3), dtype=np.float64)
        for r_i in range(2):
            for c_i in range(3):
                W_arr[:, r_i, c_i] = np.interp(np.arange(T_use), good_idx, [Ws_final[k][r_i, c_i] for k in good_idx])
        Ws_final = [W_arr[k] for k in range(T_use)]

    # Warp every native Kling frame & exact valid mask onto canonical locked space
    G_kl = [cv2.warpAffine(gk_inits_bgr[k], Ws_final[k], (960, 540), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) for k in range(T_use)]
    V_kl = [
        cv2.erode(cv2.warpAffine(val_k[k].astype(np.uint8) * 255, Ws_final[k], (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), k3)
        for k in range(T_use)
    ]
    G_kl_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in G_kl]

    vn_res = []
    dis_chk = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for k in range(1, T_use, 2):
        fl = dis_chk.calc(G_kl_gray[k - 1], G_kl_gray[k], None)
        nm = cbm & cov_ref & (V_kl[k] > 200) & (~hm_k[k]) & (G_kl_gray[k] > 12)
        if nm.sum() > 500:
            vn_res.append(float(np.median(np.hypot(fl[nm, 0], fl[nm, 1]))))
    print(
        f"    [{tag}_{ch_name}] anc_cc={anc_cc:.3f} | locked {len(good_idx)}/{T_use}f (med_cc={np.median(ccs[good_idx]):.3f}), neck_res med={np.median(vn_res):.3f}px p90={np.percentile(vn_res, 90):.3f}px ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 3) Ghost-gated optical-flow resampling 24fps -> src_fps in frozen-neck canonical space!
    #    Only blends warped frames when hand motion is small & flow-consistent; snaps to nearest
    #    crisp native Kling frame on fast chord slides/jumps -> ZERO double-hand ghosts!
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gy, gx = np.mgrid[0:540, 0:960].astype(np.float32)
    flow_cache = {}
    k21 = np.ones((21, 21), np.uint8)

    def get_pair_flow(i0, i1):
        key = (i0, i1)
        if key not in flow_cache:
            f01 = dis.calc(G_kl_gray[i0], G_kl_gray[i1], None)
            f10 = dis.calc(G_kl_gray[i1], G_kl_gray[i0], None)
            vx = np.clip(0.5 * (f01[..., 0] - f10[..., 0]), -20.0, 20.0).astype(np.float32)
            vy = np.clip(0.5 * (f01[..., 1] - f10[..., 1]), -20.0, 20.0).astype(np.float32)
            # Forward-backward consistency magnitude (approx symmetric sum |f01 + f10|)
            fb_err = np.hypot(f01[..., 0] + f10[..., 0], f01[..., 1] + f10[..., 1]).astype(np.float32)
            flow_cache[key] = (vx, vy, fb_err)
        return flow_cache[key]

    out_canon = []
    out_valid = []
    n_snapped = 0
    n_blended = 0
    for j in range(n_real):
        kf_val = float(np.clip(k_of_j[j], 0.0, T_use - 1.0))
        i0 = int(np.floor(kf_val))
        i1 = min(T_use - 1, i0 + 1)
        alpha = kf_val - i0
        if i0 == i1 or alpha < 0.04:
            out_canon.append(G_kl[i0])
            out_valid.append(V_kl[i0])
        elif alpha > 0.96:
            out_canon.append(G_kl[i1])
            out_valid.append(V_kl[i1])
        else:
            vx, vy, fb_err = get_pair_flow(i0, i1)
            w0 = cv2.remap(G_kl[i0], (gx - alpha * vx), (gy - alpha * vy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            w1 = cv2.remap(G_kl[i1], (gx + (1.0 - alpha) * vx), (gy + (1.0 - alpha) * vy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            # Evaluate ghost risk inside the hand region
            hm_j = hm_k[i0] | hm_k[i1]
            if hm_j.sum() > 200:
                hand_diff = np.abs(w0 - w1).mean(axis=2)[hm_j]
                p95_diff = float(np.percentile(hand_diff, 95))
                p95_flow = float(np.percentile(np.hypot(vx[hm_j], vy[hm_j]), 95))
                p90_fb = float(np.percentile(fb_err[hm_j], 90))
            else:
                p95_diff, p95_flow, p90_fb = 0.0, 0.0, 0.0
            if p95_diff > 15.0 or p95_flow > 10.0 or p90_fb > 2.5:
                # Fast move or inconsistent flow -> snap cleanly to nearest crisp native Kling frame!
                i_near = i0 if alpha < 0.5 else i1
                out_canon.append(G_kl[i_near])
                out_valid.append(V_kl[i_near])
                n_snapped += 1
            else:
                out_canon.append(np.clip((1.0 - alpha) * w0 + alpha * w1, 0, 255).astype(np.uint8))
                out_valid.append(np.minimum(V_kl[i0], V_kl[i1]))
                n_blended += 1
    print(f"    [{tag}_{ch_name}] 24->25fps resample: {n_blended} flow-blended, {n_snapped} crisp-snapped (zero double-hand!)", flush=True)

    del kf, cin_fs, gk_inits_bgr, gk_inits_gray, G_kl, G_kl_gray, V_kl, flow_cache
    return out_canon, out_valid, cbm, anc_strip


def match_and_crossfade_seams(tag, chunk_outputs, overlaps, anchor_idx, canon_board_mask, hm_canon_list=None, real_canon_gray=None):
    """Zero-double-hand seam stitcher for fullneck clips (tom1, tom2):
    - Excludes clamped/frozen tail frames where Chunk A ran out of native Kling frames.
    - Picks a single optimal hand-switch frame cut_f (matched-cut when hands agree, or motion-masked + real-fidelity cut).
    - NEVER alpha-blends two hands: SAM U (|fA - fB| > 12) switches cleanly 100% A -> 100% B at cut_f,
      while static fretboard/background crossfades smoothly outside the hand.
    """
    N = max(b for _, _, _, _, b in chunk_outputs)
    seqs = [list(frames) for _, frames, _, _, _ in chunk_outputs]
    vals = [list(vmasks) for _, _, vmasks, _, _ in chunk_outputs]
    bounds = [(a, b) for _, _, _, a, b in chunk_outputs]
    k21 = np.ones((21, 21), np.uint8)
    k31 = np.ones((31, 31), np.uint8)

    seam_specs = []
    for i in range(len(seqs) - 1):
        a0, b0 = bounds[i]
        a1, b1 = bounds[i + 1]
        ov_a = max(a0, a1)
        ov_b = min(b0, b1)
        valid_ov_b = ov_b
        while valid_ov_b > ov_a + 3:
            fi_t = valid_ov_b - 1
            hm_t = (cv2.dilate(hm_canon_list[fi_t].astype(np.uint8), k21) > 0) if hm_canon_list is not None else np.ones((540, 960), bool)
            if hm_t.any():
                f_cur = seqs[i][fi_t - a0].astype(np.float32)
                f_prv = seqs[i][max(0, fi_t - 1 - a0)].astype(np.float32)
                if float(np.abs(f_cur - f_prv)[hm_t].mean()) < 0.25:
                    valid_ov_b -= 1
                    continue
            break

        fis = list(range(ov_a, valid_ov_b))
        diffs, motAs, motBs, corrAs, corrBs = [], [], [], [], []
        for fi in fis:
            hm = (cv2.dilate(hm_canon_list[fi].astype(np.uint8), k21) > 0) if hm_canon_list is not None else np.ones((540, 960), bool)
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

        if min(diffs) < 26.0:
            best_idx = min(range(len(fis)), key=lambda k: diffs[k] + 0.25 * motAs[k])
            mode_str = "matched-cut"
        else:
            def cut_cost(k):
                fid_pen = 0.0
                if real_canon_gray is not None:
                    for t in range(k):
                        fid_pen += max(0.0, corrBs[t] - corrAs[t])
                    for t in range(k, len(fis)):
                        fid_pen += max(0.0, corrAs[t] - corrBs[t])
                return diffs[k] - 0.70 * max(motAs[k], motBs[k]) + 8.0 * fid_pen
            best_idx = min(range(len(fis)), key=cut_cost)
            mode_str = "motion-masked-cut"

        cut_f = fis[best_idx]
        sa = max(ov_a, cut_f - 3)
        sb = min(valid_ov_b, max(sa + 5, cut_f + 4))
        sa = max(ov_a, min(sa, sb - 4))
        seam_specs.append((cut_f, sa, sb, ov_a, valid_ov_b))
        print(
            f"    [{tag}] Zero-ghost seam {i}->{i+1} ({mode_str}): cut_f={cut_f} (diff={diffs[best_idx]:.1f}, motA={motAs[best_idx]:.1f}, motB={motBs[best_idx]:.1f}) | board_fade=[{sa}..{sb-1}] inside valid [{ov_a}..{valid_ov_b-1}] (raw [{ov_a}..{ov_b-1}])",
            flush=True,
        )

    def match_chunk_to_ref(idx_mod, idx_ref, ov_a, ov_b):
        am, bm = bounds[idx_mod]
        ar, br = bounds[idx_ref]
        d_m = []
        d_r = []
        for fi in range(ov_a, ov_b):
            fm = seqs[idx_mod][fi - am].astype(np.float32)
            fr = seqs[idx_ref][fi - ar].astype(np.float32)
            vm = vals[idx_mod][fi - am] > 200
            vr = vals[idx_ref][fi - ar] > 200
            msk = canon_board_mask & vm & vr & (fr.mean(axis=2) > 22)
            if msk.sum() > 500:
                d_m.append(fm[msk].mean(axis=0))
                d_r.append(fr[msk].mean(axis=0))
        if not d_m:
            return
        delta = np.clip(np.mean(d_r, axis=0) - np.mean(d_m, axis=0), -14.0, 14.0)
        for j in range(len(seqs[idx_mod])):
            f = seqs[idx_mod][j].astype(np.float32)
            lum_w = np.clip((f.max(axis=2, keepdims=True) - 8.0) / 20.0, 0.0, 1.0)
            seqs[idx_mod][j] = np.clip(f + delta[None, None, :] * lum_w, 0, 255).astype(np.uint8)
        print(f"    [{tag}] Seam color align chunk {idx_mod} -> {idx_ref} on f={ov_a}..{ov_b-1}: delta_BGR=({delta[0]:+.1f},{delta[1]:+.1f},{delta[2]:+.1f})", flush=True)

    for i in range(anchor_idx - 1, -1, -1):
        match_chunk_to_ref(i, i + 1, seam_specs[i][3], seam_specs[i][4])
    for i in range(anchor_idx + 1, len(seqs)):
        match_chunk_to_ref(i, i - 1, seam_specs[i - 1][3], seam_specs[i - 1][4])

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
            an, bn = bounds[idx + 1]
            for fi in range(sa, sb):
                w_board = float(smoothstep(sa - 1, sb, fi))
                fA = seqs[idx][fi - a].astype(np.float32)
                fB = seqs[idx + 1][fi - an].astype(np.float32)
                if hm_canon_list is not None:
                    hm_u = hm_canon_list[fi] | hm_canon_list[max(0, fi - 1)] | hm_canon_list[min(N - 1, fi + 1)]
                else:
                    hm_u = np.zeros((540, 960), bool)
                diff_ab_m = np.abs(fA - fB).mean(axis=2) > 12.0
                diff_ab_m = cv2.morphologyEx(diff_ab_m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                hm_d = cv2.dilate((hm_u | diff_ab_m).astype(np.uint8) * 255, k31)
                m_hand = cv2.GaussianBlur(hm_d.astype(np.float32) / 255.0, (0, 0), 4.0)
                if fi < cut_f:
                    w_px = (w_board * (1.0 - m_hand))[..., None]
                else:
                    w_px = (1.0 - (1.0 - w_board) * (1.0 - m_hand))[..., None]
                out[fi] = np.clip(fA * (1.0 - w_px) + fB * w_px, 0, 255).astype(np.uint8)
                out_val[fi] = vals[idx][fi - a] if fi < cut_f else vals[idx + 1][fi - an]
    assert all(f is not None for f in out), f"{tag}: missing frame in splice!"
    return out, out_val


def rebuild_clip(cfg):
    tag = cfg["tag"]
    print(f"\n==================== REBUILDING {tag} ({cfg['src_rel']} -> {cfg['ai_rel']}) ====================", flush=True)
    hd_fs, src_fps = load_all(REPO + cfg["src_rel"], as_mask=False)
    hand_ms, _ = load_all(f"/tmp/sam/{tag}_sam.mp4", target_wh=(960, 540), as_mask=True)
    N = len(hd_fs)
    assert N == len(cfg["poses"]) and len(hand_ms) == N
    p_rows = cfg["poses"]
    wN, w12 = cfg["wNut"], cfg["w12"]
    M_gs = [gimbal_M(r, 960, 540) for r in p_rows]
    H_mid = H_from_row(p_rows[N // 2], wN, w12)

    chunk_outputs = []
    anc_strips = []
    canon_board_mask = None
    for ch_name, kpath, ipath, a, b in cfg["chunks"]:
        out_c, out_v, cbm, anc_strip = process_chunk(
            tag, ch_name, kpath, ipath, a, b, hand_ms, M_gs, H_mid, wN, w12, src_fps, cfg["is_cleanboard_kling"]
        )
        canon_board_mask = cbm
        chunk_outputs.append((ch_name, out_c, out_v, a, b))
        anc_strips.append(anc_strip)

    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hm_canon_list = [
        cv2.warpAffine(cv2.morphologyEx(hand_ms[i].astype(np.uint8) * 255, cv2.MORPH_CLOSE, k11), M_gs[i], (960, 540), flags=cv2.INTER_NEAREST) > 127
        for i in range(N)
    ]
    real_canon_gray = [
        cv2.cvtColor(cv2.warpAffine(hd_fs[i], M_gs[i], (960, 540), flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        for i in range(N)
    ]
    canon_full, valid_full = match_and_crossfade_seams(
        tag, chunk_outputs, cfg["overlaps"], cfg["anchor_idx"], canon_board_mask,
        hm_canon_list=hm_canon_list, real_canon_gray=real_canon_gray,
    )

    final_frames = []
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k5 = np.ones((5, 5), np.uint8)

    for fi in range(N):
        M = M_gs[fi]
        kl_w = cv2.warpAffine(canon_full[fi], M, (960, 540), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        valid_w = cv2.warpAffine(valid_full[fi], M, (960, 540), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32) / 255.0

        if cfg["is_cleanboard_kling"]:
            H = H_from_row(p_rows[fi], wN, w12)
            neck_outer = poly_fill_mask(H, None, wN, w12, -0.10, float(uOf(20.6)), -0.11, 1.15)
            neck_inner = poly_fill_mask(H, None, wN, w12, -0.015, float(uOf(20.5)), -0.10, 1.14) > 0
            hm_closed = cv2.morphologyEx(hand_ms[fi].astype(np.uint8) * 255, cv2.MORPH_CLOSE, k11)
            hm_dil = cv2.dilate(hm_closed, k5)
            fg_keep = neck_inner | (hm_closed > 0) | (kl_w.max(axis=2) >= 26)
            alpha_bin = ((neck_outer > 0) | (hm_dil > 0)).astype(np.float32) * fg_keep.astype(np.float32)
            alpha = (cv2.GaussianBlur(alpha_bin, (0, 0), 2.2) * valid_w)[..., None]
        else:
            alpha_bin = cv2.erode((valid_w > 0.95).astype(np.uint8) * 255, k7).astype(np.float32) / 255.0
            alpha = cv2.GaussianBlur(alpha_bin, (0, 0), 4.0)[..., None]

        comp = np.clip(kl_w.astype(np.float32) * alpha + hd_fs[fi].astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
        final_frames.append(comp)

    ai_path = REPO + cfg["ai_rel"]
    bak_path = AI_BAK + os.path.basename(ai_path)
    if os.path.exists(ai_path) and not os.path.exists(bak_path):
        shutil.copy2(ai_path, bak_path)
    write_mp4(final_frames, ai_path, fps=src_fps, crf=20, preset="medium")
    print(f"  [{tag}] Wrote {ai_path} ({os.path.getsize(ai_path)/1e6:.2f} MB, {N}f @ {src_fps:.1f}fps)", flush=True)
    return hd_fs, final_frames, hand_ms, anc_strips


def measure_jitter(tag, orig_fs, old_ai_fs, new_ai_fs, hand_ms, p_rows, f0, f1):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    res = {}
    for name, fs in [("ORIG", orig_fs), ("OLD_AI", old_ai_fs), ("NEW_FULLNECK", new_ai_fs)]:
        vs_h, vs_n = [], []
        prev_g = None
        for k in range(f0, f1):
            M = gimbal_M(p_rows[k], 480, 270)
            g = cv2.warpAffine(cv2.cvtColor(fs[k], cv2.COLOR_BGR2GRAY), M, (480, 270))
            hm = cv2.warpAffine(hand_ms[k].astype(np.uint8), M, (480, 270), flags=cv2.INTER_NEAREST) > 0
            hm_in = cv2.erode(hm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            neck_m = np.zeros((270, 480), bool)
            neck_m[110:160, 80:400] = True
            neck_m &= (~cv2.dilate(hm.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool))
            if prev_g is not None and hm_in.sum() > 50:
                fl = dis.calc(prev_g, g, None) * 2.0  # 960x540 px units
                vs_h.append([np.median(fl[hm_in, 0]), np.median(fl[hm_in, 1])])
                vs_n.append([np.median(fl[neck_m, 0]), np.median(fl[neck_m, 1])])
            prev_g = g
        arr = np.array(vs_h)
        acc = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        nm = np.linalg.norm(np.array(vs_n), axis=1)
        res[name] = (float(np.median(acc)), float(np.percentile(acc, 90)), float(np.median(nm)))
        print(f"  [{tag} f={f0}..{f1}] {name:12s}: hand jitter med={res[name][0]:.2f}px p90={res[name][1]:.2f}px | neck med={res[name][2]:.2f}px", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+", default=None, help="Subset of clips to rebuild (e.g. tom1 tom2)")
    parser.add_argument("--audit-only", action="store_true", help="Skip rebuild and run jitter + media audit on existing files")
    args = parser.parse_args()

    raw_js = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    p_sk1 = recs[1]["hdClips"][0]["p"]
    wN_m, w12_m = recs[1]["boardTracks"]["wNut"], recs[1]["boardTracks"]["w12"]
    p_tom1 = recs[0]["hdClips"][0]["p"]
    p_tom2 = recs[0]["hdClips"][1]["p"]
    wN_t, w12_t = recs[0]["boardTracks"]["wNut"], recs[0]["boardTracks"]["w12"]

    def tom_chunks(tag, N):
        sp = plan_chunks(N, 30.0)
        return [(f"c{i}", f"/tmp/kling_all8/{tag}/kling_c{i}.mp4", f"/tmp/kling_all8/{tag}/c{i}_720p.mp4", a, b)
                for i, (a, b, _, _, _) in enumerate(sp)]

    configs = [
        {
            "tag": "sk1",
            "src_rel": "media/margaret1_hd_w1.mp4",
            "ai_rel": "media/margaret1_hd_w1_ai.mp4",
            "poses": p_sk1, "wNut": wN_m, "w12": w12_m,
            "is_cleanboard_kling": True,
            "anchor_idx": 1,
            "chunks": [
                ("c0",      "/tmp/sk1_kling_full/kling_chunk0.mp4",       "/tmp/sk1_kling_full/chunk0_720p.mp4",         0, 240),
                ("c1",      "/tmp/sk1_kling_full/kling_chunk1.mp4",       "/tmp/sk1_kling_full/chunk1_720p.mp4",       228, 468),
                ("shoot5s", "/tmp/hand_shootout/raw_kling_out.mp4",       "/tmp/hand_shootout/input_kling_720p.mp4",   425, 550),
                ("tailA",   "/tmp/sk1_kling_full/kling_tailA.mp4",        "/tmp/sk1_kling_full/tailA_720p.mp4",        535, 635),
                ("tailB",   "/tmp/sk1_kling_full/kling_tailB.mp4",        "/tmp/sk1_kling_full/tailB_720p.mp4",        618, 694),
            ],
            "overlaps": [(228, 240), (428, 444), (535, 549), (619, 633)],
        },
        {
            "tag": "tom1",
            "src_rel": "media/tom_hd_w1.mp4",
            "ai_rel": "media/tom_hd_w1_ai.mp4",
            "poses": p_tom1, "wNut": wN_t, "w12": w12_t,
            "is_cleanboard_kling": False,
            "anchor_idx": 1,
            "chunks": tom_chunks("tom1", 502),
            "overlaps": [(135, 147), (267, 279), (399, 411)],
        },
        {
            "tag": "tom2",
            "src_rel": "media/tom_hd_w2.mp4",
            "ai_rel": "media/tom_hd_w2_ai.mp4",
            "poses": p_tom2, "wNut": wN_t, "w12": w12_t,
            "is_cleanboard_kling": False,
            "anchor_idx": 1,
            "chunks": tom_chunks("tom2", 286),
            "overlaps": [(135, 147), (234, 246)],
        },
    ]

    all_out = {}
    all_anc_strips = []

    if not args.audit_only:
        sel = set(args.clips) if args.clips else {c["tag"] for c in configs}
        for cfg in configs:
            if cfg["tag"] not in sel:
                continue
            hd_fs, new_fs, hand_ms, anc_strips = rebuild_clip(cfg)
            anc_path = f"/tmp/anc_{cfg['tag']}.jpg"
            cv2.imwrite(anc_path, np.vstack(anc_strips), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  [{cfg['tag']}] Saved {anc_path}", flush=True)
            all_anc_strips.extend(anc_strips)
            if args.clips is None:
                all_out[cfg["tag"]] = (hd_fs, new_fs, hand_ms, cfg)
        if args.clips is not None:
            return
    else:
        for cfg in configs:
            tag = cfg["tag"]
            hd_fs, _ = load_all(REPO + cfg["src_rel"], as_mask=False)
            new_fs, _ = load_all(REPO + cfg["ai_rel"], as_mask=False)
            hand_ms, _ = load_all(f"/tmp/sam/{tag}_sam.mp4", target_wh=(960, 540), as_mask=True)
            all_out[tag] = (hd_fs, new_fs, hand_ms, cfg)

    if all_anc_strips:
        while len(all_anc_strips) % 2 != 0:
            all_anc_strips.append(np.zeros((142, 720, 3), np.uint8))
        half = len(all_anc_strips) // 2
        anc_grid = np.vstack([np.hstack([all_anc_strips[i], all_anc_strips[i + half]]) for i in range(half)])
        cv2.imwrite("/tmp/fullneck_v2_anchors.jpg", anc_grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Saved /tmp/fullneck_v2_anchors.jpg", flush=True)

    # Quantitative BEFORE vs AFTER jitter audit + slow-mo comparison video + contact sheet
    print("\n=== QUANTITATIVE JITTER VERIFICATION ===", flush=True)
    for tag, f0, f1 in [("sk1", 370, 410), ("sk1", 445, 495), ("tom1", 150, 210), ("tom1", 300, 360), ("tom2", 50, 120)]:
        hd_fs, new_fs, hand_ms, cfg = all_out[tag]
        old_fs, _ = load_all(AI_BAK + os.path.basename(cfg["ai_rel"]), as_mask=False)
        measure_jitter(tag, hd_fs, old_fs, new_fs, hand_ms, cfg["poses"], f0, f1)

    # Render slow-mo 0.5x side-by-side comparison video for sk1 f=300..500 (includes t=72.6s user screenshot @ f=390!)
    hd_sk, new_sk, _, cfg_sk = all_out["sk1"]
    old_sk, _ = load_all(AI_BAK + "margaret1_hd_w1_ai.mp4", as_mask=False)
    demo_mp4 = ART + "sk1_fullneck_jitter_fix.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "1280x360", "-r", "12.5", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", demo_mp4,
    ], stdin=subprocess.PIPE)
    for k in range(300, 500):
        r = cfg_sk["poses"][k]
        M = gimbal_M(r, 640, 360)
        Z = np.array([[1.45, 0, -640 * 0.22], [0, 1.45, -360 * 0.24]], dtype=np.float64)
        Mz = (M_3x3(Z) @ M_3x3(M))[:2]
        w_old = cv2.warpAffine(old_sk[k], Mz, (640, 360), flags=cv2.INTER_CUBIC)
        w_new = cv2.warpAffine(new_sk[k], Mz, (640, 360), flags=cv2.INTER_CUBIC)
        cv2.putText(w_old, f"OLD Masked Hand ({57+k/25:.1f}s, 0.5x)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 170, 255), 2, cv2.LINE_AA)
        cv2.putText(w_new, f"NEW Neck-Locked Full Kling ({57+k/25:.1f}s, 0.5x)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 140), 2, cv2.LINE_AA)
        ff.stdin.write(np.hstack([w_old, w_new]).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"Saved {demo_mp4} ({os.path.getsize(demo_mp4)/1e6:.2f} MB)", flush=True)

    # Diagnostic contact sheet across key moments & seams
    sheet_tiles = []
    for tag, flist in [("sk1", [100, 232, 390, 432, 542, 650]), ("tom1", [120, 250, 380]), ("tom2", [70, 180])]:
        hd_fs, new_fs, _, cfg = all_out[tag]
        old_fs, _ = load_all(AI_BAK + os.path.basename(cfg["ai_rel"]), as_mask=False)
        for k in flist:
            M = gimbal_M(cfg["poses"][k], 480, 270)
            a = cv2.warpAffine(old_fs[k], M, (480, 270), flags=cv2.INTER_AREA)
            b = cv2.warpAffine(new_fs[k], M, (480, 270), flags=cv2.INTER_AREA)
            cv2.putText(a, f"{tag} f={k} OLD AI", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 170, 255), 1, cv2.LINE_AA)
            cv2.putText(b, f"{tag} f={k} NEW FULL KLING", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 140), 1, cv2.LINE_AA)
            sheet_tiles.append(np.hstack([a, b]))
    while len(sheet_tiles) % 2 != 0:
        sheet_tiles.append(np.zeros((270, 960, 3), np.uint8))
    grid = np.vstack([np.hstack([sheet_tiles[i], sheet_tiles[i + 1]]) for i in range(0, len(sheet_tiles), 2)])
    cv2.imwrite("/tmp/fullneck_v2_diag.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved /tmp/fullneck_v2_diag.jpg", flush=True)


if __name__ == "__main__":
    main()
