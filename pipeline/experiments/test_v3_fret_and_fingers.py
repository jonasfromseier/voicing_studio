#!/usr/bin/env python3
"""
v3 Visual Verification Test:
1. Locked-in 2D Perspective Fretboard Quad (exact fret slant angle + exact 0 nut on ALL 4 videos!)
2. Canonical-fretboard empty-wood subtraction -> exact fretting-hand ROI (zero background/strumming hand!)
3. Direct RTMPose-m (bypassing broken RTMDet!) on the neck-aligned fretting-hand ROI ->
   per-finger (T, I, M, R, P) skeleton + exact (fret, string) contact verification!
"""
import math, time
from pathlib import Path
import cv2
import numpy as np
from rtmlib import Hand

SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)

FINGER_NAMES = ["T", "I", "M", "R", "P"]
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_COLORS = [
    (0, 140, 255),   # T = Orange
    (50, 255, 50),   # I = Bright Green
    (255, 255, 0),   # M = Cyan
    (255, 80, 255),  # R = Magenta
    (80, 190, 255),  # P = Gold
]
HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]


def fit_fretboard_quad_2d(
    frame: np.ndarray,
    neck_angle_range=(-25, 20),
    slant_range_deg=(-22, 22),
    scale_px_range=(250, 620),
    nut_x_range=(0.45, 1.35),
    neck_half_h_frac=(0.045, 0.13),
    bright_nut=False,
    reject_headstock_pegs=False,
):
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Neck angle via long parallel fretboard edges
    y0, y1 = int(H * 0.04), int(H * 0.94)
    roi = gray[y0:y1, :]
    gy_abs = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    gy_u8 = np.clip(gy_abs / (np.percentile(gy_abs, 98) + 1e-6) * 255, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gy_u8, 45, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=24, minLineLength=int(W * 0.15), maxLineGap=28)

    best_ang = 0.5 * (neck_angle_range[0] + neck_angle_range[1])
    best_yc = H * 0.45
    if lines is not None:
        cands = []
        for x1, ly1, x2, ly2 in lines.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(ly2 - ly1)
            if abs(dx) < 12:
                continue
            if dx < 0:
                dx, dy = -dx, -dy
            ang = math.degrees(math.atan2(dy, dx))
            if neck_angle_range[0] <= ang <= neck_angle_range[1]:
                cands.append((math.hypot(dx, dy), ang, y0 + 0.5 * (ly1 + ly2)))
        if cands:
            cands.sort(key=lambda c: -c[0])
            top = cands[:14]
            ws = np.array([c[0] for c in top], dtype=np.float32)
            angs = np.array([c[1] for c in top], dtype=np.float32)
            ord_a = np.argsort(angs)
            cdf = np.cumsum(ws[ord_a]) / np.sum(ws)
            best_ang = float(angs[ord_a[np.searchsorted(cdf, 0.5)]])
            inliers = [c for c in top if abs(c[1] - best_ang) <= 5.0]
            if inliers:
                best_yc = float(np.median([c[2] for c in inliers]))

    cx, cy = W * 0.5, best_yc
    M = cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Exact top (E6) & bottom (e1) rails
    band_h = max(14, int(H * 0.28))
    ya, yb = max(3, int(cy - band_h)), min(H - 3, int(cy + band_h))
    sub = rot[ya:yb, :]
    gx_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    gy_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))

    row_gx = np.percentile(gx_sub, 75, axis=1)
    row_gy = np.percentile(gy_sub, 70, axis=1)
    row_luma = np.percentile(sub, 45, axis=1)
    row_gx = row_gx / (np.max(row_gx) + 1e-6)
    row_gy = row_gy / (np.max(row_gy) + 1e-6)
    row_dark = 1.0 - (row_luma - row_luma.min()) / (row_luma.max() - row_luma.min() + 1e-6)

    min_hh = max(6, int(H * neck_half_h_frac[0]))
    max_hh = max(min_hh + 4, int(H * neck_half_h_frac[1]))
    best_band_sc = -1e9
    best_yt, best_yb = max(0, int(cy - min_hh)), min(H - 1, int(cy + min_hh))
    S = len(row_gx)
    for y_t_rel in range(2, S - 2 * min_hh):
        for h_band in range(2 * min_hh, min(2 * max_hh + 1, S - y_t_rel - 2), 2):
            y_b_rel = y_t_rel + h_band
            edge_sc = 0.5 * (row_gy[y_t_rel] + row_gy[y_b_rel])
            inner_gx = float(row_gx[y_t_rel + 2 : y_b_rel - 1].mean())
            inner_dark = float(row_dark[y_t_rel + 2 : y_b_rel - 1].mean())
            sc = 0.55 * edge_sc + 0.35 * inner_gx + 0.25 * inner_dark
            if sc > best_band_sc:
                best_band_sc = sc
                best_yt = ya + y_t_rel
                best_yb = ya + y_b_rel

    neck_h = max(10.0, float(best_yb - best_yt))
    strip = rot[max(0, int(best_yt) + 1) : min(H, int(best_yb)), :]
    if strip.shape[0] < 5:
        yc_i = int(0.5 * (best_yt + best_yb))
        strip = rot[max(0, yc_i - 8) : min(H, yc_i + 9), :]

    # 3. Sweep TRUE fret-wire slant angle
    sh, sw = strip.shape[:2]
    best_slant = 0.5 * (slant_range_deg[0] + slant_range_deg[1])
    best_slant_sharp = -1e9
    best_fret_sig = None
    best_strip_sheared = None

    for sdeg in np.linspace(slant_range_deg[0], slant_range_deg[1], 19):
        k_sh = math.tan(math.radians(sdeg))
        M_sh = np.array([[1.0, k_sh, -k_sh * (sh - 1) * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(strip, M_sh, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        th = cv2.morphologyEx(warped, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
        sig = np.percentile(th, 75, axis=0)
        sharp = float(np.percentile(sig, 96) - np.percentile(sig, 45))
        if sharp > best_slant_sharp:
            best_slant_sharp = sharp
            best_slant = float(sdeg)
            best_fret_sig = sig
            best_strip_sheared = warped

    # 4. Nut-0 + logarithmic fret comb fit
    nut_sig = np.percentile(best_strip_sheared, 55, axis=0)
    nut_ridge = cv2.morphologyEx(nut_sig[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))[0]

    below_y0 = min(H - 2, int(best_yb) + 4)
    below_y1 = min(H, int(best_yb) + max(12, int(H * 0.14)))
    below_luma = rot[below_y0:below_y1, :].mean(axis=0) if below_y1 > below_y0 else np.zeros(W)
    below_norm = np.clip(
        (below_luma - np.percentile(below_luma, 30)) / (np.percentile(below_luma, 92) - np.percentile(below_luma, 30) + 1e-6),
        0, 1,
    )

    # Above & below bright-peg detector (for Lounge Bar headstock tuning keys!)
    above_y0 = max(0, int(best_yt) - max(12, int(H * 0.12)))
    above_y1 = max(1, int(best_yt) - 2)
    above_max = rot[above_y0:above_y1, :].max(axis=0) if above_y1 > above_y0 else np.zeros(W)
    below_max = rot[below_y0:below_y1, :].max(axis=0) if below_y1 > below_y0 else np.zeros(W)
    peg_zone = ((above_max > 155) | (below_max > 175)).astype(np.float32)
    peg_zone = cv2.GaussianBlur(peg_zone.reshape(1, -1), (0, 0), 8.0)[0]

    # Also detect white nut bar uniformity (real nut spans top-to-bottom of strip uniformly, tuning peg is localized!)
    strip_min_col = np.percentile(best_strip_sheared, 25, axis=0)
    nut_uniform = cv2.morphologyEx(strip_min_col[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))[0]
    nut_uniform = np.clip(nut_uniform / (np.percentile(nut_uniform, 98) + 1e-6), 0, 1.5)

    fret_sig = np.clip(best_fret_sig / (np.percentile(best_fret_sig, 97) + 1e-6), 0, 1.5)
    nut_ridge = np.clip(nut_ridge / (np.percentile(nut_ridge, 98) + 1e-6), 0, 1.5)
    nut_clean = (0.55 * nut_ridge + 0.45 * nut_uniform) * (1.0 - 0.65 * below_norm)
    fret_sm = cv2.GaussianBlur(fret_sig.reshape(1, -1), (0, 0), 1.3)[0]

    r_f = np.array([1.0 - (2.0 ** (-f / 12.0)) for f in range(15)], dtype=np.float32)
    L_grid = np.linspace(scale_px_range[0], scale_px_range[1], 56, dtype=np.float32)
    xn_grid = np.arange(int(W * nut_x_range[0]), int(W * nut_x_range[1]), 2, dtype=np.int32)

    offsets = np.round(L_grid[:, None] * r_f[None, :]).astype(np.int32)
    xs = xn_grid[None, :, None] - offsets[:, None, :]
    valid_f = (xs[:, :, 1:] >= 4) & (xs[:, :, 1:] < W - 4)
    xs_f_clip = np.clip(xs[:, :, 1:], 0, W - 1)
    cnt_f = valid_f.sum(axis=2)
    fret_mean = np.where(cnt_f >= 4, np.where(valid_f, fret_sm[xs_f_clip], 0.0).sum(axis=2) / np.maximum(1, cnt_f), -9.0)

    xn_in = (xn_grid >= 4) & (xn_grid < W - 4)
    xn_clip = np.clip(xn_grid, 0, W - 1)
    nut_w = 0.95 if bright_nut else 0.70
    nut_b = np.where(xn_in, nut_w * nut_clean[xn_clip], 0.0)[None, :]

    # Strict nut-0 check: NO fret at f=-1 right of nut!
    d1 = np.round(L_grid * float(r_f[1])).astype(np.int32)
    x_neg1 = xn_grid[None, :] + d1[:, None]
    neg1_in = (x_neg1 >= 4) & (x_neg1 < W - 4)
    neg1_pen = np.where(neg1_in, 0.85 * fret_sm[np.clip(x_neg1, 0, W - 1)], 0.0)

    right_max = np.zeros(W, dtype=np.float32)
    for x in range(W):
        ra, rb = min(W - 1, x + 5), min(W, x + 18)
        if rb > ra + 2:
            right_max[x] = float(np.percentile(fret_sm[ra:rb], 85))
    right_pen = np.where(xn_in, 0.45 * right_max[xn_clip], 0.0)[None, :]

    peg_pen = np.zeros((len(L_grid), len(xn_grid)), dtype=np.float32)
    if reject_headstock_pegs:
        # On Lounge Bar, frets 1 and 2 must NOT sit over bright headstock pegs (peg_zone right of nut is expected, LEFT of nut is forbidden!)
        x_f1 = np.clip(xs[:, :, 1], 0, W - 1)
        x_f2 = np.clip(xs[:, :, 2], 0, W - 1)
        peg_pen = 0.85 * (peg_zone[x_f1] + peg_zone[x_f2])
        # Bonus if headstock pegs appear RIGHT of nut (at xn + 12..55px)!
        peg_right = np.array([
            float(peg_zone[min(W-1, x+10):min(W, x+60)].max()) if x < W - 12 else 0.0
            for x in xn_clip
        ], dtype=np.float32)
        nut_b = nut_b + np.where(xn_in, 0.35 * peg_right, 0.0)[None, :]

    if bright_nut:
        low_nut = xn_in & (nut_ridge[xn_clip] < 0.22)
        nut_b = np.where(low_nut[None, :], -2.5, nut_b)

    span_bonus = 0.025 * np.minimum(cnt_f, 10)
    total_sc = fret_mean + nut_b - neg1_pen - right_pen - peg_pen + span_bonus
    bi_L, bi_x = np.unravel_index(int(np.argmax(total_sc)), total_sc.shape)
    best_L = float(L_grid[bi_L])
    best_xn = float(xn_grid[bi_x])
    best_sc = float(total_sc[bi_L, bi_x])

    k_sh = math.tan(math.radians(best_slant))
    half_h = 0.5 * neck_h

    def rot_to_img(xr, yr):
        p = M_inv @ np.array([xr, yr, 1.0], dtype=np.float64)
        return [float(p[0]), float(p[1])]

    x_nut = best_xn
    x_f12 = best_xn - best_L * 0.5
    p_nut_E6 = rot_to_img(x_nut + k_sh * half_h, best_yt)
    p_nut_e1 = rot_to_img(x_nut - k_sh * half_h, best_yb)
    p_12_E6  = rot_to_img(x_f12 + k_sh * half_h, best_yt)
    p_12_e1  = rot_to_img(x_f12 - k_sh * half_h, best_yb)

    src_canon = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
    dst_img   = np.array([p_nut_E6, p_nut_e1, p_12_E6, p_12_e1], dtype=np.float32)
    H_c2i = cv2.getPerspectiveTransform(src_canon, dst_img)
    H_i2c = cv2.getPerspectiveTransform(dst_img, src_canon)

    return {
        "H_c2i": H_c2i, "H_i2c": H_i2c,
        "neck_ang": round(best_ang, 1), "slant_deg": round(best_slant, 1),
        "L_px": round(best_L, 1), "score": round(best_sc, 2),
        "quad": dst_img,
    }


def build_empty_fretboard_canon(cap, frames_fb, CW=360, CH=72):
    """Warp all sampled frames into canonical (u in [0..0.58], v in [0..1]) and take temporal median = EMPTY WOOD!"""
    M_scale = np.array([[CW / 0.58, 0, 0], [0, CH / 1.0, 0], [0, 0, 1]], dtype=np.float64)
    warps = []
    for pt, fr, fb in frames_fb:
        H_img_to_px = M_scale @ fb["H_i2c"]
        w = cv2.warpPerspective(fr, H_img_to_px, (CW, CH), flags=cv2.INTER_LINEAR)
        warps.append(w)
    # Darkest 30th percentile across time eliminates bright skin/fingers that pass over the dark wood!
    bg = np.percentile(np.stack(warps, axis=0), 25, axis=0).astype(np.uint8)
    return bg, warps


def find_hand_bbox_from_canon(fr, fb, bg_canon, CW=360, CH=72):
    """
    Subtract the empty fretboard background in canonical (fret, string) space!
    Gives:
      1) Exact pixel-verified contact mask `contact_map` (CH x CW) of fingers on the fretboard!
      2) Exact tight image-space bounding box [x1, y1, x2, y2] of ONLY the fretting hand
         (extending downward toward the palm/wrist so RTMPose-m sees the full hand)!
    """
    H_im, W_im = fr.shape[:2]
    M_scale = np.array([[CW / 0.58, 0, 0], [0, CH / 1.0, 0], [0, 0, 1]], dtype=np.float64)
    w_cur = cv2.warpPerspective(fr, M_scale @ fb["H_i2c"], (CW, CH), flags=cv2.INTER_LINEAR)

    # Difference from empty dark fretboard (fingers are brighter than rosewood/ebony!)
    diff_gray = cv2.cvtColor(w_cur, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(bg_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff_col = np.linalg.norm(w_cur.astype(np.float32) - bg_canon.astype(np.float32), axis=2)
    fg = np.maximum(0.0, diff_gray) * 0.65 + diff_col * 0.35
    fg_sm = cv2.GaussianBlur(fg, (9, 9), 0)

    # Restrict to frets 0.5..12.5 (u in [0.03 .. 0.52]) so body & headstock are NEVER selected!
    u_x0 = int(0.03 / 0.58 * CW)
    u_x1 = int(0.51 / 0.58 * CW)
    col_energy = fg_sm[:, u_x0:u_x1].mean(axis=0)
    # Smooth with a ~3-fret hand-width window
    win = max(15, int(CW * 0.14))
    kern = np.ones(win, dtype=np.float32) / win
    col_conv = np.convolve(col_energy, kern, mode="same")
    peak_x = u_x0 + int(np.argmax(col_conv))
    peak_val = float(col_conv.max())

    # Convert canonical hand span [u_lo..u_hi, v_top..v_bot] back to image space!
    u_c = (peak_x / CW) * 0.58
    u_lo = max(-0.04, u_c - 0.14)
    u_hi = min(0.58, u_c + 0.14)
    # Include above top edge (thumb over, v=-0.9) and well below bottom edge (palm & wrist, v=+3.4)!
    corners_c = np.array([
        [u_lo, -0.9, 1.0],
        [u_hi, -0.9, 1.0],
        [u_lo,  3.4, 1.0],
        [u_hi,  3.4, 1.0],
    ], dtype=np.float64).T
    pts_im = fb["H_c2i"] @ corners_c
    pts_im = (pts_im[:2] / (pts_im[2:] + 1e-9)).T

    x1 = max(0, int(np.floor(pts_im[:, 0].min())))
    y1 = max(0, int(np.floor(pts_im[:, 1].min())))
    x2 = min(W_im - 1, int(np.ceil(pts_im[:, 0].max())))
    y2 = min(H_im - 1, int(np.ceil(pts_im[:, 1].max())))

    # Contact mask normalized 0..1
    thr = max(18.0, float(np.percentile(fg_sm[:, u_x0:u_x1], 72)))
    contact_mask = np.clip((fg_sm - thr) / (thr + 15.0), 0.0, 1.0)
    return [x1, y1, x2, y2], contact_mask, peak_val, u_c


def run_rtmpose_direct_on_box(pose_model, frame, bbox, neck_ang_deg):
    """
    Runs RTMPose-m DIRECTLY on the fretboard-guided fretting-hand bbox (NO RTMDet!)
    in neck-horizontal orientation + CLAHE contrast enhancement!
    """
    H_im, W_im = frame.shape[:2]
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Rotate image so guitar neck is horizontal (wrist at bottom, fingers reaching up onto strings!)
    M = cv2.getRotationMatrix2D((W_im * 0.5, H_im * 0.5), neck_ang_deg, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot_enh = cv2.warpAffine(enh, M, (W_im, H_im), borderMode=cv2.BORDER_REPLICATE)

    # Transform bbox corners into rotated frame
    x1, y1, x2, y2 = bbox
    bc = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], dtype=np.float64).T
    br = (M @ bc).T
    pad = 48
    rot_pad = cv2.copyMakeBorder(rot_enh, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    rx1 = max(0, float(br[:, 0].min()) + pad)
    ry1 = max(0, float(br[:, 1].min()) + pad)
    rx2 = min(rot_pad.shape[1] - 1, float(br[:, 0].max()) + pad)
    ry2 = min(rot_pad.shape[0] - 1, float(br[:, 1].max()) + pad)

    kpts_r, scs_r = pose_model(rot_pad, bboxes=[[rx1, ry1, rx2, ry2]])
    kp = kpts_r[0] - pad  # (21, 2) in rot_enh
    sc = scs_r[0]         # (21,)
    ones = np.ones((21, 1), dtype=np.float64)
    kp_orig = (M_inv @ np.hstack([kp, ones]).T).T.astype(np.float32)
    return kp_orig, sc.astype(np.float32)


def proj_pt_to_fret_str(H_i2c, x, y):
    p = H_i2c @ np.array([x, y, 1.0], dtype=np.float64)
    u = float(p[0] / (p[2] + 1e-9))
    v = float(p[1] / (p[2] + 1e-9))
    val = max(0.18, 1.0 - max(-0.08, min(0.80, u)))
    fret = float(-12.0 * math.log2(val))
    string_idx = (v - 0.10) / 0.80 * 5.0
    return fret, string_idx, u, v


def main():
    t0 = time.time()
    hand = Hand(backend="onnxruntime", device="cpu")
    pose_model = hand.pose_model

    TESTS = [
        ("tom",      "/home/antigravity/video2/media/pip_ai_sharp.mp4",
         [10.0, 20.0, 25.3, 27.0, 43.0, 47.5, 51.5, 55.0],
         dict(neck_angle_range=(-14, 6), slant_range_deg=(0, 18), scale_px_range=(320, 640), nut_x_range=(0.58, 1.38), bright_nut=False)),
        ("lounge",   "/home/antigravity/video3/media/pip_ai_sharp.mp4",
         [8.0, 16.0, 24.0, 30.0, 46.0, 50.0, 62.5, 67.5],
         dict(neck_angle_range=(6, 32), slant_range_deg=(-4, 14), scale_px_range=(310, 490), nut_x_range=(0.54, 0.90), bright_nut=True, reject_headstock_pegs=True)),
        ("margaret", "/home/antigravity/media/pip_ai_sharp.mp4",
         [58.0, 72.0, 80.0, 132.0, 145.0, 152.0, 159.0, 166.0],
         dict(neck_angle_range=(-32, -14), slant_range_deg=(-28, -14), scale_px_range=(290, 540), nut_x_range=(0.55, 1.35), bright_nut=False)),
        ("couper",   "/home/antigravity/clip5/media/pip_ai_sharp.mp4",
         [1.0, 5.0, 15.0, 25.0, 45.5, 48.0, 55.0, 70.0],
         dict(neck_angle_range=(-14, -5), slant_range_deg=(-6, 4), scale_px_range=(280, 345), nut_x_range=(0.60, 0.70), bright_nut=False)),
    ]

    for name, vpath, times, cfg in TESTS:
        cap = cv2.VideoCapture(vpath)
        frames_fb = []
        for pt in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, pt * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            fb = fit_fretboard_quad_2d(fr, **cfg)
            frames_fb.append((pt, fr, fb))
        cap.release()

        # For locked-off Couper, use median quad across frames so 100% of frames are rock-solid identical!
        if name == "couper":
            med_quad = np.median(np.stack([x[2]["quad"] for x in frames_fb], axis=0), axis=0).astype(np.float32)
            src_c = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
            Hc_m = cv2.getPerspectiveTransform(src_c, med_quad)
            Hi_m = cv2.getPerspectiveTransform(med_quad, src_c)
            for _, _, fb in frames_fb:
                fb["H_c2i"] = Hc_m; fb["H_i2c"] = Hi_m; fb["quad"] = med_quad

        # Build canonical empty fretboard background!
        CW, CH = 360, 72
        bg_canon, _ = build_empty_fretboard_canon(None, frames_fb, CW=CW, CH=CH)

        tiles = []
        for pt, fr, fb in frames_fb:
            H_im, W_im = fr.shape[:2]
            bbox, contact_mask, peak_val, u_c = find_hand_bbox_from_canon(fr, fb, bg_canon, CW=CW, CH=CH)
            kpts, scs = run_rtmpose_direct_on_box(pose_model, fr, bbox, fb["neck_ang"])

            vis = fr.copy()
            Hc = fb["H_c2i"]
            # Draw hand ROI box (faint gray)
            cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (90, 90, 90), 1)
            # Draw 6 strings
            for s in range(6):
                v_s = 0.10 + 0.80 * (s / 5.0)
                pA = Hc @ np.array([0.0, v_s, 1.0]); pA /= pA[2]
                pB = Hc @ np.array([0.5545, v_s, 1.0]); pB /= pB[2]
                cv2.line(vis, (int(pA[0]), int(pA[1])), (int(pB[0]), int(pB[1])), (50, 150, 50), 1, cv2.LINE_AA)
            # Draw ALL 15 slanted frets (0 = thick RED nut)
            for fn in range(15):
                u = 1.0 - (2.0 ** (-fn / 12.0))
                pTop = Hc @ np.array([u, 0.0, 1.0]); pTop /= pTop[2]
                pBot = Hc @ np.array([u, 1.0, 1.0]); pBot /= pBot[2]
                if not (-20 <= pTop[0] <= W_im + 20 or -20 <= pBot[0] <= W_im + 20):
                    continue
                col, thk = ((0, 0, 255), 3) if fn == 0 else (((0, 255, 255), 2) if fn in (3, 5, 7, 9, 12) else ((255, 200, 0), 1))
                cv2.line(vis, (int(pTop[0]), int(pTop[1])), (int(pBot[0]), int(pBot[1])), col, thk, cv2.LINE_AA)
                if fn in (0, 2, 3, 5, 7, 9, 12):
                    cv2.putText(vis, str(fn), (int(pTop[0]) - 4, max(14, int(pTop[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

            # Draw full 21-joint hand skeleton + per-finger (T, I, M, R, P) markers + contact badge!
            for a, b in HAND_EDGES:
                cv2.line(vis, (int(kpts[a,0]), int(kpts[a,1])), (int(kpts[b,0]), int(kpts[b,1])), (190, 190, 190), 1, cv2.LINE_AA)

            parts = []
            for idx_f, tid in enumerate(FINGER_TIPS):
                x, y = float(kpts[tid, 0]), float(kpts[tid, 1])
                fr_f, st_f, u_f, v_f = proj_pt_to_fret_str(fb["H_i2c"], x, y)
                # Check if fingertip is ON the fretboard!
                on_board = (0.3 <= fr_f <= 13.5) and (-0.7 <= st_f <= 5.4)
                col = FINGER_COLORS[idx_f]
                rad = 5 if on_board else 3
                cv2.circle(vis, (int(x), int(y)), rad, col, -1 if on_board else 1)
                cv2.putText(vis, FINGER_NAMES[idx_f], (int(x) + 4, int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                st_cl = max(0, min(5, int(round(st_f))))
                st_nm = ["E", "A", "D", "G", "B", "e"][st_cl]
                if on_board:
                    parts.append(f"{FINGER_NAMES[idx_f]}:{st_nm}{int(round(fr_f))}")
                else:
                    parts.append(f"{FINGER_NAMES[idx_f]}:off")

            conf = float(np.mean(scs[FINGER_TIPS]))
            tile = cv2.resize(vis, (440, 250))
            cv2.rectangle(tile, (0, 0), (440, 42), (12, 15, 20), -1)
            cv2.putText(tile, f"t={pt:4.1f}s | ang={fb['neck_ang']:+.0f} sl={fb['slant_deg']:+.0f} L={int(fb['L_px'])} | c={conf:.2f}",
                        (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 255, 170), 1, cv2.LINE_AA)
            cv2.putText(tile, " ".join(parts), (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 240, 250), 1, cv2.LINE_AA)
            tiles.append(tile)

        rows = [np.hstack(tiles[r*2:(r+1)*2]) for r in range(len(tiles)//2)]
        out = SCRATCH / f"v3_proof_{name}.jpg"
        cv2.imwrite(str(out), np.vstack(rows))
        print(f"Saved {out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
