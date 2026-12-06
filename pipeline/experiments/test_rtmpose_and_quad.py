#!/usr/bin/env python3
"""
Fast visual test of:
1. True 2D Perspective Fretboard Quad Fitter:
   - Finds BOTH top (E6) and bottom (e1) fretboard edges
   - Sweeps TRUE fret-wire slant angle (matching real 3D perspective fret angle!)
   - Strict nut-0 boundary check (no fret at f=-1, no tuning-peg collapse)
2. RTMPose-Hand (rtmpose-m_simcc-hand5) full 21-joint hand skeleton + per-finger (T,I,M,R,P)
   readout in exact (fret, string) coordinates!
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
    (60, 255, 60),   # I = Bright Green
    (255, 255, 0),   # M = Cyan
    (255, 100, 255), # R = Magenta
    (80, 180, 255),  # P = Gold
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
):
    """
    Returns dict with:
      H_canon_to_img (3x3): maps canonical (u in [0..0.60], v in [0..1]) -> image (x, y)
      H_img_to_canon (3x3): inverse mapping image (x, y) -> (u, v)
      where u = 1 - 2^(-f/12) (so u=0 is NUT fret 0, u=0.5 is fret 12)
      and   v = 0 is top edge (Low E6), v = 1 is bottom edge (High e1)
      slant_deg, neck_ang, L_px, score
    """
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Detect neck axis angle via long edges (Sobel_y -> Canny -> HoughLinesP)
    y0, y1 = int(H * 0.04), int(H * 0.94)
    roi = gray[y0:y1, :]
    gy_signed = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    gy_abs = np.abs(gy_signed)
    gy_u8 = np.clip(gy_abs / (np.percentile(gy_abs, 98) + 1e-6) * 255, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gy_u8, 45, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=24, minLineLength=int(W * 0.15), maxLineGap=28)

    best_ang = 0.5 * (neck_angle_range[0] + neck_angle_range[1])
    best_yc = H * 0.5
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
            # Weighted median angle for outlier robustness
            ws = np.array([c[0] for c in top], dtype=np.float32)
            angs = np.array([c[1] for c in top], dtype=np.float32)
            ycs = np.array([c[2] for c in top], dtype=np.float32)
            ord_a = np.argsort(angs)
            cdf = np.cumsum(ws[ord_a]) / np.sum(ws)
            best_ang = float(angs[ord_a[np.searchsorted(cdf, 0.5)]])
            # Keep lines within 5 deg of median angle to find neck y-center
            inliers = [c for c in top if abs(c[1] - best_ang) <= 5.5]
            if inliers:
                best_yc = float(np.median([c[2] for c in inliers]))

    # 2. Rotate frame so neck is horizontal
    cx, cy = W * 0.5, best_yc
    M = cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 3. Find EXACT top edge (y_top) and bottom edge (y_bot) of the fretboard!
    # The fretboard is a horizontal dark band with high x-gradient (frets) INSIDE and strong y-gradient at top & bottom rails!
    band_h = max(14, int(H * 0.28))
    ya, yb = max(3, int(cy - band_h)), min(H - 3, int(cy + band_h))
    sub = rot[ya:yb, :]
    gx_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    gy_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))

    # Row-wise horizontal edge strength (rails) + interior fret-wire strength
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
            # Strong top & bottom rails + high fret activity & dark fretboard interior
            edge_sc = 0.5 * (row_gy[y_t_rel] + row_gy[y_b_rel])
            inner_gx = float(row_gx[y_t_rel + 2 : y_b_rel - 1].mean())
            inner_dark = float(row_dark[y_t_rel + 2 : y_b_rel - 1].mean())
            sc = 0.55 * edge_sc + 0.35 * inner_gx + 0.25 * inner_dark
            if sc > best_band_sc:
                best_band_sc = sc
                best_yt = ya + y_t_rel
                best_yb = ya + y_b_rel

    neck_y = 0.5 * (best_yt + best_yb)
    neck_h = max(10.0, float(best_yb - best_yt))
    strip = rot[max(0, int(best_yt) + 1) : min(H, int(best_yb)), :]
    if strip.shape[0] < 5:
        strip = rot[max(0, int(neck_y - 8)) : min(H, int(neck_y + 9)), :]

    # 4. SWEEP TRUE FRET-WIRE SLANT ANGLE!
    # Shear strip horizontally by tan(slant) * (y - y_mid) so slanted steel fret wires become strictly vertical!
    sh, sw = strip.shape[:2]
    ys_rel = np.arange(sh, dtype=np.float32) - (sh - 1) * 0.5
    tophat_2d = cv2.morphologyEx(strip, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
    # Also try a slightly larger kernel to capture tilted frets before shearing
    # Better: shear raw strip first, THEN apply horizontal top-hat!
    best_slant = 0.0
    best_slant_sharp = -1e9
    best_fret_sig = None
    best_nut_ridge = None
    best_strip_sheared = None

    slant_grid = np.linspace(slant_range_deg[0], slant_range_deg[1], 23)
    for sdeg in slant_grid:
        k_sh = math.tan(math.radians(sdeg))
        M_sh = np.array([[1.0, k_sh, -k_sh * (sh - 1) * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(strip, M_sh, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        th = cv2.morphologyEx(warped, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
        sig = np.percentile(th, 75, axis=0)
        # Sharpness metric: ratio of top peaks (95th pct) to median (50th pct) + variance of peaks!
        # True slant angle makes all fret wires constructively align vertically -> massive peak sharpness!
        sharp = float(np.percentile(sig, 96) - np.percentile(sig, 45))
        if sharp > best_slant_sharp:
            best_slant_sharp = sharp
            best_slant = float(sdeg)
            best_fret_sig = sig
            best_strip_sheared = warped

    # Refine slant to 0.5 deg
    for sdeg in np.linspace(best_slant - 2.5, best_slant + 2.5, 11):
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

    # 5. Vectorized exact logarithmic comb fit WITH strict nut-0 boundary check!
    nut_sig = np.percentile(best_strip_sheared, 55, axis=0)
    nut_ridge = cv2.morphologyEx(nut_sig[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))[0]

    # Below-neck brightness (palm suppression)
    below_y0 = min(H - 2, int(best_yb) + 4)
    below_y1 = min(H, int(best_yb) + max(12, int(H * 0.14)))
    below_luma = rot[below_y0:below_y1, :].mean(axis=0) if below_y1 > below_y0 else np.zeros(W)
    below_norm = np.clip(
        (below_luma - np.percentile(below_luma, 30)) / (np.percentile(below_luma, 92) - np.percentile(below_luma, 30) + 1e-6),
        0, 1,
    )

    fret_sig = np.clip(best_fret_sig / (np.percentile(best_fret_sig, 97) + 1e-6), 0, 1.5)
    nut_ridge = np.clip(nut_ridge / (np.percentile(nut_ridge, 98) + 1e-6), 0, 1.5)
    nut_clean = nut_ridge * (1.0 - 0.65 * below_norm)
    fret_sm = cv2.GaussianBlur(fret_sig.reshape(1, -1), (0, 0), 1.3)[0]

    # Also measure fretboard continuity (dark wood inside strip vs bright/chaotic headstock tuning pegs)
    strip_med_col = np.median(best_strip_sheared, axis=0)
    strip_std_col = np.std(best_strip_sheared, axis=0)

    r_f = np.array([1.0 - (2.0 ** (-f / 12.0)) for f in range(15)], dtype=np.float32)  # (15,)
    L_grid = np.linspace(scale_px_range[0], scale_px_range[1], 60, dtype=np.float32)  # (NL,)
    xn_grid = np.arange(int(W * nut_x_range[0]), int(W * nut_x_range[1]), 2, dtype=np.int32)  # (NX,)

    # Vectorized evaluation over (NL, NX)!
    offsets = np.round(L_grid[:, None] * r_f[None, :]).astype(np.int32)  # (NL, 15)
    xs = xn_grid[None, :, None] - offsets[:, None, :]  # (NL, NX, 15)
    valid = (xs >= 4) & (xs < W - 4)  # (NL, NX, 15)
    xs_clip = np.clip(xs, 0, W - 1)
    vals = np.where(valid, fret_sm[xs_clip], 0.0)
    cnt = valid.sum(axis=2)  # (NL, NX)

    # Mean fret wire response on visible frets f=1..14 (exclude nut from fret average so nut is scored separately)
    valid_f = valid[:, :, 1:]
    cnt_f = valid_f.sum(axis=2)
    fret_mean = np.where(cnt_f >= 4, np.where(valid_f, fret_sm[xs_clip[:, :, 1:]], 0.0).sum(axis=2) / np.maximum(1, cnt_f), -9.0)

    # Nut bonus at xn (when visible in frame)
    xn_in = (xn_grid >= 4) & (xn_grid < W - 4)
    xn_clip = np.clip(xn_grid, 0, W - 1)
    nut_w = 0.90 if bright_nut else 0.65
    nut_b = np.where(xn_in, nut_w * nut_clean[xn_clip], 0.0)[None, :]  # (1, NX)

    # CRITICAL NUT-0 BOUNDARY CHECK 1: There must NOT be a regular fret wire at f = -1 (one fret step RIGHT of nut)!
    d1 = np.round(L_grid * float(r_f[1])).astype(np.int32)  # (NL,)
    x_neg1 = xn_grid[None, :] + d1[:, None]  # (NL, NX)
    neg1_in = (x_neg1 >= 4) & (x_neg1 < W - 4)
    neg1_pen = np.where(neg1_in, 0.75 * fret_sm[np.clip(x_neg1, 0, W - 1)], 0.0)

    # CRITICAL NUT-0 BOUNDARY CHECK 2: Immediate 5..18px right of nut should be headstock wood, NOT another bright fret!
    # Precompute max fret_sm in [x+5 .. x+18]
    right_max = np.zeros(W, dtype=np.float32)
    for x in range(W):
        ra, rb = min(W - 1, x + 5), min(W, x + 18)
        if rb > ra + 2:
            right_max[x] = float(np.percentile(fret_sm[ra:rb], 85))
    right_pen = np.where(xn_in, 0.40 * right_max[xn_clip], 0.0)[None, :]

    # Require bright nut when configured
    if bright_nut:
        low_nut = xn_in & (nut_ridge[xn_clip] < 0.25)
        nut_b = np.where(low_nut[None, :], -3.0, nut_b)

    # Slight preference for fitting more visible frets (prevents tiny collapsed L!)
    span_bonus = 0.025 * np.minimum(cnt_f, 10)

    total_sc = fret_mean + nut_b - neg1_pen - right_pen + span_bonus
    bi_L, bi_x = np.unravel_index(int(np.argmax(total_sc)), total_sc.shape)
    best_L = float(L_grid[bi_L])
    best_xn = float(xn_grid[bi_x])
    best_sc = float(total_sc[bi_L, bi_x])

    # 6. Build EXACT 4-corner perspective quad in ORIGINAL image coordinates!
    # At fret f, along the centerline y = neck_y, rotated x is x_c(f) = best_xn - best_L * r(f).
    # Because of fret slant angle `best_slant`:
    #   On top edge (y = best_yt, dy = -neck_h/2): x_top(f) = x_c(f) - tan(best_slant) * (-neck_h/2)
    #   On bot edge (y = best_yb, dy = +neck_h/2): x_bot(f) = x_c(f) - tan(best_slant) * (+neck_h/2)
    # (Remember: forward shear mapped x_new = x_old + k_sh*(y - y_mid), so a vertical line x_new = x_c
    #  corresponds in rotated image space to x_old = x_c - k_sh*(y - y_mid)!)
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

    # Canonical coordinates: u in [0 .. 0.5] (nut..f12), v in [0 .. 1] (E6 edge .. e1 edge)
    src_canon = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
    dst_img   = np.array([p_nut_E6, p_nut_e1, p_12_E6, p_12_e1], dtype=np.float32)
    H_c2i = cv2.getPerspectiveTransform(src_canon, dst_img)
    H_i2c = cv2.getPerspectiveTransform(dst_img, src_canon)

    return {
        "H_c2i": H_c2i,
        "H_i2c": H_i2c,
        "neck_ang": round(best_ang, 1),
        "slant_deg": round(best_slant, 1),
        "L_px": round(best_L, 1),
        "score": round(best_sc, 2),
        "quad": dst_img,
    }


def proj_pt_to_fret_str(H_i2c, x, y):
    p = H_i2c @ np.array([x, y, 1.0], dtype=np.float64)
    u = float(p[0] / (p[2] + 1e-9))
    v = float(p[1] / (p[2] + 1e-9))
    val = max(0.18, 1.0 - max(-0.08, min(0.80, u)))
    fret = float(-12.0 * math.log2(val))
    string_idx = (v - 0.10) / 0.80 * 5.0  # 0=E6 .. 5=e1
    return fret, string_idx


def detect_hand_rtmpose(hand_model, frame, neck_ang_deg):
    """
    Runs RTMPose-Hand on:
      1) Upscaled CLAHE-enhanced original frame (with padding so wrists near edge aren't clipped)
      2) Neck-horizontal rotated frame (so tilted guitar hands are upright!)
    Picks the detection with higher mean keypoint confidence on the fretboard!
    """
    H, W = frame.shape[:2]
    # CLAHE on L channel (helps monochrome B&W + dark VHS enormously!)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    best_kpts, best_scores, best_conf = None, None, -1.0

    # Pass A: padded + 2x upscaled (unrotated)
    pad = 40
    padded = cv2.copyMakeBorder(enh, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    scale = 2.0
    big = cv2.resize(padded, (int(padded.shape[1] * scale), int(padded.shape[0] * scale)))
    kpts_list, scores_list = hand_model(big)
    if kpts_list is not None and len(kpts_list) > 0:
        for kp, sc in zip(kpts_list, scores_list):
            c = float(np.mean(sc[FINGER_TIPS]))
            if c > best_conf:
                best_conf = c
                best_kpts = kp / scale - pad
                best_scores = sc

    # Pass B: rotated so neck is horizontal (often boosts tilted Lounge/Margaret hands!)
    if abs(neck_ang_deg) > 8.0 and best_conf < 0.72:
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), neck_ang_deg, 1.0)
        M_inv = cv2.invertAffineTransform(M)
        rot_img = cv2.warpAffine(enh, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        padded_r = cv2.copyMakeBorder(rot_img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        big_r = cv2.resize(padded_r, (int(padded_r.shape[1] * scale), int(padded_r.shape[0] * scale)))
        kpts_r, scores_r = hand_model(big_r)
        if kpts_r is not None and len(kpts_r) > 0:
            for kp, sc in zip(kpts_r, scores_r):
                c = float(np.mean(sc[FINGER_TIPS]))
                if c > best_conf:
                    best_conf = c
                    kp_rot = kp / scale - pad
                    ones = np.ones((kp_rot.shape[0], 1), dtype=np.float32)
                    kp_orig = (M_inv @ np.hstack([kp_rot, ones]).T).T
                    best_kpts = kp_orig
                    best_scores = sc

    return best_kpts, best_scores, best_conf


def main():
    t0 = time.time()
    hand_model = Hand(backend="onnxruntime", device="cpu")

    TESTS = [
        ("tom",      "/home/antigravity/video2/media/pip_ai_sharp.mp4",
         [10.0, 20.0, 25.3, 27.0, 43.0, 47.5, 51.5, 55.0],
         dict(neck_angle_range=(-16, 10), slant_range_deg=(-22, 22), scale_px_range=(300, 650), nut_x_range=(0.55, 1.40), bright_nut=False)),
        ("lounge",   "/home/antigravity/video3/media/pip_ai_sharp.mp4",
         [8.0, 16.0, 24.0, 30.0, 46.0, 50.0, 62.5, 67.5],
         dict(neck_angle_range=(5, 34), slant_range_deg=(-28, 28), scale_px_range=(280, 480), nut_x_range=(0.52, 0.92), bright_nut=True)),
        ("margaret", "/home/antigravity/media/pip_ai_sharp.mp4",
         [58.0, 72.0, 80.0, 132.0, 145.0, 152.0, 159.0, 166.0],
         dict(neck_angle_range=(-34, -10), slant_range_deg=(-25, 25), scale_px_range=(280, 560), nut_x_range=(0.55, 1.35), bright_nut=False)),
        ("couper",   "/home/antigravity/clip5/media/pip_ai_sharp.mp4",
         [1.0, 5.0, 15.0, 25.0, 45.5, 48.0, 55.0, 70.0],
         dict(neck_angle_range=(-20, -4), slant_range_deg=(-20, 20), scale_px_range=(250, 360), nut_x_range=(0.58, 0.72), bright_nut=False)),
    ]

    for name, vpath, times, cfg in TESTS:
        cap = cv2.VideoCapture(vpath)
        tiles = []
        for pt in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, pt * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            H_im, W_im = fr.shape[:2]
            fb = fit_fretboard_quad_2d(fr, **cfg)
            kpts, scs, conf = detect_hand_rtmpose(hand_model, fr, fb["neck_ang"])

            vis = fr.copy()
            Hc = fb["H_c2i"]
            # Draw 6 strings (thin green)
            for s in range(6):
                v_s = 0.10 + 0.80 * (s / 5.0)
                pA = Hc @ np.array([0.0, v_s, 1.0]); pA /= pA[2]
                pB = Hc @ np.array([0.5545, v_s, 1.0]); pB /= pB[2]
                cv2.line(vis, (int(pA[0]), int(pA[1])), (int(pB[0]), int(pB[1])), (60, 140, 60), 1, cv2.LINE_AA)

            # Draw ALL 15 slanted fret lines (0 = thick RED nut, 3/5/7/9/12 = YELLOW, others = CYAN)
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

            # Draw RTMPose 21-joint skeleton + labeled individual fingertips!
            f_readout = "no-hand"
            if kpts is not None and conf > 0.25:
                for a, b in HAND_EDGES:
                    if scs[a] > 0.20 and scs[b] > 0.20:
                        cv2.line(vis, (int(kpts[a,0]), int(kpts[a,1])), (int(kpts[b,0]), int(kpts[b,1])), (200, 200, 200), 1, cv2.LINE_AA)
                parts = []
                for idx_f, tid in enumerate(FINGER_TIPS):
                    x, y = float(kpts[tid, 0]), float(kpts[tid, 1])
                    sc_t = float(scs[tid])
                    col = FINGER_COLORS[idx_f]
                    cv2.circle(vis, (int(x), int(y)), 4, col, -1)
                    cv2.putText(vis, FINGER_NAMES[idx_f], (int(x) + 4, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                    fr_f, st_f = proj_pt_to_fret_str(fb["H_i2c"], x, y)
                    parts.append(f"{FINGER_NAMES[idx_f]}:f{fr_f:.1f}/s{st_f:.0f}")
                f_readout = " ".join(parts)

            tile = cv2.resize(vis, (440, 250))
            cv2.rectangle(tile, (0, 0), (440, 42), (12, 15, 20), -1)
            cv2.putText(tile, f"t={pt:4.1f}s | ang={fb['neck_ang']:+.0f} sl={fb['slant_deg']:+.0f} L={int(fb['L_px'])} | c={conf:.2f}",
                        (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 255, 170), 1, cv2.LINE_AA)
            cv2.putText(tile, f_readout[:66], (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 235, 245), 1, cv2.LINE_AA)
            tiles.append(tile)
        cap.release()
        rows = [np.hstack(tiles[r*2:(r+1)*2]) for r in range(len(tiles)//2)]
        out = SCRATCH / f"v2_quad_rtm_{name}.jpg"
        cv2.imwrite(str(out), np.vstack(rows))
        print(f"Saved {out} ({time.time()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
