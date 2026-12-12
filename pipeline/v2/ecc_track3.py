"""Calibrated full-fretboard (0..20) bidirectional 3-level ECC tracker.
- SAM2 full fretboard mask + SAM2 hand mask (vis_mask = dilate(board, 19) & ~dilate(hand, 9))
- Coverage-aware symmetric half-max inner-rail + 0..19 12-TET RANSAC homography calibration
- 3-level pyramid ECC (1/4 -> 1/2 -> 1/1) covering frets 0..20.4
- Forward + backward recovery passes, with off-neck frame guard (preserves None on off-neck shots)

usage: ecc_track3.py <tag> <ri> <ci>
Defaults: sk1 1 0
Reads /tmp/sam/{tag}_sam.mp4, /tmp/sam/{tag}_board_sam.mp4, /tmp/sam/{tag}_final.json
Writes /tmp/sam/{tag}_v3.json and /tmp/sam/{tag}_v3_Tcal_uv.jpg
"""
import os

import gc, json, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import recs, pl, uOf, H_from_row, row_from_H

W_NUT, W_12 = 0.067, 0.083
X0, X1, Y0, Y1, S = -0.035, float(uOf(20.8)), -0.085, 0.085, 1600.0
CW, CH = int((X1 - X0) * S), int((Y1 - Y0) * S)
A = np.array([[S, 0, -X0 * S], [0, S, -Y0 * S], [0, 0, 1]], np.float64)
Ai = np.linalg.inv(A)

CC_MIN = 0.45
DRIFT_MAX = 140.0
JUMP_MAX = 22.0
OVLP_MIN = 0.42

def corners(Wc, wN=W_NUT, w12=W_12):
    return np.array(row_from_H(Wc @ A, wN, w12), np.float64)

def H_from_corners(c, wN=W_NUT, w12=W_12):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(.5, 0, wN, w12), pl(.5, 1, wN, w12)])
    return cv2.getPerspectiveTransform(src, np.float32(c).reshape(4, 2))

def prep(g):
    return cv2.GaussianBlur(g.astype(np.float32), (5, 5), 1.0)

def irls_line(x, y):
    m, b = np.polyfit(x, y, 1)
    for _ in range(8):
        r = np.abs(y - (m * x + b))
        ok = r < max(1.5, np.median(r) * 2.2)
        if ok.sum() < 6:
            break
        m, b = np.polyfit(x[ok], y[ok], 1)
    return float(m), float(b)

def build_template(frames, warps, vis_masks, valid_indices=None):
    n = len(frames)
    if valid_indices is None:
        valid_indices = [i for i in range(n) if warps[i] is not None]
    step = max(1, len(valid_indices) // 130)
    idx = valid_indices[::step]
    late = [i for i in valid_indices if i >= int(n * 0.55)]
    if late:
        idx = sorted(set(idx) | set(late[::max(1, len(late) // 40)]))
    stack = []
    for i in idx:
        r = cv2.warpPerspective(frames[i], warps[i], (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm = cv2.warpPerspective(vis_masks[i], warps[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        ones = cv2.warpPerspective(np.ones(frames[i].shape[:2], np.uint8), warps[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        r[(vm == 0) | (ones == 0)] = np.nan
        stack.append(r)
    stacked = np.stack(stack)
    cov = np.sum(~np.isnan(stacked), 0)
    cov_mask = cov >= max(3, int(0.06 * len(idx)))
    with np.errstate(all="ignore"):
        T = np.nanmedian(stacked, 0)
    del stack, stacked
    gc.collect()

    nan_mask = np.isnan(T)
    if nan_mask.any():
        fill_val = float(np.nanmean(T))
        if np.isnan(fill_val):
            fill_val = 64.0
        T_filled = T.copy()
        for y in range(CH):
            row = T_filled[y]
            good = ~np.isnan(row)
            if good.any() and not good.all():
                xs = np.arange(CW)
                T_filled[y] = np.interp(xs, xs[good], row[good])
        T_filled = np.where(np.isnan(T_filled), fill_val, T_filled)
        T = T_filled
    return T.astype(np.float32), cov_mask

def calibrate_template(T, cov_mask, wN=W_NUT, w12=W_12, save_uv_path=None):
    # 1. Measure symmetric half-max wood->binding inner rails across frets 1..13.5 on covered columns
    x_start = max(10, int(round((uOf(0.8) - X0) * S)))
    x_end = min(CW - 10, int(round((uOf(13.5) - X0) * S)))
    cols_ok = cov_mask.sum(0) >= 70
    xs, yt, yb = [], [], []
    yc_mid = CH // 2
    for x in range(x_start, x_end, 5):
        if not cols_ok[x]:
            continue
        col = T[:, max(0, x - 3):min(CW, x + 4)].mean(1)
        cm = cov_mask[:, x]
        col_s = cv2.GaussianBlur(col[:, None], (1, 15), 4)[:, 0]
        lo_t = max(8, yc_mid - 110); hi_t = max(lo_t + 10, yc_mid - 20)
        lo_b = min(CH - 20, yc_mid + 20); hi_b = min(CH - 8, yc_mid + 110)
        # Ensure we pick peaks within covered rows when possible
        seg_t = np.where(cm[lo_t:hi_t], col_s[lo_t:hi_t], -1e9)
        seg_b = np.where(cm[lo_b:hi_b], col_s[lo_b:hi_b], -1e9)
        if seg_t.max() < -1e8 or seg_b.max() < -1e8:
            continue
        y_top_pk = int(np.argmax(seg_t)) + lo_t
        y_bot_pk = int(np.argmax(seg_b)) + lo_b
        yc_cur = int(round(0.5 * (y_top_pk + y_bot_pk)))
        wood_med = float(np.median(col[max(0, yc_cur - 28):min(CH, yc_cur + 29)]))
        top_val = float(col[y_top_pk]); bot_val = float(col[y_bot_pk])
        if top_val - wood_med < 15 or bot_val - wood_med < 15:
            continue
        ht_thr = 0.5 * (top_val + wood_med)
        hb_thr = 0.5 * (bot_val + wood_med)
        it = None
        for y in range(y_top_pk, yc_cur):
            if col[y] >= ht_thr and col[y + 1] < ht_thr:
                it = y + (col[y] - ht_thr) / max(1e-6, col[y] - col[y + 1])
                break
        ib = None
        for y in range(y_bot_pk, yc_cur, -1):
            if col[y] >= hb_thr and col[y - 1] < hb_thr:
                ib = y - (col[y] - hb_thr) / max(1e-6, col[y] - col[y - 1])
                break
        if it is not None and ib is not None and (ib - it) > 70:
            xs.append(x); yt.append(it); yb.append(ib)
            yc_mid = int(round(0.5 * (it + ib)))

    if len(xs) < 12:
        print(f"WARN calibrate_template: too few rail samples ({len(xs)}), falling back to identity")
        return np.eye(3, dtype=np.float64), T

    xs, yt, yb = np.array(xs, np.float64), np.array(yt, np.float64), np.array(yb, np.float64)
    mt, bt_ = irls_line(xs, yt)
    mb, bb_ = irls_line(xs, yb)

    # 2. Pre-smoothed 1D projective RANSAC per wide band + non-collinear 2-rail homography
    def wide_band_profile(v_lo, v_hi):
        prof = np.zeros(CW, np.float32)
        cov_b = np.zeros(CW, np.float32)
        for x in range(10, CW - 10):
            y0 = mt * x + bt_; y1 = mb * x + bb_
            ya = max(0, int(round(y0 + v_lo * (y1 - y0))))
            yb = min(CH, int(round(y0 + v_hi * (y1 - y0)))) + 1
            if yb > ya:
                prof[x] = T[ya:yb, x].mean()
                cov_b[x] = cov_mask[ya:yb, x].mean()
        return prof, cov_b

    # Ideal fret comb for initial coarse shift dx0 estimation
    comb_x = np.arange(CW, dtype=np.float32)
    comb = np.zeros(CW, np.float32)
    for fr in range(1, 19):
        xf = (uOf(fr) - X0) * S
        comb += np.exp(-0.5 * ((comb_x - xf) / 2.2) ** 2)

    def solve_1d_proj(us, xs_m):
        M = np.stack([us, np.ones_like(us), -us * xs_m], 1)
        try:
            abc, *_ = np.linalg.lstsq(M, xs_m, rcond=None)
            return abc
        except np.linalg.LinAlgError:
            return None

    def eval_1d_proj(abc, u):
        return (abc[0] * u + abc[1]) / (abc[2] * u + 1.0)

    def fit_band_1d_ransac(v_lo, v_hi):
        prof, cov_b = wide_band_profile(v_lo, v_hi)
        prof_s = cv2.GaussianBlur(prof[None], (7, 1), 2.0)[0]
        base = cv2.GaussianBlur(prof_s[None], (31, 1), 7)[0]
        hp = prof_s - base

        # Candidate peaks inside covered columns
        pks = []
        for x in range(20, CW - 20):
            if cov_b[x] < 0.50:
                continue
            if hp[x] > 2.2 and hp[x] == hp[x - 5:x + 6].max():
                dx = 0.5 * (hp[x - 1] - hp[x + 1]) / (hp[x - 1] - 2 * hp[x] + hp[x + 1] + 1e-6)
                pks.append(x + float(np.clip(dx, -0.5, 0.5)))
        pks = np.array(pks, dtype=np.float64)

        # Detect nut inner edge if present near nominal nut (-45..+45 px)
        x_nut0 = (0.0 - X0) * S
        na = max(5, int(round(x_nut0 - 45))); nb = min(CW - 1, int(round(x_nut0 + 45)))
        nut_x = None
        if nb > na + 4 and cov_b[na:nb].mean() >= 0.40:
            nut_pk = na + int(np.argmax(prof[na:nb]))
            wa = min(CW - 2, nut_pk + 40); wb = min(CW - 1, nut_pk + 160)
            if wb > wa + 4 and cov_b[wa:wb].mean() >= 0.40:
                wood_val = float(np.median(prof[wa:wb]))
                if prof[nut_pk] - wood_val >= 15:
                    thr = 0.5 * (prof[nut_pk] + wood_val)
                    for x in range(nut_pk, min(CW - 2, nut_pk + 45)):
                        if prof[x] >= thr and prof[x + 1] < thr:
                            nut_x = x + (prof[x] - thr) / max(1e-6, prof[x] - prof[x + 1])
                            break

        # Vectorized 3-parameter projective comb search over (x0, a, c)
        us_f = np.array([uOf(f) for f in range(1, 20)], dtype=np.float64)
        hp_m = np.where(cov_b >= 0.50, np.maximum(hp, 0.0), 0.0)
        hp_g = cv2.GaussianBlur(hp_m[None], (11, 1), 2.5)[0]
        x0_grid = np.array([nut_x - 4.0, nut_x, nut_x + 4.0]) if nut_x is not None else np.linspace(x_nut0 - 45, x_nut0 + 45, 19)
        a_grid = np.linspace(0.75 * S, 1.40 * S, 14)
        c_grid = np.linspace(-0.50, 0.85, 21)
        best_comb = (-1.0, (x_nut0, S, 0.0))
        for x0_c in x0_grid:
            for c_c in c_grid:
                denom = 1.0 + c_c * us_f
                if np.any(denom <= 0.2):
                    continue
                xs_all = x0_c + a_grid[:, None] * (us_f / denom)[None, :]
                xi = np.round(xs_all).astype(np.int32)
                valid = (xi >= 15) & (xi < CW - 15)
                sc = (hp_g[np.clip(xi, 0, CW - 1)] * valid).sum(1)
                j = int(np.argmax(sc))
                if sc[j] > best_comb[0]:
                    best_comb = (float(sc[j]), (float(x0_c), float(a_grid[j]), float(c_c)))
        x0_g, a_g, c_g = best_comb[1]

        cands = {}
        if nut_x is not None and abs(nut_x - x0_g) < 12.0:
            cands[0] = nut_x
        if len(pks) > 0:
            for f in range(1, 20):
                xg = x0_g + a_g * uOf(f) / (1.0 + c_g * uOf(f))
                ix = int(round(xg))
                if ix < 10 or ix >= CW - 10 or cov_b[max(0, ix - 8):min(CW, ix + 9)].mean() < 0.50:
                    continue
                j = int(np.argmin(np.abs(pks - xg)))
                if abs(pks[j] - xg) <= 14.0:
                    cands[f] = float(pks[j])

        if len(cands) < 6:
            return None, {}, 99.0

        # Pool of all (u, peak_x) for covered frets to evaluate RANSAC against pks directly
        all_f = sorted(cands.keys())
        u_arr = np.array([uOf(f) for f in all_f], dtype=np.float64)
        x_arr = np.array([cands[f] for f in all_f], dtype=np.float64)
        rng = np.random.default_rng(42)
        best_inl_idx = None
        best_err = 1e9
        for _ in range(300):
            sel = rng.choice(len(all_f), size=3, replace=False)
            abc = solve_1d_proj(u_arr[sel], x_arr[sel])
            if abc is None or abs(abc[2]) > 0.90:
                continue
            pred = eval_1d_proj(abc, u_arr)
            if not np.all(np.isfinite(pred)):
                continue
            errs = np.abs(pred - x_arr)
            inl = errs < 2.5
            cnt = int(inl.sum())
            score_e = float(errs[inl].mean()) if cnt > 0 else 1e9
            if best_inl_idx is None or cnt > int(best_inl_idx.sum()) or (cnt == int(best_inl_idx.sum()) and score_e < best_err):
                best_inl_idx = inl; best_err = score_e

        if best_inl_idx is None or int(best_inl_idx.sum()) < 6:
            return None, {}, 99.0

        # Refit least squares on inliers and re-collect against all pks (+ nut) within 2.5 px
        abc = solve_1d_proj(u_arr[best_inl_idx], x_arr[best_inl_idx])
        if abc is None:
            return None, {}, 99.0
        final_inl = {}
        if 0 in cands and abs(eval_1d_proj(abc, 0.0) - cands[0]) < 3.0:
            final_inl[0] = cands[0]
        if len(pks) > 0:
            for f in range(1, 20):
                xg = float(eval_1d_proj(abc, uOf(f)))
                ix = int(round(xg))
                if ix < 10 or ix >= CW - 10 or cov_b[max(0, ix - 8):min(CW, ix + 9)].mean() < 0.50:
                    continue
                j = int(np.argmin(np.abs(pks - xg)))
                if abs(pks[j] - xg) < 2.5:
                    final_inl[f] = float(pks[j])
        if len(final_inl) < 6:
            return None, {}, 99.0
        fu = np.array([uOf(f) for f in sorted(final_inl)], dtype=np.float64)
        fx = np.array([final_inl[f] for f in sorted(final_inl)], dtype=np.float64)
        abc = solve_1d_proj(fu, fx)
        if abc is None:
            return None, {}, 99.0
        err_mean = float(np.abs(eval_1d_proj(abc, fu) - fx).mean())
        return abc, final_inl, err_mean

    abc_t, inl_t, err_t = fit_band_1d_ransac(0.10, 0.42)
    abc_b, inl_b, err_b = fit_band_1d_ransac(0.58, 0.90)

    def fallback(msg):
        print(f"WARN calibrate_template SANITY_FAIL: {msg}; falling back to identity")
        H_cal_fb = np.eye(3, dtype=np.float64)
        T_cal_fb = T
        if save_uv_path:
            U0, U1, V0, V1, Wuv, Huv = -0.02, float(uOf(20.6)), -0.20, 1.20, 1280, 280
            us_uv = np.linspace(U0, U1, Wuv, dtype=np.float32); vs_uv = np.linspace(V0, V1, Huv, dtype=np.float32)
            uu, vv = np.meshgrid(us_uv, vs_uv); hw_uv = 0.5 * (wN + (w12 - wN) * (uu / 0.5))
            ruv = cv2.remap(np.clip(T_cal_fb, 0, 255).astype(np.uint8), ((uu - X0) * S).astype(np.float32), (((vv - 0.5) * 2 * hw_uv - Y0) * S).astype(np.float32), cv2.INTER_LINEAR)
            cv2.imwrite(save_uv_path, cv2.cvtColor(ruv, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return H_cal_fb, T_cal_fb

    if abc_t is None or abc_b is None or len(inl_t) < 6 or len(inl_b) < 6:
        return fallback(f"top_inl={len(inl_t)} bot_inl={len(inl_b)}")

    if abs(eval_1d_proj(abc_t, uOf(7)) - eval_1d_proj(abc_b, uOf(7))) >= 25.0:
        return fallback(f"top/bot slip at f=7: {abs(eval_1d_proj(abc_t, uOf(7)) - eval_1d_proj(abc_b, uOf(7))):.1f}px")

    # 3. Non-collinear 12-point rail homography (extrapolate v=0.26, 0.74 to rails v=0.0, 1.0)
    common_f = sorted(set(inl_t) | set(inl_b))
    u_min = uOf(min(common_f)); u_max = uOf(max(common_f))
    u_samples = np.linspace(u_min, u_max, 6)
    src_pts, dst_pts = [], []
    for u in u_samples:
        xt = float(eval_1d_proj(abc_t, u))
        xb = float(eval_1d_proj(abc_b, u))
        x_v0 = xt + (0.0 - 0.26) / (0.74 - 0.26) * (xb - xt)
        x_v1 = xt + (1.0 - 0.26) / (0.74 - 0.26) * (xb - xt)
        src_pts.append(pl(u, 0.0, wN, w12)); dst_pts.append([x_v0, mt * x_v0 + bt_])
        src_pts.append(pl(u, 1.0, wN, w12)); dst_pts.append([x_v1, mb * x_v1 + bb_])

    H_T_from_true, _ = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts), 0)
    if H_T_from_true is None:
        return fallback("findHomography returned None")

    # 4. Non-degeneracy Sanity Gate on H_cal = Ai @ H_T_from_true
    H_cal = Ai @ H_T_from_true
    H_cal /= H_cal[2, 2]
    c_pl = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)])[None]
    nom_c = cv2.perspectiveTransform(c_pl, A)[0]
    warped_c = cv2.perspectiveTransform(c_pl, A @ H_cal)[0]
    max_corner_shift = float(np.abs(warped_c - nom_c).max())
    h_nut = float(np.linalg.norm(warped_c[1] - warped_c[0]))
    h_12 = float(np.linalg.norm(warped_c[3] - warped_c[2]))
    det2 = abs(float(np.linalg.det(H_cal[:2, :2])))
    if (max_corner_shift >= 80.0
            or not (0.65 * wN * S <= h_nut <= 1.45 * wN * S)
            or not (0.65 * w12 * S <= h_12 <= 1.45 * w12 * S)
            or not (0.5 < det2 < 2.0)):
        return fallback(f"shift={max_corner_shift:.1f} h0={h_nut:.1f} h12={h_12:.1f} det2={det2:.3f}")

    print(f"calibrate_template: rails={len(xs)} top_inl={len(inl_t)} bot_inl={len(inl_b)} err=({err_t:.2f},{err_b:.2f})px max_shift={max_corner_shift:.1f}px")
    T_cal = cv2.warpPerspective(T, H_T_from_true @ Ai, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    if save_uv_path:
        U0, U1, V0, V1, Wuv, Huv = -0.02, float(uOf(20.6)), -0.20, 1.20, 1280, 280
        us = np.linspace(U0, U1, Wuv, dtype=np.float32)
        vs = np.linspace(V0, V1, Huv, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        hw = 0.5 * (wN + (w12 - wN) * (uu / 0.5))
        ruv = cv2.remap(np.clip(T_cal, 0, 255).astype(np.uint8),
                        ((uu - X0) * S).astype(np.float32),
                        (((vv - 0.5) * 2 * hw - Y0) * S).astype(np.float32),
                        cv2.INTER_LINEAR)
        ruv_bgr = cv2.cvtColor(ruv, cv2.COLOR_GRAY2BGR)
        ov = ruv_bgr.copy()
        for f in range(0, 21):
            x = int(round((uOf(f) - U0) / (U1 - U0) * (Wuv - 1)))
            col = (0, 0, 255) if f in (0, 12) else ((0, 255, 255) if f in (3, 5, 7, 9, 15, 17) else (0, 255, 0))
            cv2.line(ov, (x, 0), (x, Huv - 1), col, 1)
            cv2.putText(ov, str(f), (x + 2, 14), 0, 0.4, col, 1)
        for vline in (0.0, 1.0):
            y = int(round((vline - V0) / (V1 - V0) * (Huv - 1)))
            cv2.line(ov, (0, y), (Wuv - 1, y), (255, 0, 255), 1)
        cv2.imwrite(save_uv_path, np.vstack([ruv_bgr, ov]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return H_cal, T_cal

def pack_warps(ws):
    n = len(ws)
    arr = np.zeros((n, 3, 3), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    for i, w in enumerate(ws):
        if w is not None:
            arr[i] = w
            ok[i] = True
    return arr, ok

def unpack_warps(arr, ok):
    return [arr[i].copy() if ok[i] else None for i in range(len(ok))]

def run_clip(tag, ri, ci, pass_mode="all"):
    hand_vid = f"/tmp/sam/{tag}_sam.mp4"
    board_vid = f"/tmp/sam/{tag}_board_sam.mp4"
    init_json = f"/tmp/sam/{tag}_final.json"
    out_json = f"/tmp/sam/{tag}_v3.json"
    tcal_uv_jpg = f"/tmp/sam/{tag}_v3_Tcal_uv.jpg"
    p1_npz = f"/tmp/sam/{tag}_v3_p1.npz"

    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    wN, w12 = bt.get("wNut", W_NUT), bt.get("w12", W_12)
    cap = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0]); vf = cap.get(5)
    W, Hh = int(cap.get(3)), int(cap.get(4))
    hcap = cv2.VideoCapture(hand_vid)
    bcap = cv2.VideoCapture(board_vid)
    init_data = json.load(open(init_json))
    p_init = init_data["p"]

    frames, vis_masks, vis_clean, off_neck, H0_raw = [], [], [], [], []
    k = 0
    k19 = np.ones((19, 19), np.uint8)
    k9 = np.ones((9, 9), np.uint8)
    while True:
        ok, f = cap.read()
        if not ok: break
        okh, hm = hcap.read()
        okb, bm = bcap.read()
        raw_h = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros(f.shape[:2], bool)
        raw_b = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros(f.shape[:2], bool)
        row = p_init[k] if k < len(p_init) else None
        is_off = (row is None) and (raw_b.sum() < 2500 or raw_b.mean() > 0.40)
        h_bool = np.zeros(f.shape[:2], bool) if raw_h.mean() > 0.45 else raw_h
        if raw_b.mean() > 0.45:
            hd_ = cv2.dilate(h_bool.astype(np.uint8), k9)
            vis = (hd_ == 0).astype(np.uint8)
            vc = np.zeros(f.shape[:2], np.uint8)
        else:
            bd = cv2.dilate(raw_b.astype(np.uint8), k19)
            hd_ = cv2.dilate(h_bool.astype(np.uint8), k9)
            vis = ((bd > 0) & (hd_ == 0)).astype(np.uint8)
            vc = (raw_b & (~h_bool)).astype(np.uint8)
        frames.append(prep(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
        vis_masks.append(vis); vis_clean.append(vc); off_neck.append(is_off)
        H0_raw.append(None if row is None else H_from_row(row, wN, w12))
        k += 1
    cap.release(); hcap.release(); bcap.release()
    n = len(frames)
    print(f"=== {tag} (rec={ri} clip={ci}): {n} frames @ {vf:.2f}fps, off_neck={sum(off_neck)} ===", flush=True)

    yy, xx = np.mgrid[0:CH, 0:CW]
    Xc = xx / S + X0; Yc = yy / S + Y0
    halfw = 0.5 * (wN + (w12 - wN) * (Xc / 0.5))
    tmask = ((np.abs(Yc) < halfw * 1.20) & (Xc > -0.025) & (Xc < uOf(20.5))).astype(np.uint8)
    tmask_coarse = ((np.abs(Yc) < halfw * 1.45) & (Xc > -0.032) & (Xc < uOf(20.7))).astype(np.uint8)

    D4 = np.diag([0.25, 0.25, 1.0]); D4i = np.linalg.inv(D4)
    D2 = np.diag([0.50, 0.50, 1.0]); D2i = np.linalg.inv(D2)
    crit4 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 2e-4)
    crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 2e-4)
    crit1_p1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 3e-4)
    crit1_p2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 2e-4)

    frames4 = [cv2.resize(im, (W // 4, Hh // 4), interpolation=cv2.INTER_AREA) for im in frames]
    frames2 = [cv2.resize(im, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA) for im in frames]

    probe = np.float32([[(x - X0) * S, (y - Y0) * S] for x, y in [
        pl(0, 0, wN, w12), pl(0, 1, wN, w12),
        pl(uOf(7), 0, wN, w12), pl(uOf(7), 1, wN, w12),
        pl(uOf(14), 0, wN, w12), pl(uOf(14), 1, wN, w12),
    ]])[None]

    def pts_on_screen(Wc):
        return cv2.perspectiveTransform(probe, Wc)[0]

    def dist(Wa, Wb):
        pa = pts_on_screen(Wa); pb = pts_on_screen(Wb)
        inside = (pa[:, 0] >= 0) & (pa[:, 0] < W) & (pa[:, 1] >= 0) & (pa[:, 1] < Hh)
        if inside.sum() < 2:
            inside = np.ones(len(pa), dtype=bool)
        return float(np.abs(pa[inside] - pb[inside]).max())

    def mask_overlap(Wc, i):
        vc = vis_clean[i]
        cnt = int(vc.sum())
        if cnt < 200:
            return 1.0
        proj = cv2.warpPerspective(tmask, Wc, (W, Hh), flags=cv2.INTER_NEAREST) > 0
        return float((proj & (vc > 0)).sum() / cnt)

    def ecc_l2_l1(T2, T1, i, Wc_start, crit1_use):
        Wc = (Wc_start / Wc_start[2, 2]).astype(np.float64)
        vis = vis_masks[i]
        cc2_val = -1.0
        try:
            bm = cv2.warpPerspective(tmask, Wc, (W, Hh), flags=cv2.INTER_NEAREST)
            m2 = cv2.resize(((bm > 0) & (vis > 0)).astype(np.uint8), (W // 2, Hh // 2), interpolation=cv2.INTER_NEAREST)
            if m2.sum() > 250:
                cc2_m, W2 = cv2.findTransformECC(T2, frames2[i], (D2 @ Wc @ D2i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit2, m2, 3)
                Wc2 = D2i @ W2.astype(np.float64) @ D2
                Wc2 /= Wc2[2, 2]
                if dist(Wc2, Wc) < 60.0:
                    Wc = Wc2
                    cc2_val = float(cc2_m)
        except cv2.error:
            pass
        if 0.0 <= cc2_val < 0.25:
            return -1.0, None
        try:
            bm = cv2.warpPerspective(tmask, Wc, (W, Hh), flags=cv2.INTER_NEAREST)
            m1 = ((bm > 0) & (vis > 0)).astype(np.uint8)
            if m1.sum() < 800:
                return -1.0, None
            cc, Wr = cv2.findTransformECC(T1, frames[i], Wc.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit1_use, m1, 3)
            Wr64 = Wr.astype(np.float64)
            return float(cc), Wr64 / Wr64[2, 2]
        except cv2.error:
            return -1.0, None

    def ecc_3level(T4, T2, T1, i, init, crit1_use):
        Wc0 = (init / init[2, 2]).astype(np.float64)
        cc, Wr = ecc_l2_l1(T2, T1, i, Wc0, crit1_use)
        if Wr is not None and cc > CC_MIN:
            return cc, Wr
        vis = vis_masks[i]
        try:
            bm = cv2.warpPerspective(tmask_coarse, Wc0, (W, Hh), flags=cv2.INTER_NEAREST)
            m4 = cv2.resize(((bm > 0) & (vis > 0)).astype(np.uint8), (W // 4, Hh // 4), interpolation=cv2.INTER_NEAREST)
            if m4.sum() > 80:
                _, W4 = cv2.findTransformECC(T4, frames4[i], (D4 @ Wc0 @ D4i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit4, m4, 3)
                Wc4 = D4i @ W4.astype(np.float64) @ D4
                Wc4 /= Wc4[2, 2]
                if dist(Wc4, Wc0) < 90.0:
                    cc4_res, Wr4 = ecc_l2_l1(T2, T1, i, Wc4, crit1_use)
                    if Wr4 is not None and cc4_res > cc:
                        return cc4_res, Wr4
        except cv2.error:
            pass
        return cc, Wr

    def track(T_cal, W0_cal, crit1_use, seed_warps=None):
        T4 = cv2.resize(T_cal, (CW // 4, CH // 4), interpolation=cv2.INTER_AREA)
        T2 = cv2.resize(T_cal, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
        out = [None] * n
        acc = [False] * n
        ccs = [0.0] * n

        def eval_frame(i, inits, ref_neighbor, ref_gap, W0):
            best = (-2.0, None, -1.0, -1.0)
            tested = []
            for init in inits:
                if init is None: continue
                c_init = corners(init, wN, w12)
                if any(np.abs(c_init - ct).max() < 1.5 for ct in tested):
                    continue
                tested.append(c_init)
                cc, Wr = ecc_3level(T4, T2, T_cal, i, init, crit1_use)
                if Wr is None or cc <= CC_MIN: continue
                ov = mask_overlap(Wr, i)
                if ov < OVLP_MIN: continue
                drift = dist(Wr, W0) if W0 is not None else 0.0
                jump = dist(Wr, ref_neighbor) if ref_neighbor is not None else 0.0
                allow = JUMP_MAX * min(4, max(1, ref_gap))
                if drift < DRIFT_MAX and jump < allow and cc > best[0]:
                    best = (cc, Wr, ov, jump)
                if best[1] is not None and best[0] > 0.72:
                    break
            return best

        prev = None; corr = np.zeros(8); lastA = None; lastAi = -99
        for i in range(n):
            if i > 0 and i % 200 == 0:
                print(f"    fwd {i}/{n} acc={sum(acc)}", flush=True)
            if off_neck[i]:
                prev = None; corr[:] = 0; lastA = None; continue
            W0 = W0_cal[i]
            c0 = corners(W0) if W0 is not None else None
            carried = (H_from_corners(c0 + corr, wN, w12) @ Ai) if (c0 is not None and np.any(corr)) else W0
            cands = []
            if prev is not None: cands.append(prev)
            if seed_warps is not None and seed_warps[i] is not None: cands.append(seed_warps[i])
            if lastA is not None and lastA is not prev: cands.append(lastA)
            if carried is not None: cands.append(carried)
            if W0 is not None and W0 is not carried: cands.append(W0)
            if not cands:
                continue
            cc, Wr, ov, jump = eval_frame(i, cands, lastA, i - lastAi, W0)
            if Wr is not None:
                out[i] = Wr; acc[i] = True; ccs[i] = cc
                lastA = Wr; lastAi = i
                if c0 is not None:
                    corr = corners(Wr) - c0
                prev = Wr
            else:
                corr *= 0.90
                out[i] = prev if prev is not None else carried
                prev = out[i]

        fwd_acc = sum(acc)

        last_b = None; last_bi = n + 99; corr_b = np.zeros(8)
        for i in range(n - 1, -1, -1):
            if off_neck[i]:
                last_b = None; corr_b[:] = 0; continue
            if acc[i]:
                last_b = out[i]; last_bi = i
                if W0_cal[i] is not None:
                    corr_b = corners(out[i]) - corners(W0_cal[i])
                continue
            W0 = W0_cal[i]
            c0 = corners(W0) if W0 is not None else None
            carried_b = (H_from_corners(c0 + corr_b, wN, w12) @ Ai) if (c0 is not None and np.any(corr_b)) else W0
            cands = []
            if last_b is not None: cands.append(last_b)
            if seed_warps is not None and seed_warps[i] is not None: cands.append(seed_warps[i])
            if carried_b is not None: cands.append(carried_b)
            if W0 is not None and W0 is not carried_b: cands.append(W0)
            if not cands: continue
            cc, Wr, ov, jump = eval_frame(i, cands, last_b, last_bi - i, W0)
            if Wr is not None:
                out[i] = Wr; acc[i] = True; ccs[i] = cc
                last_b = Wr; last_bi = i
                if c0 is not None:
                    corr_b = corners(Wr) - c0

        valid_n = sum(1 for x in off_neck if not x)
        print(f"  forward={fwd_acc}/{valid_n}, after backward={sum(acc)}/{valid_n}", flush=True)
        return out, acc, ccs

    if pass_mode in ("all", "p1"):
        warps0 = [None if h is None else (h @ Ai) for h in H0_raw]
        valid0 = [i for i in range(n) if warps0[i] is not None and not off_neck[i] and init_data.get("acc", [1] * n)[i]]
        if len(valid0) < 20:
            valid0 = [i for i in range(n) if warps0[i] is not None and not off_neck[i]]
        T1, cov1 = build_template(frames, warps0, vis_masks, valid0)
        H_cal1, T1_cal = calibrate_template(T1, cov1, wN, w12)
        W0_cal1 = [None if h is None else (h @ H_cal1 @ Ai) for h in H0_raw]
        o1, a1, cc1 = track(T1_cal, W0_cal1, crit1_p1)

        T2, cov2 = build_template(frames, o1, vis_masks, [i for i in range(n) if a1[i]])
        H_cal2, T2_cal = calibrate_template(T2, cov2, wN, w12, save_uv_path=tcal_uv_jpg)
        A_H2_Ai = A @ H_cal2 @ Ai
        W0_cal2 = [None if w is None else (w @ A_H2_Ai) for w in W0_cal1]
        seed_cal2 = [(o1[i] @ A_H2_Ai) if (a1[i] and cc1[i] >= 0.70 and o1[i] is not None) else None for i in range(n)]
        seed_arr, seed_ok = pack_warps(seed_cal2)
        w0_arr, w0_ok = pack_warps(W0_cal2)
        np.savez(p1_npz, T2_cal=T2_cal, seed_arr=seed_arr, seed_ok=seed_ok, w0_arr=w0_arr, w0_ok=w0_ok, a1=np.array(a1, dtype=np.uint8))
        if pass_mode == "p1":
            print("saved", p1_npz, flush=True)
            return
    elif pass_mode == "p2":
        d = np.load(p1_npz)
        T2_cal = d["T2_cal"]
        seed_cal2 = unpack_warps(d["seed_arr"], d["seed_ok"])
        W0_cal2 = unpack_warps(d["w0_arr"], d["w0_ok"])
    else:
        raise ValueError(f"Unknown pass_mode: {pass_mode}")

    o2, a2, cc2 = track(T2_cal, W0_cal2, crit1_p2, seed_warps=seed_cal2)

    # Interpolate any remaining rejected non-off_neck frames
    C = [None if (o is None or off_neck[idx]) else corners(o) for idx, o in enumerate(o2)]
    i = 0
    while i < n:
        if not off_neck[i] and not a2[i]:
            j = i
            while j < n and not off_neck[j] and not a2[j]: j += 1
            L = i - 1 if i > 0 and C[i - 1] is not None and not off_neck[i - 1] else None
            R = j if j < n and C[j] is not None and not off_neck[j] else None
            for t in range(i, j):
                if L is not None and R is not None:
                    a = (t - L) / (R - L)
                    if W0_cal2[t] is not None and W0_cal2[L] is not None and W0_cal2[R] is not None:
                        c0 = corners(W0_cal2[t])
                        dL = C[L] - corners(W0_cal2[L]); dR = C[R] - corners(W0_cal2[R])
                        C[t] = c0 + dL * (1 - a) + dR * a
                    else:
                        C[t] = C[L] * (1 - a) + C[R] * a
                elif L is not None:
                    C[t] = C[L].copy()
                elif R is not None:
                    C[t] = C[R].copy()
            i = j
        else:
            i += 1

    out_rows = []
    for i in range(n):
        if off_neck[i] or C[i] is None:
            out_rows.append(None); continue
        c = C[i].copy()
        if 0 < i < n - 1 and C[i - 1] is not None and C[i + 1] is not None:
            mid = 0.5 * (C[i - 1] + C[i + 1])
            if np.abs(c - mid).max() < 1.2:
                c = 0.80 * c + 0.20 * mid
        out_rows.append([round(float(x), 2) for x in c] + [round(max(0.55, cc2[i]) if a2[i] else 0.50, 3)])

    json.dump({"fps": vf, "p": out_rows, "acc": [int(x) for x in a2], "cc": [round(float(x), 3) for x in cc2]}, open(out_json, "w"))
    print("saved", out_json, "accepted", sum(a2), "/", sum(1 for x in off_neck if not x), f"(total={n})", flush=True)

if __name__ == "__main__":
    if len(sys.argv) >= 4:
        pm = sys.argv[4] if len(sys.argv) >= 5 else "all"
        run_clip(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), pm)
    else:
        run_clip("sk1", 1, 0)
