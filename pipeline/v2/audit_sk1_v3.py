"""Objective per-frame geometric error audit on ALL 694 frames of sk1_v3.json + kymograph vs sk1_final.json."""
import os

import json, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import pl, uOf, H_from_row

VID = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4")
HAND = "/tmp/sam/sk1_sam.mp4"
BOARD = "/tmp/sam/sk1_board_sam.mp4"
V3_JSON = "/tmp/sam/sk1_v3.json"
V2_JSON = "/tmp/sam/sk1_final.json"

wN, w12 = 0.067, 0.083
U0, U1, V0, V1, Wuv, Huv = -0.02, float(uOf(20.6)), -0.22, 1.22, 1280, 288
us = np.linspace(U0, U1, Wuv, dtype=np.float32)
vs = np.linspace(V0, V1, Huv, dtype=np.float32)
uu, vv = np.meshgrid(us, vs)
hw = 0.5 * (wN + (w12 - wN) * (uu / 0.5))
X_pl = uu.copy()
Y_pl = ((vv - 0.5) * 2.0 * hw).astype(np.float32)

# Precompute UV pixel positions of integer frets 1..20
FRET_X = {f: int(round((uOf(f) - U0) / (U1 - U0) * (Wuv - 1))) for f in range(1, 21)}
U_PER_UVPX = (U1 - U0) / (Wuv - 1)
V_PER_UVPX = (V1 - V0) / (Huv - 1)

def draw_thin_grid(im, H, label):
    ov = im.copy()
    def P(u, v):
        x, y = pl(u, v, wN, w12)
        p = H @ np.array([x, y, 1.0])
        return (int(round(p[0] / p[2])), int(round(p[1] / p[2])))
    for f in range(0, 21):
        u = uOf(f); a, b = P(u, 0.0), P(u, 1.0)
        col = (0, 0, 255) if f in (0, 12) else ((0, 255, 255) if f in (3, 5, 7, 9, 15, 17) else (0, 255, 0))
        cv2.line(ov, a, b, col, 1, cv2.LINE_AA)
        if f in (0, 3, 5, 7, 9, 12, 15, 17, 20):
            pt = P(u, -0.32)
            cv2.putText(ov, str(f), (pt[0] - 6, pt[1]), 0, 0.42, (0, 0, 0), 3)
            cv2.putText(ov, str(f), (pt[0] - 6, pt[1]), 0, 0.42, col, 1)
    for vv_line in (0.0, 1.0):
        pts = [P(uOf(f), vv_line) for f in range(0, 21)]
        for p1, p2 in zip(pts, pts[1:]):
            cv2.line(ov, p1, p2, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(ov, label, (10, 28), 0, 0.65, (0, 0, 0), 4)
    cv2.putText(ov, label, (10, 28), 0, 0.65, (0, 255, 255), 2)
    return ov

def make_kymo(E2, E3, out_path):
    # Warp each frame onto [0..uOf(20.6)] at y_mid and average v in [0.15..0.85] excluding hand
    Wk = 900
    uk = np.linspace(-0.02, float(uOf(20.5)), Wk, dtype=np.float32)
    vk = np.linspace(0.15, 0.85, 24, dtype=np.float32)
    uug, vvg = np.meshgrid(uk, vk)
    hwk = 0.5 * (wN + (w12 - wN) * (uug / 0.5))
    Xk = uug; Yk = (vvg - 0.5) * 2.0 * hwk
    pts_pl = np.stack([Xk, Yk, np.ones_like(Xk)], -1).reshape(-1, 3)

    vcap = cv2.VideoCapture(VID); hcap = cv2.VideoCapture(HAND)
    n = len(E3["p"])
    left_rows, right_rows = [], []
    for i in range(n):
        ok, f = vcap.read(); okh, hm = hcap.read()
        if not ok: break
        h_bool = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127).astype(np.uint8) if okh else np.zeros((540, 960), np.uint8)
        for E, dst_list in ((E2, left_rows), (E3, right_rows)):
            row = E["p"][i]
            if row is None:
                dst_list.append(np.zeros((1, Wk, 3), np.uint8)); continue
            H = H_from_row(row, wN, w12)
            p = pts_pl @ H.T
            mx = (p[:, 0] / p[:, 2]).reshape(24, Wk).astype(np.float32)
            my = (p[:, 1] / p[:, 2]).reshape(24, Wk).astype(np.float32)
            strip = cv2.remap(f, mx, my, cv2.INTER_LINEAR)
            dst_list.append(strip.mean(0)[None].astype(np.uint8))
    L = np.vstack(left_rows); R = np.vstack(right_rows)
    for fr in (0, 3, 5, 7, 9, 12, 15, 17, 20):
        x = int(round((uOf(fr) + 0.02) / (float(uOf(20.5)) + 0.02) * (Wk - 1)))
        for img in (L, R):
            cv2.line(img, (x, 0), (x, img.shape[0] - 1), (0, 255, 255) if fr in (0, 12) else (0, 200, 0), 1)
    cv2.putText(L, "v2 (sk1_final)", (12, 26), 0, 0.7, (0, 255, 255), 2)
    cv2.putText(R, "v3 (calibrated full 0..20)", (12, 26), 0, 0.7, (0, 255, 255), 2)
    kymo = np.hstack([L, np.full((L.shape[0], 6, 3), 255, np.uint8), R])
    cv2.imwrite(out_path, kymo, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote kymograph", out_path)

def main():
    E3 = json.load(open(V3_JSON))
    E2 = json.load(open(V2_JSON))
    vcap = cv2.VideoCapture(VID)
    hcap = cv2.VideoCapture(HAND)
    bcap = cv2.VideoCapture(BOARD)
    n = len(E3["p"])
    pts_pl = np.stack([X_pl, Y_pl, np.ones_like(X_pl)], -1).reshape(-1, 3)

    # Calibrated template high-pass fret reference (top half of sk1_v3_Tcal_fixed_uv.jpg)
    t_im = cv2.imread("/tmp/sam/sk1_v3_Tcal_fixed_uv.jpg")
    t_huv = t_im.shape[0] // 2
    t_g = cv2.cvtColor(t_im[:t_huv], cv2.COLOR_BGR2GRAY).astype(np.float32)
    vs_t = np.linspace(-0.20, 1.20, t_huv)
    prof_T = t_g[(vs_t >= 0.12) & (vs_t <= 0.88), :].mean(0)
    hp_T = prof_T - cv2.GaussianBlur(prof_T[None], (31, 1), 7)[0]

    fret_errs, sharp_fret_errs, rail_errs, ious, tshifts = [], [], [], [], []
    per_frame = []
    v_inner = (vs >= 0.12) & (vs <= 0.88)

    for i in range(n):
        ok, f = vcap.read(); okh, hm = hcap.read(); okb, bm = bcap.read()
        if not ok: break
        h_bool = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros((540, 960), bool)
        b_bool = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros((540, 960), bool)
        row = E3["p"][i]
        H = H_from_row(row, wN, w12)
        p = pts_pl @ H.T
        mx = (p[:, 0] / p[:, 2]).reshape(Huv, Wuv).astype(np.float32)
        my = (p[:, 1] / p[:, 2]).reshape(Huv, Wuv).astype(np.float32)

        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ruv = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
        huv = cv2.remap(h_bool.astype(np.uint8), mx, my, cv2.INTER_NEAREST) > 0
        on_uv = (mx >= 1) & (mx < 959) & (my >= 1) & (my < 539)
        valid_uv = (~huv) & on_uv

        # 1. Fret-wire error in video px across frets 1..20 (narrower (31,1), sigma=7 baseline for high frets)
        inner_v_mask = valid_uv[v_inner, :]
        inner_vals = ruv[v_inner, :]
        cnt_x = inner_v_mask.sum(0)
        prof = np.zeros(Wuv, np.float32)
        good_x = cnt_x >= max(15, int(0.35 * v_inner.sum()))
        prof[good_x] = (inner_vals * inner_v_mask).sum(0)[good_x] / cnt_x[good_x]
        w_f = good_x.astype(np.float32)
        num = cv2.GaussianBlur((prof * w_f)[None], (31, 1), 7)[0]
        den = cv2.GaussianBlur(w_f[None], (31, 1), 7)[0]
        base = np.where(den > 0.2, num / np.maximum(den, 1e-4), prof)
        hp = prof - base

        f_errs_i, peak_vals = [], []
        for fr in range(1, 21):
            xf = FRET_X[fr]
            if not good_x[max(0, xf - 8):min(Wuv, xf + 9)].all():
                continue
            win = hp[xf - 10:xf + 11]
            j = int(np.argmax(win))
            if win[j] < 3.0 or j == 0 or j == len(win) - 1:
                continue
            dx = 0.5 * (win[j - 1] - win[j + 1]) / (win[j - 1] - 2 * win[j] + win[j + 1] + 1e-6)
            x_peak = (xf - 10) + j + float(np.clip(dx, -0.5, 0.5))
            pA = H @ np.array([uOf(fr) - 0.005, 0.0, 1.0]); pB = H @ np.array([uOf(fr) + 0.005, 0.0, 1.0])
            pA /= pA[2]; pB /= pB[2]
            vid_px_per_u = float(np.linalg.norm(pB[:2] - pA[:2])) / 0.01
            f_errs_i.append(abs(x_peak - xf) * U_PER_UVPX * vid_px_per_u)
            peak_vals.append(float(win[j]))

        f_med = float(np.median(f_errs_i)) if f_errs_i else np.nan
        prom = float(np.median(peak_vals)) if peak_vals else 0.0
        if not np.isnan(f_med):
            fret_errs.append(f_med)
            if 490 <= i <= 650:
                sharp_fret_errs.append(f_med)

        # 1b. Template-shift sub-pixel residual via normalized 1D correlation vs hp_T over clean board u in [0.02..uOf(19)]
        x_lo = int(round((0.02 - U0) / U_PER_UVPX))
        x_hi = int(round((uOf(19.0) - U0) / U_PER_UVPX))
        g_win = good_x & (np.arange(Wuv) >= x_lo) & (np.arange(Wuv) <= x_hi)
        tshift_px = np.nan
        if g_win.sum() > 150:
            shifts = np.arange(-12, 13)
            corrs = []
            a_vec = hp[g_win]; a_vec = a_vec - a_vec.mean()
            na = np.linalg.norm(a_vec) + 1e-6
            for s in shifts:
                b_vec = np.roll(hp_T, s)[g_win]; b_vec = b_vec - b_vec.mean()
                corrs.append(float(np.dot(a_vec, b_vec) / (na * (np.linalg.norm(b_vec) + 1e-6))))
            corrs = np.array(corrs)
            jb = int(np.argmax(corrs))
            s_sub = float(shifts[jb])
            if 0 < jb < len(shifts) - 1:
                s_sub += float(np.clip(0.5 * (corrs[jb - 1] - corrs[jb + 1]) / (corrs[jb - 1] - 2 * corrs[jb] + corrs[jb + 1] + 1e-6), -0.5, 0.5))
            # Convert uv-px shift at fret 7 into video px
            pA7 = H @ np.array([uOf(7) - 0.005, 0.0, 1.0]); pB7 = H @ np.array([uOf(7) + 0.005, 0.0, 1.0])
            pA7 /= pA7[2]; pB7 /= pB7[2]
            tshift_px = abs(s_sub) * U_PER_UVPX * (float(np.linalg.norm(pB7[:2] - pA7[:2])) / 0.01)
            tshifts.append(tshift_px)

        # 2. Rail error (v=0, v=1) in video px across fret spaces 1..13
        rail_ds = []
        mid_row = int(round((0.5 - V0) / V_PER_UVPX))
        top_pk_lo = int(round((-0.18 - V0) / V_PER_UVPX))
        top_pk_hi = int(round((0.12 - V0) / V_PER_UVPX))
        bot_pk_lo = int(round((0.88 - V0) / V_PER_UVPX))
        bot_pk_hi = int(round((1.18 - V0) / V_PER_UVPX))
        x_r0 = int(round((uOf(0.8) - U0) / (U1 - U0) * (Wuv - 1)))
        x_r1 = int(round((uOf(13.5) - U0) / (U1 - U0) * (Wuv - 1)))
        for x in range(x_r0, x_r1, 14):
            if not valid_uv[top_pk_lo:bot_pk_hi, x].all(): continue
            col = ruv[:, max(0, x-3):min(Wuv, x+4)].mean(1)
            wood_m = float(np.median(col[int(round((0.25-V0)/V_PER_UVPX)):int(round((0.75-V0)/V_PER_UVPX))]))
            ypk_t = top_pk_lo + int(np.argmax(col[top_pk_lo:top_pk_hi]))
            ypk_b = bot_pk_lo + int(np.argmax(col[bot_pk_lo:bot_pk_hi]))
            if col[ypk_t] - wood_m < 20 or col[ypk_b] - wood_m < 20: continue
            ht_thr = 0.5 * (col[ypk_t] + wood_m)
            hb_thr = 0.5 * (col[ypk_b] + wood_m)
            it = ib = None
            for y in range(ypk_t, mid_row):
                if col[y] >= ht_thr and col[y + 1] < ht_thr:
                    it = y + (col[y] - ht_thr) / max(1e-6, col[y] - col[y + 1]); break
            for y in range(ypk_b, mid_row, -1):
                if col[y] >= hb_thr and col[y - 1] < hb_thr:
                    ib = y - (col[y] - hb_thr) / max(1e-6, col[y] - col[y - 1]); break
            if it is not None and ib is not None:
                vt = V0 + it * V_PER_UVPX; vb = V0 + ib * V_PER_UVPX
                u_cur = us[x]
                q0 = H @ np.array([*pl(u_cur, 0.0, wN, w12), 1.0]); q1 = H @ np.array([*pl(u_cur, 1.0, wN, w12), 1.0])
                q0 /= q0[2]; q1 /= q1[2]
                board_w_px = float(np.linalg.norm(q1[:2] - q0[:2]))
                rail_ds.append(0.5 * (abs(vt - 0.0) + abs(vb - 1.0)) * board_w_px)
        r_med = float(np.median(rail_ds)) if rail_ds else np.nan
        if not np.isnan(r_med):
            rail_errs.append(r_med)

        # 3. Board mask IoU outside hand: project board poly [-0.015..uOf(20.4)] x [-0.04..1.03] to 960x540
        poly = np.float32([H @ np.array([*pl(u, v, wN, w12), 1.0]) for u, v in [
            (-0.015, -0.04), (float(uOf(20.4)), -0.04), (float(uOf(20.4)), 1.03), (-0.015, 1.03)
        ]])
        poly = np.round(poly[:, :2] / poly[:, 2:3]).astype(np.int32)
        proj_mask = np.zeros((540, 960), np.uint8)
        cv2.fillPoly(proj_mask, [poly], 1)
        vis_sam = b_bool & (~h_bool)
        vis_proj = (proj_mask > 0) & (~h_bool)
        inter = (vis_sam & vis_proj).sum()
        union = (vis_sam | vis_proj).sum()
        iou = float(inter / max(1, union))
        ious.append(iou)
        per_frame.append((i, E3["acc"][i], E3["cc"][i], f_med, r_med, iou, tshift_px, prom, len(f_errs_i)))

    print(f"\n=== sk1_v3 Objective Audit ({n} frames) ===")
    print(f"Accepted: {sum(E3['acc'])} / {n} (ECC cc: median={np.median(E3['cc']):.3f}, p10={np.percentile(E3['cc'],10):.3f})")
    print(f"Sharp frames (490..650, n={len(sharp_fret_errs)}) fret-wire err (video px): median={np.median(sharp_fret_errs):.2f}  p90={np.percentile(sharp_fret_errs,90):.2f}  max={np.max(sharp_fret_errs):.2f}")
    print(f"All-frames fret-wire peak err (video px, n={len(fret_errs)}): median={np.median(fret_errs):.2f}  p90={np.percentile(fret_errs,90):.2f}  p95={np.percentile(fret_errs,95):.2f}  max={np.max(fret_errs):.2f}")
    print(f"Template-shift residual (1D corr vs T_cal, video px, n={len(tshifts)}): median={np.median(tshifts):.2f}  p90={np.percentile(tshifts,90):.2f}  p95={np.percentile(tshifts,95):.2f}  max={np.max(tshifts):.2f}")
    print(f"Rail edge err (video px, n={len(rail_errs)}): median={np.median(rail_errs):.2f}  p90={np.percentile(rail_errs,90):.2f}  p95={np.percentile(rail_errs,95):.2f}  max={np.max(rail_errs):.2f}")
    print(f"Board Mask IoU (outside hand): median={np.median(ious):.3f}  p10={np.percentile(ious,10):.3f}  min={np.min(ious):.3f}")

    worst = sorted(per_frame, key=lambda x: (-(x[6] if not np.isnan(x[6]) else 0.0), x[5]))
    print("\nTop 10 worst frames by template-shift residual:")
    for row in worst[:10]:
        print(f"  f={row[0]:3d} acc={row[1]} cc={row[2]:.3f} tshift={row[6]:.2f}px ferr={row[3]:.2f}px rerr={row[4]:.2f}px iou={row[5]:.3f}")

    w6_idx = [r[0] for r in worst[:6]]
    w_tiles = []
    for fi in w6_idx:
        vcap.set(1, fi); _, f = vcap.read()
        row = E3["p"][fi]; H = H_from_row(row, wN, w12)
        r_info = per_frame[fi]
        lbl = f"f={fi} ts={r_info[6]:.2f}px fe={r_info[3]:.2f}px iou={r_info[5]:.2f}"
        w_tiles.append(draw_thin_grid(f, H, lbl))
    grid = np.vstack([np.hstack(w_tiles[i:i+2]) for i in range(0, 6, 2)])
    cv2.imwrite("/tmp/sam/sk1_v3_worst6.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote /tmp/sam/sk1_v3_worst6.jpg")

    make_kymo(E2, E3, "/tmp/sam/k_sk1_v3.jpg")

if __name__ == "__main__":
    main()
