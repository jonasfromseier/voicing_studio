"""Visual & quantitative audit of all 9 v3 tracks:
- Template UV sheets: /tmp/sam/v3_tcal_sheet1.jpg (sk2,tj,r1a,r1b), /tmp/sam/v3_tcal_sheet2.jpg (r2,jig,tom1,tom2)
- Summary table for all 9 clips: accepted/valid, ECC cc med/p10, mask IoU median, 1D template-shift median/p90
- 16-panel 8-clip visual grid proof: /tmp/sam/v3_all8_grid_proof.jpg
"""
import os

import json, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import recs, pl, uOf, H_from_row

CLIPS = [
    ("sk1",  1, 0, [200, 444]),
    ("sk2",  1, 1, [420, 660]),
    ("tj",   2, 0, [230, 440]),
    ("r1a",  3, 0, [150, 260]),
    ("r1b",  3, 1, [110, 170]),
    ("r2",   3, 2, [240, 400]),
    ("jig",  4, 0, [175, 290]),
    ("tom1", 0, 0, [250, 480]),
    ("tom2", 0, 1, [140, 270]),
]

U0, U1, V0, V1, Wuv, Huv = -0.02, float(uOf(20.6)), -0.20, 1.20, 1280, 280
us = np.linspace(U0, U1, Wuv, dtype=np.float32)
vs = np.linspace(V0, V1, Huv, dtype=np.float32)
uu, vv = np.meshgrid(us, vs)
U_PER_UVPX = (U1 - U0) / (Wuv - 1)
v_inner = (vs >= 0.12) & (vs <= 0.88)

def draw_thin_grid(im, H, wN, w12, label):
    ov = im.copy()
    def P(u, v):
        x, y = pl(u, v, wN, w12)
        p = H @ np.array([x, y, 1.0])
        return (int(round(p[0] / p[2])), int(round(p[1] / p[2])))
    for f in range(0, 21):
        u = uOf(f); a, b = P(u, 0.0), P(u, 1.0)
        col = (0, 0, 255) if f in (0, 12) else ((0, 255, 255) if f in (3, 5, 7, 9, 15, 17) else (0, 255, 0))
        cv2.line(ov, a, b, col, 1, cv2.LINE_AA)
        if f in (0, 3, 5, 7, 9, 12, 15, 17):
            u_num = -0.005 if f == 0 else 0.5 * (uOf(f - 1) + uOf(f))
            pt = P(u_num, -0.32)
            cv2.putText(ov, str(f), (pt[0] - 6, pt[1]), 0, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(ov, str(f), (pt[0] - 6, pt[1]), 0, 0.44, col, 1, cv2.LINE_AA)
    for vv_line in (0.0, 1.0):
        pts = [P(uOf(f), vv_line) for f in range(0, 21)]
        for p1, p2 in zip(pts, pts[1:]):
            cv2.line(ov, p1, p2, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(ov, label, (10, 28), 0, 0.68, (0, 0, 0), 4)
    cv2.putText(ov, label, (10, 28), 0, 0.68, (0, 255, 255), 2)
    return ov

def stitch_tcal(tags, out_path):
    strips = []
    for tag in tags:
        im = cv2.imread(f"/tmp/sam/{tag}_v3_Tcal_uv.jpg")
        assert im is not None, f"missing /tmp/sam/{tag}_v3_Tcal_uv.jpg"
        cv2.putText(im, f"{tag} T_cal", (10, 24), 0, 0.75, (0, 0, 0), 4)
        cv2.putText(im, f"{tag} T_cal", (10, 24), 0, 0.75, (0, 255, 255), 2)
        strips.append(im)
    cv2.imwrite(out_path, np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out_path)

def audit_one(tag, ri, ci):
    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    wN, w12 = bt.get("wNut", 0.067), bt.get("w12", 0.083)
    hw = 0.5 * (wN + (w12 - wN) * (uu / 0.5))
    pts_pl = np.stack([uu, (vv - 0.5) * 2.0 * hw, np.ones_like(uu)], -1).reshape(-1, 3)

    E = json.load(open(f"/tmp/sam/{tag}_v3.json"))
    t_path = "/tmp/sam/sk1_v3_Tcal_fixed_uv.jpg" if tag == "sk1" else f"/tmp/sam/{tag}_v3_Tcal_uv.jpg"
    t_im = cv2.imread(t_path)
    t_g = cv2.cvtColor(t_im[:Huv], cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof_T = t_g[v_inner, :].mean(0)
    hp_T = prof_T - cv2.GaussianBlur(prof_T[None], (31, 1), 7)[0]
    t_cov_x = t_g[v_inner, :].std(0) > 2.0

    vcap = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0])
    hcap = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")
    bcap = cv2.VideoCapture(f"/tmp/sam/{tag}_board_sam.mp4")

    ious, tshifts, ccs = [], [], []
    valid_frames = 0
    for i, row in enumerate(E["p"]):
        ok, f = vcap.read(); okh, hm = hcap.read(); okb, bm = bcap.read()
        if not ok: break
        if row is None: continue
        valid_frames += 1
        ccs.append(E["cc"][i] if "cc" in E else row[8])
        h_bool = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros((540, 960), bool)
        b_bool = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros((540, 960), bool)
        if h_bool.mean() > 0.45: h_bool[:] = False
        if b_bool.mean() > 0.45: b_bool[:] = False
        H = H_from_row(row, wN, w12)

        poly = np.float32([H @ np.array([*pl(u, v, wN, w12), 1.0]) for u, v in [
            (-0.015, -0.04), (float(uOf(20.4)), -0.04), (float(uOf(20.4)), 1.03), (-0.015, 1.03)
        ]])
        poly = np.round(poly[:, :2] / poly[:, 2:3]).astype(np.int32)
        proj_mask = np.zeros((540, 960), np.uint8)
        cv2.fillPoly(proj_mask, [poly], 1)
        vis_sam = b_bool & (~h_bool)
        vis_proj = (proj_mask > 0) & (~h_bool)
        if vis_sam.sum() > 200:
            ious.append(float((vis_sam & vis_proj).sum() / max(1, (vis_sam | vis_proj).sum())))

        # Template-shift residual via normalized 1D correlation vs hp_T
        p = pts_pl @ H.T
        mx = (p[:, 0] / p[:, 2]).reshape(Huv, Wuv).astype(np.float32)
        my = (p[:, 1] / p[:, 2]).reshape(Huv, Wuv).astype(np.float32)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ruv = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
        huv = cv2.remap(h_bool.astype(np.uint8), mx, my, cv2.INTER_NEAREST) > 0
        on_uv = (mx >= 1) & (mx < 959) & (my >= 1) & (my < 539)
        valid_uv = (~huv) & on_uv
        cnt_x = valid_uv[v_inner, :].sum(0)
        good_x = cnt_x >= max(15, int(0.35 * v_inner.sum()))
        prof = np.zeros(Wuv, np.float32)
        prof[good_x] = (ruv[v_inner, :] * valid_uv[v_inner, :]).sum(0)[good_x] / cnt_x[good_x]
        w_f = good_x.astype(np.float32)
        num = cv2.GaussianBlur((prof * w_f)[None], (31, 1), 7)[0]
        den = cv2.GaussianBlur(w_f[None], (31, 1), 7)[0]
        hp = prof - np.where(den > 0.2, num / np.maximum(den, 1e-4), prof)

        g_win = good_x & t_cov_x & (us >= 0.02) & (us <= uOf(18.5))
        if g_win.sum() > 120:
            shifts = np.arange(-12, 13)
            a_vec = hp[g_win]; a_vec = a_vec - a_vec.mean()
            na = np.linalg.norm(a_vec) + 1e-6
            corrs = []
            for s in shifts:
                b_vec = np.roll(hp_T, s)[g_win]; b_vec = b_vec - b_vec.mean()
                corrs.append(float(np.dot(a_vec, b_vec) / (na * (np.linalg.norm(b_vec) + 1e-6))))
            corrs = np.array(corrs)
            jb = int(np.argmax(corrs))
            s_sub = float(shifts[jb])
            if 0 < jb < len(shifts) - 1:
                s_sub += float(np.clip(0.5 * (corrs[jb - 1] - corrs[jb + 1]) / (corrs[jb - 1] - 2 * corrs[jb] + corrs[jb + 1] + 1e-6), -0.5, 0.5))
            pA7 = H @ np.array([uOf(7) - 0.005, 0.0, 1.0]); pB7 = H @ np.array([uOf(7) + 0.005, 0.0, 1.0])
            pA7 /= pA7[2]; pB7 /= pB7[2]
            tshifts.append(abs(s_sub) * U_PER_UVPX * (float(np.linalg.norm(pB7[:2] - pA7[:2])) / 0.01))

    vcap.release(); hcap.release(); bcap.release()
    acc_cnt = sum(1 for i, a in enumerate(E["acc"]) if a and E["p"][i] is not None)
    return {
        "tag": tag, "acc": acc_cnt, "valid": valid_frames, "total": len(E["p"]),
        "cc_med": float(np.median(ccs)), "cc_p10": float(np.percentile(ccs, 10)),
        "iou_med": float(np.median(ious)) if ious else 0.0,
        "ts_med": float(np.median(tshifts)) if tshifts else -1.0,
        "ts_p90": float(np.percentile(tshifts, 90)) if tshifts else -1.0,
    }

def main():
    stitch_tcal(["sk2", "tj", "r1a", "r1b"], "/tmp/sam/v3_tcal_sheet1.jpg")
    stitch_tcal(["r2", "jig", "tom1", "tom2"], "/tmp/sam/v3_tcal_sheet2.jpg")

    print(f"{'tag':5s} | {'acc/val (tot)':15s} | {'cc med/p10':11s} | {'IoU med':7s} | {'tshift med/p90 (px)':19s}")
    print("-" * 70)
    for tag, ri, ci, _ in CLIPS:
        st = audit_one(tag, ri, ci)
        print(f"{st['tag']:5s} | {st['acc']:3d}/{st['valid']:3d} ({st['total']:3d}) | {st['cc_med']:.3f}/{st['cc_p10']:.3f} |  {st['iou_med']:.3f}  | {st['ts_med']:.2f} / {st['ts_p90']:.2f}")

    # 16-panel visual grid proof for all 8 newly tracked clips (4 cols x 4 rows)
    tiles = []
    for tag, ri, ci, fids in CLIPS[1:]:
        rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
        wN, w12 = bt.get("wNut", 0.067), bt.get("w12", 0.083)
        E = json.load(open(f"/tmp/sam/{tag}_v3.json"))
        vc = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0])
        for fi in fids:
            if E["p"][fi] is None:
                fi = min((k for k, r in enumerate(E["p"]) if r is not None), key=lambda k: abs(k - fi))
            vc.set(1, fi); _, f = vc.read()
            H = H_from_row(E["p"][fi], wN, w12)
            ov = draw_thin_grid(f, H, wN, w12, f"{tag} f={fi} acc={E['acc'][fi]}")
            tiles.append(cv2.resize(ov, (640, 360), interpolation=cv2.INTER_AREA))
        vc.release()
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite("/tmp/sam/v3_all8_grid_proof.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote /tmp/sam/v3_all8_grid_proof.jpg")

if __name__ == "__main__":
    main()
