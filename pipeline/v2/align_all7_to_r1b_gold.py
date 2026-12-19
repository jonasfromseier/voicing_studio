#!/usr/bin/env python3
"""Snap all 7 Margaret HD close-up clips (sk1, sk2, tj, r1a, r1b, r2, jig) to the exact
gold-standard geometry of r1b (pixel-exact top & bottom white binding rails + dead-center
12-TET silver fret wires 0..16).

Why: ecc_track3's original top-rail edge detector was pulled ~10-18px below the real top
white binding by the thick 6th string / shadow on sk1, sk2, tj, r2, jig (and sk2 Bar 67
also drifted +4px toward the nut on upper frets). Aligning each clip's median fretboard
template directly against r1b's gold-standard template snaps both rails and all 16 frets
to sub-pixel perfection in ~15 seconds.
"""
import argparse
import json
import os
import re

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
REC_JS = os.path.join(REPO, "data", "recordings.js")

W_NUT, W_12 = 0.067, 0.083
def uOf(f):
    return 1.0 - 2.0 ** (-f / 12.0)

def pl(u, v, wN=W_NUT, w12=W_12):
    return [u, (v - 0.5) * (wN + (w12 - wN) * (u / 0.5))]

X0, X1 = -0.035, float(uOf(17.5))
Y0, Y1 = -0.085, 0.085
S = 1400.0
CW, CH = int(round((X1 - X0) * S)), int(round((Y1 - Y0) * S))
A = np.array([[S, 0.0, -X0 * S], [0.0, S, -Y0 * S], [0.0, 0.0, 1.0]], np.float64)
Ai = np.linalg.inv(A)


def load_recs():
    src = open(REC_JS).read()
    m = re.match(r"(\s*window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$", src, re.S)
    return m.group(1), json.loads(m.group(2)), m.group(3)


def H_from_row(row):
    src = np.float32([pl(0, 0), pl(0, 1), pl(0.5, 0), pl(0.5, 1)])
    dst = np.float32([[row[0], row[1]], [row[2], row[3]], [row[4], row[5]], [row[6], row[7]]])
    return cv2.getPerspectiveTransform(src, dst)


def row_from_W(Wc, conf):
    H = Wc @ A
    pts = cv2.perspectiveTransform(np.float32([[pl(0, 0), pl(0, 1), pl(0.5, 0), pl(0.5, 1)]]), H)[0].reshape(-1)
    return [round(float(x), 2) for x in pts] + [conf]


def build_median_template(recs, ri, ci, tag, frange=None, max_samples=45):
    c = recs[ri]["hdClips"][ci]
    mp4 = os.path.join(REPO, c["src"].split("?")[0])
    cap = cv2.VideoCapture(mp4)
    hcap = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")
    n = min(len(c["p"]), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    i0, i1 = (0, n) if frange is None else (max(0, frange[0]), min(n, frange[1]))
    step = max(1, (i1 - i0) // max_samples)
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    st = []
    for fi in range(i0, i1, step):
        row = c["p"][fi]
        if not isinstance(row, list) or (row[8] if len(row) > 8 else 1.0) < 0.35:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: continue
        hcap.set(cv2.CAP_PROP_POS_FRAMES, fi); okh, hf = hcap.read()
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hb = cv2.dilate((hf[:, :, 1] > 127).astype(np.uint8), k9) > 0 if okh else np.zeros(g.shape, bool)
        W = H_from_row(row) @ Ai
        r = cv2.warpPerspective(g, W, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        hm = cv2.warpPerspective(hb.astype(np.uint8), W, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        ones = cv2.warpPerspective(np.ones(g.shape, np.uint8), W, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        r[(hm > 0) | (ones == 0)] = np.nan
        st.append(r)
    cap.release(); hcap.release()
    stacked = np.stack(st)
    cov = np.sum(~np.isnan(stacked), axis=0)
    with np.errstate(all="ignore"):
        T = np.nanmedian(stacked, axis=0)
    # Fill NaNs horizontally for smooth filtering
    T_fill = T.copy()
    for y in range(CH):
        row = T_fill[y]
        good = ~np.isnan(row)
        if good.any() and not good.all():
            xs = np.arange(CW)
            T_fill[y] = np.interp(xs, xs[good], row[good])
    T_fill[np.isnan(T_fill)] = 90.0
    return T_fill.astype(np.float32), (cov >= max(2, int(0.12 * len(st)))).astype(np.uint8)


def solve_template_align(T_gold, cov_gold, T_clip, cov_clip, glare_mode=False):
    """Find 3x3 homography H_c (in template pixel coords) such that warping T_clip by H_c
    aligns T_clip's top/bottom white binding rails, nut, and frets 0..16 onto T_gold.
    Specifically: T_aligned(x) = T_clip(H_c @ x), so W_new = W_old @ H_c."""
    yy, xx = np.mgrid[0:CH, 0:CW]
    Xc = xx / S + X0
    Yc = yy / S + Y0
    halfw = 0.5 * (W_NUT + (W_12 - W_NUT) * (Xc / 0.5))
    # Include BOTH binding rails (up to 1.40x halfw) AND nut (Xc >= -0.025) so top/bottom rails lock dead-on!
    roi = ((np.abs(Yc) < halfw * 1.45) & (Xc > -0.026) & (Xc < uOf(16.8))).astype(np.uint8)
    mask = ((roi > 0) & (cov_gold > 0) & (cov_clip > 0)).astype(np.uint8)

    def feat(T, invert_interior=False):
        sm = cv2.GaussianBlur(T, (5, 5), 1.0)
        bg = cv2.GaussianBlur(sm, (0, 0), 22.0)
        hp = np.clip(sm - bg, -65.0, 65.0)
        if invert_interior:
            # In glare mode, the wood/fret interior is contrast-inverted, while the outer binding rails
            # (near |Yc| >= 0.85*halfw) and nut (Xc < 0.015) are NOT inverted!
            interior = ((np.abs(Yc) < halfw * 0.82) & (Xc > 0.020)).astype(np.float32)
            interior = cv2.GaussianBlur(interior, (9, 9), 2.5)
            # Use edge magnitude |gx| inside interior so bright->dark fret wire peaks match T_gold's bright fret wire edges,
            # while keeping normal signed hp on both white binding rails & white nut!
            gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
            gx = np.clip(gx, 0, 80.0) - 20.0
            return (1.0 - interior) * hp + interior * (0.65 * gx) + 128.0
        return hp + 128.0

    if glare_mode:
        F_gold = feat(T_gold, invert_interior=True)
        F_clip = feat(T_clip, invert_interior=True)
    else:
        # Blend 70% local-high-pass + 30% normalized grayscale so BOTH white binding rails AND metal fret wires lock!
        F_gold = 0.70 * feat(T_gold, False) + 0.30 * cv2.GaussianBlur(T_gold, (5, 5), 1.0)
        F_clip = 0.70 * feat(T_clip, False) + 0.30 * cv2.GaussianBlur(T_clip, (5, 5), 1.0)

    # 2-level ECC: 1/2 -> 1/1
    D2 = np.diag([0.5, 0.5, 1.0]); D2i = np.linalg.inv(D2)
    W = np.eye(3, dtype=np.float64)
    crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    crit1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)

    Fg2 = cv2.resize(F_gold, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
    Fc2 = cv2.resize(F_clip, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(mask, (CW // 2, CH // 2), interpolation=cv2.INTER_NEAREST)
    _, W2 = cv2.findTransformECC(Fg2, Fc2, (D2 @ W @ D2i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit2, m2, 3)
    W = D2i @ W2.astype(np.float64) @ D2
    W /= W[2, 2]
    cc, W1 = cv2.findTransformECC(F_gold, F_clip, W.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit1, mask, 3)
    W = W1.astype(np.float64)
    W /= W[2, 2]

    # Measure corner displacements in template px
    c_nom = np.float32([[(pl(u, v)[0] - X0) * S, (pl(u, v)[1] - Y0) * S] for u, v in [(0, 0), (0, 1), (0.5, 0), (0.5, 1)]])[None]
    c_new = cv2.perspectiveTransform(c_nom, W)[0]
    diff = c_new - c_nom[0]
    return float(cc), W, diff


def apply_H_to_row(row, H_t):
    if not isinstance(row, list):
        return row
    W_new = (H_from_row(row) @ Ai) @ H_t
    W_new /= W_new[2, 2]
    return row_from_W(W_new, row[8])


def blend_H(H_a, H_b, alpha):
    c_nom = np.float32([[(pl(u, v)[0] - X0) * S, (pl(u, v)[1] - Y0) * S] for u, v in [(0, 0), (0, 1), (0.5, 0), (0.5, 1)]])[None]
    ca = cv2.perspectiveTransform(c_nom, H_a)[0]
    cb = cv2.perspectiveTransform(c_nom, H_b)[0]
    cm = ca * (1.0 - alpha) + cb * alpha
    return cv2.getPerspectiveTransform(c_nom[0], cm.astype(np.float32)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    prefix, recs, suffix = load_recs()
    T_r1b, cov_r1b = build_median_template(recs, 2, 1, "r1b", frange=(0, 185), max_samples=60)
    print("Built gold template T_r1b:", T_r1b.shape, flush=True)

    # 1. Single-homography clips: sk1, tj, r1a, r2, jig
    SIMPLE = [
        ("sk1", 0, 0, (0, 694)),
        ("tj",  1, 0, (0, 463)),
        ("r1a", 2, 0, (0, 301)),
        ("r2",  2, 2, (0, 330)),   # clean non-timestamp portion
        ("jig", 3, 0, (0, 290)),   # clean non-timestamp portion
    ]
    new_p_map = {}
    for tag, ri, ci, frange in SIMPLE:
        T_c, cov_c = build_median_template(recs, ri, ci, tag, frange=frange)
        cc, H_t, diff = solve_template_align(T_r1b, cov_r1b, T_c, cov_c, glare_mode=False)
        print(f"{tag:5s}: cc={cc:.4f} corners(dx,dy) n0=({diff[0,0]:+.1f},{diff[0,1]:+.1f}) n1=({diff[1,0]:+.1f},{diff[1,1]:+.1f}) f12_0=({diff[2,0]:+.1f},{diff[2,1]:+.1f}) f12_1=({diff[3,0]:+.1f},{diff[3,1]:+.1f})", flush=True)
        new_p_map[(ri, ci)] = [apply_H_to_row(r, H_t) for r in recs[ri]["hdClips"][ci]["p"]]

    # 2. sk2: align 4 local windows smoothly (glare 50..290, Bar67 mid 315..445, mid-late 450..620, late 620..835)!
    sk2_wins = [
        ("sk2_glare", (50, 290),  True,  170),
        ("sk2_bar67", (315, 445), False, 380),
        ("sk2_mid",   (450, 620), False, 535),
        ("sk2_late",  (620, 835), False, 725),
    ]
    sk2_Hs = []
    c_nom = np.float32([[(pl(u, v)[0] - X0) * S, (pl(u, v)[1] - Y0) * S] for u, v in [(0, 0), (0, 1), (0.5, 0), (0.5, 1)]])
    for name, fr, gm, center in sk2_wins:
        T_c, cov_c = build_median_template(recs, 0, 1, "sk2", frange=fr, max_samples=40)
        cc, H_t, diff = solve_template_align(T_r1b, cov_r1b, T_c, cov_c, glare_mode=gm)
        if gm:
            # Keep horizontal nut/fret lock intact on glare half; apply only vertical rail alignment
            c_dy = c_nom.copy()
            c_dy[:, 1] += diff[:, 1]
            H_t = cv2.getPerspectiveTransform(c_nom, c_dy).astype(np.float64)
            diff[:, 0] = 0.0
        print(f"{name:10s}: cc={cc:.4f} corners(dx,dy) n0=({diff[0,0]:+.1f},{diff[0,1]:+.1f}) n1=({diff[1,0]:+.1f},{diff[1,1]:+.1f}) f12_0=({diff[2,0]:+.1f},{diff[2,1]:+.1f}) f12_1=({diff[3,0]:+.1f},{diff[3,1]:+.1f})", flush=True)
        sk2_Hs.append((center, H_t))

    sk2_old = recs[0]["hdClips"][1]["p"]
    sk2_new = []
    for fi, row in enumerate(sk2_old):
        if not isinstance(row, list):
            sk2_new.append(row); continue
        if fi <= sk2_Hs[0][0]:
            H_use = sk2_Hs[0][1]
        elif fi >= sk2_Hs[-1][0]:
            H_use = sk2_Hs[-1][1]
        else:
            for k in range(len(sk2_Hs) - 1):
                c0, H0 = sk2_Hs[k]
                c1, H1 = sk2_Hs[k + 1]
                if c0 <= fi <= c1:
                    a = (fi - c0) / (c1 - c0)
                    H_use = blend_H(H0, H1, a)
                    break
        sk2_new.append(apply_H_to_row(row, H_use))
    new_p_map[(0, 1)] = sk2_new

    # Render 2x zoomed frets 6..16 verification sheet across ALL 9 clips (plus sk2 Bar 63 & Bar 67!)
    rows_vis = []
    for ri, r in enumerate(recs):
        if r.get("audioOnly"): continue
        for ci, c in enumerate(r.get("hdClips", [])):
            tag = c["hand"]
            p_use = new_p_map.get((ri, ci), c["p"])
            mp4 = os.path.join(REPO, c["src"].split("?")[0])
            n = len(p_use)
            fs = [211, 378, 637] if tag == "sk2" else [int(n * 0.5)]
            cap = cv2.VideoCapture(mp4)
            for fi in fs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
                row = p_use[fi]
                H = H_from_row(row)
                nm = np.array([0.5*(row[0]+row[2]), 0.5*(row[1]+row[3])])
                fm = np.array([0.5*(row[4]+row[6]), 0.5*(row[5]+row[7])])
                dx, dy = fm[0]-nm[0], fm[1]-nm[1]
                rot = (np.pi if dx < 0 else 0.0) - np.arctan2(dy, dx)
                while rot > np.pi: rot -= 2*np.pi
                while rot < -np.pi: rot += 2*np.pi
                ow, oh = 1000, 220
                sc = (ow * 1.35) / max(40.0, np.hypot(dx, dy))
                cx, cy = nm[0] + dx * 0.92, nm[1] + dy * 0.92
                M = cv2.getRotationMatrix2D((cx, cy), -np.degrees(rot), sc)
                M[0,2] += ow*0.50 - cx; M[1,2] += oh*0.55 - cy
                out = cv2.warpAffine(fr, M, (ow, oh), flags=cv2.INTER_LINEAR)
                H_out = np.vstack([M, [0,0,1]]) @ H
                def pt(u, v):
                    p = cv2.perspectiveTransform(np.float32([[pl(u, v)]]), H_out)[0][0]
                    return (int(round(p[0])), int(round(p[1])))
                for vr in [0, 1]:
                    cv2.line(out, pt(0, vr), pt(uOf(18), vr), (0,0,0), 3, cv2.LINE_AA)
                    cv2.line(out, pt(0, vr), pt(uOf(18), vr), (60,255,110), 1, cv2.LINE_AA)
                for f in range(5, 18):
                    a, b = pt(uOf(f), 0), pt(uOf(f), 1)
                    lw = 2 if f in (7,9,12,15) else 1
                    cv2.line(out, a, b, (0,0,0), lw+2, cv2.LINE_AA)
                    cv2.line(out, a, b, (60,255,110), lw, cv2.LINE_AA)
                    if f in (7,9,12,15):
                        lp = pt(0.5*(uOf(f-1)+uOf(f)), 0)
                        cv2.putText(out, str(f), (lp[0]-8, max(18, lp[1]-12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60,255,110), 2)
                cv2.rectangle(out, (0,0), (280,26), (0,0,0), -1)
                cv2.putText(out, f"{tag} AFTER f={fi} (frets 6-16)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80,255,140), 2)
                rows_vis.append(out)
            cap.release()

    out_img = os.path.join(ART, "all9_upper_neck_2x_AFTER.jpg")
    cv2.imwrite(out_img, np.vstack(rows_vis), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("Saved", out_img, flush=True)

    if args.apply:
        for (ri, ci), p_new in new_p_map.items():
            recs[ri]["hdClips"][ci]["p"] = p_new
        open(REC_JS, "w").write(prefix + json.dumps(recs, separators=(",", ":")) + suffix)
        print("UPDATED", REC_JS, os.path.getsize(REC_JS) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
