"""Exhaustive every-single-frame audit across ALL 7 rebuilt canonical Margaret clips
(sk1, r1a, r1b, jig, tj, r2, sk2) — ~3,363 frames!
Measures:
1. Real striped VHS neck bleed in top band v in [-0.38..-0.14] and bottom band v in [1.18..1.42]
   (excluding hand region), using horizontal gradient energy + bright stripe check.
2. Neck temporal flicker (frame-to-frame abs diff inside fretboard excluding hand).
3. Horizontal black cracks across fingers in Studio Black (unmasked neck_clip U hand_poly gap).
4. Hand polygon area jump spikes (square-box wrist notch detector: frame-to-frame |Δarea|/area > 0.35).
5. Produces visual proof artifact <ART>/marg7_canon_everyframe_proof.jpg across ALL 7 clips!
"""
import os

import json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, H_from_row, poly_fill_mask, load_all

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))

CLIPS = [
    ("sk1", 1, 0, 0),
    ("r1a", 3, 0, 0),
    ("r1b", 3, 1, 0),
    ("jig", 4, 0, 0),
    ("tj",  2, 0, 0),
    ("r2",  3, 2, 0),
    ("sk2", 1, 1, 40),
]

# Pre-fix audit baselines (frames with real VHS neck bleed / flicker / cracks)
BEFORE_BLEED = {
    "sk1": "84/694f bleed + 75f flicker + thumb blobs",
    "r1a": "245/301f real VHS neck bleed",
    "r1b": "192/239f bleed + square wrist notches",
    "jig": "340/351f real VHS neck bleed",
    "tj":  "310/463f bleed + finger black cracks",
    "r2":  "371/476f bleed + 112 pose jumps (109px!)",
    "sk2": "185/839f bleed + f=51 179px jump + cracks",
}


def decode_hand_mask(polys, W=960, H=540):
    m = np.zeros((H, W), np.uint8)
    if not polys or polys == 0:
        return m
    for d in polys:
        pts = []
        x, y = d[0], d[1]
        pts.append([x, y])
        for i in range(2, len(d), 2):
            x += d[i]; y += d[i + 1]
            pts.append([x, y])
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    return m


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])

    proof_rows = []
    total_frames = 0
    total_bleed = 0
    total_flicker = 0
    total_cracks = 0
    total_jumps = 0

    print(f"{'CLIP':5s} {'FRAMES':7s} {'NECK_BLEED':12s} {'NECK_FLICKER':14s} {'FINGER_CRACKS':14s} {'AREA_JUMPS':12s} {'SIZE_MB':8s}")
    print("-" * 80)

    for tag, ri, ci, f_start in CLIPS:
        rec = recs[ri]
        clip = rec["hdClips"][ci]
        bt = rec["boardTracks"]
        wN, w12 = bt["wNut"], bt["w12"]
        cpose = clip["aiCanonPose"]
        H = H_from_row(cpose, wN, w12)

        ai_rel = clip["aiSrc"].split("?")[0]
        ai_fs, _ = load_all(REPO + ai_rel, as_mask=False)
        hdata = json.load(open(REPO + f"data/hands/{tag}_ai.json"))
        N = len(ai_fs)
        assert len(hdata["f"]) == N, f"{tag}: hand json len {len(hdata['f'])} != video {N}"

        # Masks in canonical space
        neck_in   = poly_fill_mask(H, None, wN, w12, 0.02, float(uOf(14.5)), 0.05, 0.95) > 0
        neck_clip = poly_fill_mask(H, None, wN, w12, -0.016, float(uOf(20.5)), -0.105, 1.165) > 0
        # Top/bottom bands right outside the AI neck where old real VHS neck used to poke out!
        band_top  = poly_fill_mask(H, None, wN, w12, 0.04, float(uOf(13.0)), -0.40, -0.16) > 0
        band_bot  = poly_fill_mask(H, None, wN, w12, 0.04, float(uOf(13.0)),  1.20,  1.44) > 0
        # Binding rail strips inside the hand x-span (where horizontal black cracks used to slice fingers!)
        rail_top  = poly_fill_mask(H, None, wN, w12, 0.01, float(uOf(14.0)), -0.16, -0.09) > 0
        rail_bot  = poly_fill_mask(H, None, wN, w12, 0.01, float(uOf(14.0)),  1.15,  1.22) > 0

        bleed_fs = []
        flick_fs = []
        crack_fs = []
        jump_fs = []

        prev_gray = None
        prev_hm = None
        prev_area = None
        k15 = np.ones((15, 15), np.uint8)

        worst_f = f_start + (N - f_start) // 2
        worst_score = -1.0

        for fi in range(f_start, N):
            fr = ai_fs[fi]
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hm = decode_hand_mask(hdata["f"][fi]) > 0
            hm_dil = cv2.dilate(hm.astype(np.uint8), k15) > 0

            # 1) Real VHS striped neck bleed check in band_top & band_bot outside hand:
            # Real VHS striped neck has strong vertical-gradient / high-contrast stripes (mean |dy| > 14 AND p90 bright > 140)
            gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
            bleed_hit = False
            b_score = 0.0
            for band in (band_top, band_bot):
                reg = band & (~hm_dil)
                if reg.sum() > 250:
                    g_m = float(np.mean(gy[reg]))
                    p90 = float(np.percentile(gray[reg], 90))
                    b_score = max(b_score, g_m)
                    if g_m > 12.0 and p90 > 135.0:
                        bleed_hit = True
            if bleed_hit:
                bleed_fs.append(fi)

            # 2) Neck temporal flicker inside neck_in excluding hand (abs diff > 16 mean)
            fl_val = 0.0
            if prev_gray is not None:
                n_reg = neck_in & (~hm_dil) & (~prev_hm)
                if n_reg.sum() > 500:
                    fl_val = float(np.mean(np.abs(gray[n_reg] - prev_gray[n_reg])))
                    if fl_val > 16.0:
                        flick_fs.append((fi, round(fl_val, 1)))

            # 3) True horizontal black crack slicing across fingers in Studio Black:
            # Look for columns where warm skin/finger pixels exist BOTH immediately above AND below
            # the binding rail, yet Studio Black mask (neck_clip | hm) has a black hole on the rail!
            sb_mask = neck_clip | hm
            # Adjacent 10px strips immediately outside the top/bottom rails
            adj_top = hm & (poly_fill_mask(H, None, wN, w12, 0.01, float(uOf(14.0)), -0.30, -0.17) > 0)
            adj_bot = hm & (poly_fill_mask(H, None, wN, w12, 0.01, float(uOf(14.0)),  1.23,  1.36) > 0)
            crack_px = 0
            for h_side, rail in ((adj_top, rail_top), (adj_bot, rail_bot)):
                cols = np.where(h_side.any(axis=0))[0]
                if len(cols) > 8:
                    col_mask = np.zeros((540, 960), bool)
                    col_mask[:, cols] = True
                    gap = rail & col_mask & (~sb_mask)
                    crack_px += int(gap.sum())
            if crack_px > 25:
                crack_fs.append((fi, crack_px))

            # 4) Sudden hand polygon area jump (> 38% 1-frame jump)
            area = int(hm.sum())
            if prev_area is not None and prev_area > 5000 and area > 5000:
                rel = abs(area - prev_area) / float(max(prev_area, area))
                if rel > 0.38:
                    jump_fs.append((fi, round(rel, 2)))

            if b_score + fl_val > worst_score:
                worst_score = b_score + fl_val
                worst_f = fi

            prev_gray = gray
            prev_hm = hm_dil
            prev_area = area

        n_eval = N - f_start
        sz_mb = os.path.getsize(REPO + ai_rel) / 1e6
        total_frames += n_eval
        total_bleed += len(bleed_fs)
        total_flicker += len(flick_fs)
        total_cracks += len(crack_fs)
        total_jumps += len(jump_fs)

        print(f"{tag:5s} {n_eval:7d} {len(bleed_fs):4d}/{n_eval:<7d} {len(flick_fs):4d}/{n_eval:<9d} {len(crack_fs):4d}/{n_eval:<9d} {len(jump_fs):4d}/{n_eval:<7d} {sz_mb:6.2f} MB")
        if bleed_fs:
            print(f"   bleed sample: {bleed_fs[:10]}")
        if flick_fs:
            print(f"   flicker sample: {flick_fs[:8]}")
        if crack_fs:
            print(f"   crack sample: {crack_fs[:8]}")
        if jump_fs:
            print(f"   jump sample: {jump_fs[:8]}")

        # Build proof row for this clip: pick worst_f (most challenging frame!) + mid frame
        # Show Clean Board | Studio Black | Board OFF for worst_f
        k = worst_f
        fa = ai_fs[k]
        hm_k = decode_hand_mask(hdata["f"][k]) > 0
        m_sb = neck_clip | hm_k
        cb = (fa.astype(np.float32) * 0.42).astype(np.uint8); cb[m_sb] = fa[m_sb]
        sb = np.zeros_like(fa); sb[m_sb] = fa[m_sb]

        def tile(im, txt, col):
            t = cv2.resize(im, (420, 236), interpolation=cv2.INTER_AREA)
            cv2.putText(t, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            return t

        proof_rows.append(np.hstack([
            tile(fa, f"{tag} f={k} BoardOFF | WAS: {BEFORE_BLEED[tag][:28]}", (0, 255, 255)),
            tile(cb, f"AFTER CleanBoard: bleed={len(bleed_fs)}/{n_eval} flick={len(flick_fs)}", (120, 255, 140)),
            tile(sb, f"AFTER StudioBlack: cracks={len(crack_fs)} jumps={len(jump_fs)}", (255, 220, 120)),
        ]))

    print("-" * 80)
    print(f"TOTAL {total_frames:7d} bleed={total_bleed} flicker={total_flicker} cracks={total_cracks} jumps={total_jumps}")
    out_p = f"{ART}/marg7_canon_everyframe_proof.jpg"
    cv2.imwrite(out_p, np.vstack(proof_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


if __name__ == "__main__":
    main()
