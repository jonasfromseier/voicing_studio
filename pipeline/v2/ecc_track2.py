"""ECC neck tracker v2.
- pass 1 builds template from labelled warps; pass 2 rebuilds template from pass-1 accepted warps (sharper).
- coarse-to-fine (1/2 then full res) on lightly blurred images.
- accept if cc>CC_MIN, drift vs label < DRIFT_MAX, jump vs previous accepted < JUMP_MAX.
- on reject: carry the last accepted correction (in corner space) onto the label, decaying toward the label.
usage: ecc_track2.py ri ci maskvid out_json [debug_prefix]
"""
import os

import json, sys, cv2, numpy as np
from ecc_track import recs, pl, uOf, interp_row, H_from_row, row_from_H

CC_MIN, DRIFT_MAX, JUMP_MAX, DECAY = 0.45, 70, 14, 0.92

def corners(Wc, A, wN, w12):  # canonical->image warp -> 8 corner coords
    return np.array(row_from_H(Wc @ A, wN, w12))

def H_from_corners(c, wN, w12):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(.5, 0, wN, w12), pl(.5, 1, wN, w12)])
    return cv2.getPerspectiveTransform(src, np.float32(c).reshape(4, 2))

def prep(g): return cv2.GaussianBlur(g.astype(np.float32), (5, 5), 1.2)

def main(ri, ci, mask_vid, out_json, dbg=None):
    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    wN, w12 = bt.get("wNut", .067), bt.get("w12", .083)
    cap = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0]); vf = cap.get(5)
    W, Hh = int(cap.get(3)), int(cap.get(4)); sx, sy = W / hd["w"], Hh / hd["h"]
    mcap = cv2.VideoCapture(mask_vid)
    frames, hands, H0s = [], [], []
    k = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        okm, m = mcap.read()
        hm = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) > 127 if okm else np.zeros(f.shape[:2], bool)
        row = interp_row(hd["p"], hd["fps"], k / vf)
        frames.append(prep(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))); hands.append(hm)
        H0s.append(None if row is None or row[8] < 0.35 else H_from_row(row, wN, w12, sx, sy)); k += 1
    n = len(frames)
    X0, X1, Y0, Y1, S = -0.03, float(uOf(15.5)), -0.066, 0.066, 1500.0
    CW, CH = int((X1 - X0) * S), int((Y1 - Y0) * S)
    A = np.array([[S, 0, -X0 * S], [0, S, -Y0 * S], [0, 0, 1]], np.float64); Ai = np.linalg.inv(A)
    yy, xx = np.mgrid[0:CH, 0:CW]; Xc = xx / S + X0; Yc = yy / S + Y0
    halfw = 0.5 * (wN + (w12 - wN) * (Xc / .5))
    tmask = ((np.abs(Yc) < halfw * 1.12) & (Xc > -0.02) & (Xc < uOf(15))).astype(np.uint8)
    D = np.diag([.5, .5, 1.0]); Di = np.linalg.inv(D)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    hd9 = [cv2.dilate(h.astype(np.uint8), np.ones((9, 9), np.uint8)) for h in hands]

    def template(warps):
        stack = []
        idx = [i for i in range(n) if warps[i] is not None]
        for i in idx[::max(1, len(idx) // 120)]:
            r = cv2.warpPerspective(frames[i], warps[i], (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            hm = cv2.warpPerspective(hd9[i], warps[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            r[hm > 0] = np.nan; stack.append(r)
        T = np.nanmedian(np.stack(stack), 0)
        return np.where(np.isnan(T), np.nanmean(T), T).astype(np.float32)

    def ecc(T, Th, img, imgh, mask, maskh, init):
        Wc = (init / init[2, 2]).astype(np.float32)
        try:  # coarse
            _, Wh = cv2.findTransformECC(Th, imgh, (D @ Wc @ Di).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, maskh, 3)
            Wc = (Di @ Wh @ D).astype(np.float32)
        except cv2.error: pass
        try:
            cc, Wr = cv2.findTransformECC(T, img, Wc, cv2.MOTION_HOMOGRAPHY, crit, mask, 3)
            return float(cc), Wr.astype(np.float64)
        except cv2.error:
            return -1.0, None

    # on-screen probe points (canonical px): nut and 7th fret on both rails + mid board at fret 3
    probe = np.float32([[(x - X0) * S, (y - Y0) * S] for x, y in
                        [pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(uOf(7), 0, wN, w12), pl(uOf(7), 1, wN, w12), pl(uOf(3), .5, wN, w12)]])[None]
    def pts(Wc): return cv2.perspectiveTransform(probe, Wc)[0]
    def dist(Wa, Wb): return float(np.abs(pts(Wa) - pts(Wb)).max())

    def track(T):
        Th = cv2.resize(T, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
        out, acc, ccs, diag = [None] * n, [False] * n, [0.0] * n, []
        prev = None; corr = np.zeros(8); lastA = None; lastAi = -99
        for i in range(n):
            if H0s[i] is None: prev = None; corr[:] = 0; lastA = None; continue
            W0 = H0s[i] @ Ai; c0 = corners(W0, A, wN, w12)
            carried = H_from_corners(c0 + corr, wN, w12) @ Ai
            inits = [prev if prev is not None else carried]
            img = frames[i]
            imgh = cv2.resize(img, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA)
            best = (-2, None, -1, -1)
            for attempt in range(4):
                if attempt == 1: inits = [lastA] if lastA is not None else []
                if attempt == 2: inits = [carried]
                if attempt == 3: inits = [W0]
                for init in inits:
                    bm = cv2.warpPerspective(tmask, init, (W, Hh), flags=cv2.INTER_NEAREST)
                    mask = ((bm > 0) & (hd9[i] == 0)).astype(np.uint8)
                    maskh = cv2.resize(mask, (W // 2, Hh // 2), interpolation=cv2.INTER_NEAREST)
                    cc, Wr = ecc(T, Th, img, imgh, mask, maskh, init)
                    if Wr is None or cc <= CC_MIN: continue
                    drift = dist(Wr, W0)
                    jump = dist(Wr, lastA) if lastA is not None else 0.0
                    allow = JUMP_MAX * min(4, max(1, i - lastAi))
                    if drift < DRIFT_MAX and jump < allow and cc > best[0]: best = (cc, Wr, drift, jump)
                if best[1] is not None: break
            cc, Wr, drift, jump = best
            diag.append((i, round(float(cc), 3), round(drift, 1), round(jump, 1)))
            if Wr is not None:
                corr = corners(Wr, A, wN, w12) - c0; out[i] = Wr; acc[i] = True; ccs[i] = cc; lastA = Wr; lastAi = i
            else:
                corr *= DECAY; out[i] = carried
            prev = out[i]
        return out, acc, ccs, diag

    T1 = template([None if h is None else h @ Ai for h in H0s])
    o1, a1, _, _ = track(T1)
    print("pass1 accepted", sum(a1), "/", n)
    T2 = template([o1[i] if a1[i] else None for i in range(n)])
    if dbg: cv2.imwrite(dbg + "_T1.png", T1.astype(np.uint8)); cv2.imwrite(dbg + "_T2.png", T2.astype(np.uint8))
    o2, a2, cc2, diag = track(T2)
    print("pass2 accepted", sum(a2), "/", n)
    # fill rejected runs by linear interpolation of corner tracks between accepted neighbours (better than decay)
    C = [None if o is None else corners(o, A, wN, w12) for o in o2]
    i = 0
    while i < n:
        if C[i] is not None and not a2[i]:
            j = i
            while j < n and C[j] is not None and not a2[j]: j += 1
            L = i - 1 if i > 0 and C[i - 1] is not None and a2[i - 1] else None
            R = j if j < n and C[j] is not None and a2[j] else None
            for t in range(i, j):
                c0 = corners(H0s[t] @ Ai, A, wN, w12)
                if L is not None and R is not None:
                    a = (t - L) / (R - L)
                    cL = C[L] - corners(H0s[L] @ Ai, A, wN, w12); cR = C[R] - corners(H0s[R] @ Ai, A, wN, w12)
                    C[t] = c0 + cL * (1 - a) + cR * a
            i = j
        else: i += 1
    rows = []
    for i in range(n):
        rows.append(None if C[i] is None else (C[i] / np.tile([sx, sy], 4)))
    sm = []
    for i in range(n):
        if rows[i] is None: sm.append(None); continue
        acc_ = rows[i] * 2; ws = 2
        for j in (i - 1, i + 1):
            if 0 <= j < n and rows[j] is not None: acc_ = acc_ + rows[j]; ws += 1
        sm.append([round(float(x), 2) for x in acc_ / ws] + [round(max(0.5, cc2[i]) if a2[i] else 0.5, 3)])
    json.dump({"fps": vf, "p": sm, "acc": [int(x) for x in a2], "diag": diag}, open(out_json, "w"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
