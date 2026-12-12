"""Per-frame (native fps) homography refinement of the fretboard using ECC against a median clean-neck template,
with the SAM2 hand mask excluded. Initial guess = interpolated hand-labelled hdClip.p.
Writes a JSON list of per-video-frame rows [x0,y0,...,x3,y3,conf] in hdClip.w/h coords.
"""
import os

import json, re, sys, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
recs = json.loads(re.search(r"=\s*(\[.*\]);?\s*$", open(__import__("os").environ.get("RECS_JS", "/tmp/recordings_labels.js")).read(), re.S).group(1))

CC_MIN = 0.55
DRIFT_MAX = 25

def pl(u, v, wN, w12): return [u, (v - .5) * (wN + (w12 - wN) * (u / .5))]
def uOf(f): return 1 - 2 ** (-f / 12)

def interp_row(p, fps, t):
    x = np.clip(t * fps, 0, len(p) - 1); i0 = int(x); i1 = min(len(p) - 1, i0 + 1); a = x - i0
    r0, r1 = p[i0], p[i1]
    if not isinstance(r0, list) and not isinstance(r1, list): return None
    r0 = r0 if isinstance(r0, list) else r1; r1 = r1 if isinstance(r1, list) else r0
    return [r0[j] * (1 - a) + r1[j] * a for j in range(9)]

def H_from_row(row, wN, w12, sx=1.0, sy=1.0):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(.5, 0, wN, w12), pl(.5, 1, wN, w12)])
    dst = np.float32(row[:8]).reshape(4, 2) * [sx, sy]
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))

def row_from_H(H, wN, w12, sx=1.0, sy=1.0):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(.5, 0, wN, w12), pl(.5, 1, wN, w12)])[None]
    d = cv2.perspectiveTransform(src, H)[0] / [sx, sy]
    return d.reshape(-1).tolist()

def main(ri, ci, mask_vid, out_json, debug_prefix=None):
    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    wN, w12 = bt.get("wNut", .067), bt.get("w12", .083)
    cap = cv2.VideoCapture(REPO + "/" + hd["src"].split("?")[0]); vf = cap.get(5)
    W, Hh = int(cap.get(3)), int(cap.get(4)); sx, sy = W / hd["w"], Hh / hd["h"]
    mcap = cv2.VideoCapture(mask_vid) if mask_vid else None
    frames, hands, H0s = [], [], []
    k = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        hm = None
        if mcap is not None:
            okm, m = mcap.read()
            if okm: hm = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) > 127
        if hm is None: hm = np.zeros(f.shape[:2], bool)
        row = interp_row(hd["p"], hd["fps"], k / vf)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); hands.append(hm)
        H0s.append(None if row is None or row[8] < 0.35 else H_from_row(row, wN, w12, sx, sy)); k += 1
    n = len(frames)
    # canonical plane image: X in [-0.03, uOf(15.5)], Y in [-0.065, 0.065]
    X0, X1, Y0, Y1, S = -0.03, float(uOf(15.5)), -0.066, 0.066, 1500.0
    CW, CH = int((X1 - X0) * S), int((Y1 - Y0) * S)
    A = np.array([[S, 0, -X0 * S], [0, S, -Y0 * S], [0, 0, 1]], np.float64)  # plane -> canonical px
    Ai = np.linalg.inv(A)
    # template = median of rectified, hand-masked frames
    stack = []
    for i in range(0, n, max(1, n // 80)):
        if H0s[i] is None: continue
        Wm = H0s[i] @ Ai  # canonical -> image
        r = cv2.warpPerspective(frames[i], Wm, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)
        hm = cv2.warpPerspective(hands[i].astype(np.uint8), Wm, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        r[hm > 0] = np.nan; stack.append(r)
    T = np.nanmedian(np.stack(stack), 0)
    T = np.where(np.isnan(T), np.nanmean(T), T).astype(np.float32)
    if debug_prefix: cv2.imwrite(debug_prefix + "_template.png", T.astype(np.uint8))
    # board-area mask in canonical coords (board + binding + a little margin)
    yy, xx = np.mgrid[0:CH, 0:CW]
    Xc = xx / S + X0; Yc = yy / S + Y0
    halfw = 0.5 * (wN + (w12 - wN) * (Xc / .5))
    tmask = ((np.abs(Yc) < halfw * 1.12) & (Xc > -0.02) & (Xc < uOf(15))).astype(np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    out = []; prevW = None; nfail = 0; diag = []
    for i in range(n):
        if H0s[i] is None:
            out.append(None); prevW = None; continue
        W0 = H0s[i] @ Ai
        init = prevW if prevW is not None else W0
        # input mask: inverse-warped template mask minus (dilated) hand
        bm = cv2.warpPerspective(tmask, init, (W, Hh), flags=cv2.INTER_NEAREST)
        hm = cv2.dilate(hands[i].astype(np.uint8), np.ones((9, 9), np.uint8))
        imask = ((bm > 0) & (hm == 0)).astype(np.uint8)
        Wcur = (init / init[2, 2]).astype(np.float32)
        try:
            cc, Wr = cv2.findTransformECC(T, frames[i].astype(np.float32), Wcur, cv2.MOTION_HOMOGRAPHY, crit, imask, 5)
        except cv2.error:
            cc, Wr = -1, None
        drift = -1
        ok = Wr is not None and cc > CC_MIN
        if ok:
            # sanity: corners must stay within 25 px of the labelled guess
            c0 = np.array(row_from_H(W0 @ A, wN, w12)); c1 = np.array(row_from_H(Wr.astype(np.float64) @ A, wN, w12))
            drift = float(np.max(np.abs(c0 - c1)))
            ok = drift < DRIFT_MAX
        diag.append((i, round(float(cc), 3), round(drift, 1)))
        if not ok:
            nfail += 1; Wr = W0.astype(np.float32); cc = 0.0
        prevW = Wr.astype(np.float64)
        out.append((Wr.astype(np.float64) @ A, float(cc)))
    # light temporal smoothing of corner tracks (3-tap) to kill residual sub-px jitter
    rows = []
    for i, o in enumerate(out):
        rows.append(None if o is None else row_from_H(o[0], wN, w12, sx, sy) + [round(max(0.4, o[1]) if o[1] > 0 else 0.6, 3)])
    sm = []
    for i in range(n):
        if rows[i] is None: sm.append(None); continue
        acc = np.array(rows[i][:8]) * 2; wsum = 2
        for j in (i - 1, i + 1):
            if 0 <= j < n and rows[j] is not None: acc += np.array(rows[j][:8]); wsum += 1
        sm.append([round(x, 2) for x in (acc / wsum)] + [rows[i][8]])
    json.dump({"fps": vf, "p": sm, "fails": nfail, "diag": diag}, open(out_json, "w"))
    print(f"{hd['src']}: {n} frames @ {vf}fps, ECC fails {nfail}")

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if sys.argv[3] != "-" else None, sys.argv[4],
         sys.argv[5] if len(sys.argv) > 5 else None)
