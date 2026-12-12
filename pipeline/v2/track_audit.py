"""Compare neck tracks: (1) jitter metric = how much the rectified board changes frame-to-frame (lower = more locked),
(2) audit sheet of rectified board strips per frame for labels vs ECC, (3) B-mode side-by-side video.
usage: track_audit.py ri ci maskvid ecc_json out_prefix"""
import os

import json, sys, cv2, numpy as np
sys.path.insert(0, ".")
from ecc_track import recs, interp_row, uOf
from hand_modes import board_H, board_uv, synth_board

ri, ci, mvid, ej, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
RA, RB = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 10**9)
rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]; wN, w12 = bt.get("wNut", .067), bt.get("w12", .083)
E = json.load(open(ej))
cap = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0]); vf = cap.get(5)
mc = cv2.VideoCapture(mvid)
sx, sy = 960 / hd["w"], 540 / hd["h"]
def scale(r): return [r[j] * (sx if j % 2 == 0 else sy) for j in range(8)]
pl = lambda u, v: [u, (v - .5) * (wN + (w12 - wN) * (u / .5))]
S = 1200; X0, X1, Y0, Y1 = -0.02, float(uOf(14)), -0.05, 0.05
CW, CH = int((X1 - X0) * S), int((Y1 - Y0) * S)
A = np.array([[S, 0, -X0 * S], [0, S, -Y0 * S], [0, 0, 1]])
prev = {"lab": None, "ecc": None}; jit = {"lab": [], "ecc": []}; strips = {"lab": [], "ecc": []}
vw = cv2.VideoWriter(outp + "_B.avi", cv2.VideoWriter_fourcc(*"MJPG"), vf, (1920, 540))
k = 0
while True:
    ok, f = cap.read()
    if not ok: break
    okm, m = mc.read()
    if k < RA or k >= RB: k += 1; continue
    hand = (cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) > 127) if okm else np.zeros((540, 960), bool)
    rl = interp_row(hd["p"], hd["fps"], k / vf); re_ = E["p"][k] if k < len(E["p"]) else None
    panes = []
    for key, r in (("lab", rl), ("ecc", re_)):
        if r is None: panes.append(f.copy()); prev[key] = None; continue
        H = board_H(scale(r), wN, w12)
        Wc = H @ np.linalg.inv(A)
        rect = cv2.warpPerspective(f, Wc, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        hm = cv2.warpPerspective(cv2.dilate(hand.astype(np.uint8), np.ones((9, 9))), Wc, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev[key] is not None:
            pm = (hm == 0) & (prev[key][1] == 0)
            jit[key].append(float(np.abs(g - prev[key][0])[pm].mean()))
        prev[key] = (g, hm)
        if k % 25 == 0: strips[key].append((k, rect))
        u, v = board_uv(H, wN, w12)
        img, on = synth_board(u, v)
        base = f.astype(np.float32) / 255 * 0.25
        base[on] = img[on]
        hs = cv2.GaussianBlur(hand.astype(np.float32), (5, 5), 1.2)[..., None]
        out = base * (1 - hs) + f.astype(np.float32) / 255 * hs
        o = (out * 255).astype(np.uint8)
        cv2.putText(o, "labels (old)" if key == "lab" else "ECC tracked", (12, 30), 0, .9, (0, 255, 255), 2)
        panes.append(o)
    vw.write(np.hstack(panes)); k += 1
vw.release()
for key in jit: print(key, "jitter mean %.2f median %.2f p90 %.2f" % (np.mean(jit[key]), np.median(jit[key]), np.percentile(jit[key], 90)))
# audit sheet: rectified strips, labels left, ECC right; a vertical fret pattern should line up identically every row
rows = []
for (kk, a), (_, b) in zip(strips["lab"], strips["ecc"]):
    a = a.copy(); b = b.copy()
    for im in (a, b):
        for fr in range(1, 14):
            x = int((uOf(fr) - X0) * S); cv2.line(im, (x, 0), (x, 6), (0, 255, 255), 1); cv2.line(im, (x, CH - 7), (x, CH), (0, 255, 255), 1)
    cv2.putText(a, str(kk), (4, 14), 0, .45, (0, 255, 0), 1)
    rows.append(np.hstack([a, np.full((CH, 6, 3), 255, np.uint8), b]))
cv2.imwrite(outp + "_audit.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
