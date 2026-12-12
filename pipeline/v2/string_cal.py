"""Calibrate string positions (v across board, 0..1 between rails) from rectified FlashVSR frames."""
import os

import json, re, sys, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
raw = open(f"{REPO}/data/recordings.js").read()
recs = json.loads(re.search(r"window\.__PRACTICE_RECORDINGS__\s*=\s*(\[.*\]);?\s*$", raw, re.S).group(1))

def pl(u, v, wNut, w12):
    return [u, (v - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))]

def uOf(f): return 1 - 2 ** (-f / 12)

def rectify(frame, row, bt, hd, V0=-0.15, V1=1.15, W=700, H=160, f0=0.3, f1=11.7):
    wNut, w12 = bt.get("wNut", 0.067), bt.get("w12", 0.083)
    P = np.array(row[:8], np.float32).reshape(4, 2) * np.array([frame.shape[1] / hd["w"], frame.shape[0] / hd["h"]])
    src = np.array([pl(0, 0, wNut, w12), pl(0, 1, wNut, w12), pl(.5, 0, wNut, w12), pl(.5, 1, wNut, w12)], np.float32)
    Hm = cv2.getPerspectiveTransform(src, P.astype(np.float32))
    xs, ys = np.meshgrid(np.linspace(0, 1, W), np.linspace(V0, V1, H))
    # x axis: fret number linear (f0..f1) -> u
    fr = f0 + xs * (f1 - f0); u = 1 - 2 ** (-fr / 12)
    pv = (ys - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))
    pts = np.stack([u, pv, np.ones_like(u)], -1) @ Hm.T
    mx = (pts[..., 0] / pts[..., 2]).astype(np.float32); my = (pts[..., 1] / pts[..., 2]).astype(np.float32)
    return cv2.remap(frame, mx, my, cv2.INTER_CUBIC), (V0, V1)

def main(ri, ci, step=6):
    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    src = REPO + "/" + hd["src"].split("?")[0]
    cap = cv2.VideoCapture(src); vfps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(7))
    profs = []; samples = []
    for k in range(0, len(hd["p"]), step):
        row = hd["p"][k]
        if not isinstance(row, list) or row[8] < 0.5: continue
        cap.set(1, int(round(k / hd["fps"] * vfps))); ok, f = cap.read()
        if not ok: continue
        r, (V0, V1) = rectify(f, row, bt, hd)
        g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 3)
        profs.append(np.median(hp, axis=1))
        if len(samples) < 6: samples.append(r)
    p = np.mean(profs, 0)
    H = len(p); vs = np.linspace(V0, V1, H)
    pk = [i for i in range(2, H - 2) if p[i] == p[i-2:i+3].max() and p[i] > 0]
    pk = sorted(pk, key=lambda i: -p[i])[:10]
    print(rec["id"], ci, "peaks v:", sorted([(round(vs[i], 3), round(float(p[i]), 2)) for i in pk]))
    sheet = np.vstack(samples)
    cv2.imwrite(f"/tmp/strcal_{ri}_{ci}.png", sheet)
    return vs, p

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
