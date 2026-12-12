"""Render an HD clip frame with fret grid and pixel rulers for hand-labelling.
usage: fretview.py CLIPKEY FRAMEIDX [out.jpg] [--p n0x,n0y,n1x,n1y,f0x,f0y,f1x,f1y] [--nogrid]
"""
import os

import sys, json, subprocess, re, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLIPS = {
 "tom1": (0, 0), "tom2": (0, 1), "sk1": (1, 0), "sk2": (1, 1), "tj": (2, 0),
 "r1a": (3, 0), "r1b": (3, 1), "r2": (3, 2), "jig": (4, 0)}

def load():
    out = subprocess.check_output(["node", "-e", """
global.window={};require('%s/data/recordings.js');
console.log(JSON.stringify(window.__PRACTICE_RECORDINGS__.map(r=>(r.hdClips||[]).map(c=>({src:c.src,p:c.p,fps:c.fps,t0:c.t0})))))""" % REPO])
    return json.loads(out)

def homog(src, dst):
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))

def grid_lines(P, wNut=0.067, w12=0.083):
    pl = lambda u, v: [u, (v - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))]
    H = homog([pl(0, 0), pl(0, 1), pl(0.5, 0), pl(0.5, 1)], [P[0:2], P[2:4], P[4:6], P[6:8]])
    def ap(u, v):
        q = H @ np.array([*pl(u, v), 1.0]); return q[:2] / q[2]
    res = []
    for f in range(0, 16):
        u = 1 - 2 ** (-f / 12)
        res.append((f, ap(u, -0.05), ap(u, 1.05)))
    return res

def frame(src, idx):
    cap = cv2.VideoCapture(f"{REPO}/{src.split('?')[0]}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, im = cap.read()
    return im

def draw(im, P, scale=2, grid=True):
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if grid:
        for f, a, b in grid_lines(P):
            col = (38, 93, 232) if f == 0 else ((0, 0, 255) if f == 14 else ((71, 224, 253) if f in (3, 5, 7, 9, 12) else (255, 255, 255)))
            cv2.line(im, tuple(int(x * scale) for x in a), tuple(int(x * scale) for x in b), col, 1, cv2.LINE_AA)
            cv2.putText(im, str(f), (int(a[0] * scale) - 6, int(a[1] * scale) - 6), 0, 0.5, col, 1, cv2.LINE_AA)
    h, w = im.shape[:2]
    for x in range(0, 961, 20):
        L = 14 if x % 100 == 0 else 6
        cv2.line(im, (x * scale, 0), (x * scale, L), (0, 255, 0), 1)
        cv2.line(im, (x * scale, h - 1), (x * scale, h - 1 - L), (0, 255, 0), 1)
        if x % 100 == 0: cv2.putText(im, str(x), (x * scale + 2, 28), 0, 0.5, (0, 255, 0), 1)
    for y in range(0, 541, 20):
        L = 14 if y % 100 == 0 else 6
        cv2.line(im, (0, y * scale), (L, y * scale), (0, 255, 0), 1)
        cv2.line(im, (w - 1, y * scale), (w - 1 - L, y * scale), (0, 255, 0), 1)
        if y % 100 == 0: cv2.putText(im, str(y), (18, y * scale + 5), 0, 0.5, (0, 255, 0), 1)
    return im

if __name__ == "__main__":
    a = sys.argv[1:]
    key, idx = a[0], int(a[1])
    out = a[2] if len(a) > 2 and not a[2].startswith("--") else f"/tmp/fv_{key}_{idx}.jpg"
    data = load()
    ri, ci = CLIPS[key]
    c = data[ri][ci]
    P = c["p"][min(idx, len(c["p"]) - 1)]
    if "--p" in a: P = [float(x) for x in a[a.index("--p") + 1].split(",")]
    im = frame(c["src"], idx)
    crop = None
    if "--crop" in a: crop = [int(x) for x in a[a.index("--crop") + 1].split(",")]
    s = 2
    img = draw(im, P, s, "--nogrid" not in a)
    if crop:
        x0, y0, x1, y1 = crop; img = img[y0 * s:y1 * s, x0 * s:x1 * s]
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(out, "P=", [round(v, 1) for v in P[:8]])
