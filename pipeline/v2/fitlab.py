"""Fit board homography from hand-labelled fret lines.
labels: {fret: [[xTop,yTop],[xBot,yBot]], ...}  (fret wire meets top / bottom fretboard edge)
returns P = [nutTop, nutBot, f12Top, f12Bot] (8 floats) + residuals.
"""
import numpy as np, cv2
WN, W12 = 0.067, 0.083
def pl(u, v): return [u, (v - 0.5) * (WN + (W12 - WN) * (u / 0.5))]
def uOf(f): return 1 - 2 ** (-f / 12)

def fit(labels):
    src, dst = [], []
    for f, (t, b) in labels.items():
        u = uOf(float(f))
        src += [pl(u, 0), pl(u, 1)]; dst += [t, b]
    src = np.float32(src); dst = np.float32(dst)
    if len(src) == 4:
        H = cv2.getPerspectiveTransform(src, dst)
    else:
        H, _ = cv2.findHomography(src, dst, 0)
    ap = lambda p: (lambda q: q[:2] / q[2])(H @ np.array([*p, 1.0]))
    res = {f: [round(float(np.linalg.norm(ap(pl(uOf(float(f)), v)) - np.array(lb[v]))), 1) for v in (0, 1)] for f, lb in labels.items()}
    P = [*ap(pl(0, 0)), *ap(pl(0, 1)), *ap(pl(0.5, 0)), *ap(pl(0.5, 1))]
    return [round(float(x), 1) for x in P], res
