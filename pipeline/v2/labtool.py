"""Labelling CLI.
  python3 labtool.py fit CLIP IDX            -> fits labels/CLIP.json entry IDX, prints P + per-point residuals (px), writes /tmp/fit_CLIP_IDX.jpg overlay (2x scale, grid 0..15)
  python3 labtool.py check CLIP              -> fits every labelled keyframe, prints table, writes interpolated overlay sheet /tmp/check_CLIP.jpg at the midpoints between keyframes
labels/CLIP.json format: {"IDX": {"0": [[xTop,yTop],[xBot,yBot]], "3": [[..],[..]], "14": [[..],[..]]}, ...}
coordinates are in the 960x540 HD frame. Top = where the fret wire meets the upper fretboard edge (thickest/low strings side as seen in image top), Bot = lower fretboard edge.
"""
import os

import sys, json, cv2, numpy as np
import fretview as F, fitlab
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels")
def labs(key): return {int(k): {int(f): v for f, v in d.items()} for k, d in json.load(open(f"{D}/{key}.json")).items()}
def interp(key, n):
    L = labs(key); ks = sorted(L); Ps = {k: fitlab.fit(L[k])[0] for k in ks}
    out = []
    for i in range(n):
        if i <= ks[0]: out.append(Ps[ks[0]]); continue
        if i >= ks[-1]: out.append(Ps[ks[-1]]); continue
        j = max(k for k in ks if k <= i); k2 = min(k for k in ks if k > i) if i not in Ps else j
        if k2 == j: out.append(Ps[j]); continue
        a = (i - j) / (k2 - j); out.append([round(Ps[j][m] * (1 - a) + Ps[k2][m] * a, 1) for m in range(8)])
    return out
if __name__ == "__main__":
    cmd, key = sys.argv[1], sys.argv[2]
    d = F.load(); ri, ci = F.CLIPS[key]; c = d[ri][ci]
    if cmd == "fit":
        idx = int(sys.argv[3]); L = labs(key)[idx]; P, r = fitlab.fit(L)
        print("P", P); print("residuals px", r)
        im = F.draw(F.frame(c["src"], idx), P, 2, True); cv2.imwrite(f"/tmp/fit_{key}_{idx}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f"/tmp/fit_{key}_{idx}.jpg")
    elif cmd == "check":
        L = labs(key); ks = sorted(L); n = len(c["p"])
        for k in ks:
            P, r = fitlab.fit(L[k]); print(k, P, "maxres", max(max(v) for v in r.values()))
        Pi = interp(key, n)
        mids = [(ks[m] + ks[m + 1]) // 2 for m in range(len(ks) - 1)][:12]
        tiles = []
        for i in mids:
            t = F.draw(F.frame(c["src"], i), Pi[i], 1, True); cv2.putText(t, f"#{i}", (40, 60), 0, 1.2, (0, 255, 255), 2); tiles.append(t)
        while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"/tmp/check_{key}.jpg", np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f"/tmp/check_{key}.jpg")
