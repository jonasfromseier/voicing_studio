"""Per-frame 'readability' score for every HD close-up clip -> hdClips[i].q (0-99 at qfps)."""
import os

import json, re, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = f"{REPO}/data/recordings.js"
raw = open(P).read()
m = re.search(r"^(.*?window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$", raw, re.S)
recs = json.loads(m.group(2))

def uOf(f): return 1 - 2 ** (-f / 12)

def board_poly(row, wNut, w12, V0=-0.7, V1=1.25, f0=-0.5, f1=14.5):
    pl = lambda u, v: [u, (v - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))]
    src = np.array([pl(0, 0), pl(0, 1), pl(.5, 0), pl(.5, 1)], np.float32)
    dst = np.array(row[:8], np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(src, dst)
    pts = []
    for f in np.linspace(f0, f1, 12): pts.append(pl(uOf(f), V0))
    for f in np.linspace(f1, f0, 12): pts.append(pl(uOf(f), V1))
    pts = np.array(pts, np.float32)[None]
    return cv2.perspectiveTransform(pts, H)[0]

def sample_row(p, fps, t):
    k = int(round(t * fps)); k = max(0, min(len(p) - 1, k))
    for d in range(0, 8):
        for kk in (k - d, k + d):
            if 0 <= kk < len(p) and isinstance(p[kk], list): return p[kk]
    return None

out = {}
for rec in recs:
    bt = rec.get("boardTracks") or {}
    for hd in rec.get("hdClips") or []:
        src = REPO + "/" + hd["src"].split("?")[0]
        cap = cv2.VideoCapture(src); vfps = cap.get(cv2.CAP_PROP_FPS)
        sx = cap.get(3) / hd["w"]; sy = cap.get(4) / hd["h"]
        scores = []; k = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            row = sample_row(hd["p"], hd["fps"], k / vfps); k += 1
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            mask = np.zeros(g.shape, np.uint8)
            if row is not None and row[8] >= 0.35:
                poly = board_poly(row, bt.get("wNut", 0.067), bt.get("w12", 0.083)) * [sx, sy]
                cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
            else:
                mask[:] = 1
            gs = cv2.GaussianBlur(g, (0, 0), 0.8).astype(np.float32)
            lap = cv2.Laplacian(gs, cv2.CV_32F, ksize=3)
            mm = mask.astype(bool)
            sharp = float(np.mean(np.abs(lap[mm])))
            blown = float(np.mean(g[mm] >= 245))
            scores.append(sharp * (1.0 - min(0.9, 4.0 * blown)))
        s = np.array(scores)
        lo, hi = np.percentile(s, 2), np.percentile(s, 98)
        q = np.clip((s - lo) / max(1e-6, hi - lo) * 99, 0, 99).round().astype(int).tolist()
        hd["q"] = q; hd["qfps"] = round(vfps, 3)
        print(hd["src"], len(q), "fps", vfps, "mean", int(np.mean(q)))

open(P, "w").write(m.group(1) + json.dumps(recs, separators=(",", ":"), ensure_ascii=False) + m.group(3))
