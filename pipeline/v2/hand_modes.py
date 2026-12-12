"""Hand highlight modes A/B/C/D on Skinner W1 using a SAM2 hand mask + synthetic clean fretboard."""
import os

import json, re, sys, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
recs = json.loads(re.search(r"=\s*(\[.*\]);?\s*$", open(REPO + "/data/recordings.js").read(), re.S).group(1))
uOf = lambda f: 1 - 2 ** (-np.asarray(f, float) / 12)

def board_H(row, wN, w12):
    pl = lambda u, v: [u, (v - .5) * (wN + (w12 - wN) * (u / .5))]
    return cv2.getPerspectiveTransform(np.float32([pl(0, 0), pl(0, 1), pl(.5, 0), pl(.5, 1)]),
                                       np.float32(row[:8]).reshape(4, 2))

def board_uv(H, wN, w12, W=960, Hh=540):
    Hi = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(W) + .5, np.arange(Hh) + .5)
    p = np.stack([xs, ys, np.ones_like(xs)], -1) @ Hi.T
    X, Y = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    u = X; v = Y / (wN + (w12 - wN) * (u / .5)) + .5
    return u, v

def synth_board(u, v, inlays=(3, 5, 7, 9, 12, 15)):
    """Clean idealized fretboard, RGB float 0..1, plus board mask."""
    H, W = u.shape
    img = np.zeros((H, W, 3), np.float32)
    on = (u > -0.012) & (u < uOf(15.3)) & (v > -0.035) & (v < 1.035)
    wood = np.array([0.10, 0.13, 0.17])  # BGR dark rosewood
    grain = 0.015 * np.sin(v * 140 + np.sin(u * 60) * 2)
    img[on] = wood + grain[on, None]
    # binding
    bind = on & ((v < 0.0) | (v > 1.0))
    img[bind] = [0.78, 0.86, 0.90]
    # frets (width ~ constant in u-space fraction of fret spacing)
    fpos = -12 * np.log2(np.clip(1 - u, 1e-6, None))  # continuous fret number
    nearest = np.round(fpos)
    du = np.abs(u - uOf(nearest))
    fw = 0.0016 + 0.0009 * (1 - u)
    fret = on & (du < fw) & (nearest >= 1) & (nearest <= 15) & (v >= -0.0) & (v <= 1.0)
    img[fret] = [0.80, 0.80, 0.78]
    nut = on & (u > -0.012) & (u < 0.0025) & (v >= -0.035) & (v <= 1.035)
    img[nut] = [0.86, 0.93, 0.96]
    # inlays: blocks centered in fret spaces
    for n in inlays:
        uc = 0.5 * (uOf(n - 1) + uOf(n)); half = 0.18 * (uOf(n) - uOf(n - 1))
        if n == 12:
            for vc in (0.30, 0.70):
                m = on & (np.abs(u - uc) < half * 0.6) & (np.abs(v - vc) < 0.07)
                img[m] = [0.72, 0.80, 0.84]
        else:
            m = on & (np.abs(u - uc) < half * 0.6) & (np.abs(v - 0.5) < 0.07)
            img[m] = [0.72, 0.80, 0.84]
    # strings (bass on v=0)
    for s in range(6):
        ins = 0.092 + (0.076 - 0.092) * np.clip(u / .5, 0, 1)
        vs = ins + s / 5 * (1 - 2 * ins)
        # thickness in v units, scale-aware via local derivative
        th = (0.010 if s < 3 else 0.007) - s * 0.0006
        m = (u > 0.0) & (u < uOf(15.3)) & (np.abs(v - vs) < th)
        img[m] = [0.62, 0.70, 0.78] if s < 3 else [0.80, 0.84, 0.88]
    return img, on

def soft(mask, r=1.2):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), r)

def modes(frame, hand, H, wN, w12):
    f = frame.astype(np.float32) / 255
    a = soft(hand)[..., None]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255
    dim = np.repeat(gray, 3, -1) * 0.28
    out = {}
    out["A Spotlight"] = f * a + dim * (1 - a)
    u, v = board_uv(H, wN, w12)
    syn, on = synth_board(u, v)
    ona = soft(on, 0.8)[..., None]
    bgB = syn * ona + dim * (1 - ona)
    out["B Clean board + hand"] = f * a + bgB * (1 - a)
    # C: neon outline (and faint see-through) over clean board
    m8 = (hand > 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(m8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    glow = cv2.GaussianBlur(edge, (0, 0), 3.0) * 2.5
    neon = np.array([1.0, 0.95, 0.2])  # BGR cyan-ish
    C = bgB * (1 - 0.25 * a) + f * 0.25 * a
    C = C + glow[..., None] * neon * 0.6
    C = C * (1 - edge[..., None]) + edge[..., None] * np.array([1.0, 1.0, 0.6])
    out["C Neon outline"] = C
    # D: false colour on hand luminance (stretched within the hand)
    L = gray[..., 0]
    hv = L[hand > 0.5]
    if hv.size > 50:
        lo, hi = np.percentile(hv, 2), np.percentile(hv, 99.5)
        Ln = np.clip((L - lo) / max(1e-3, hi - lo), 0, 1)
        fc = cv2.applyColorMap((Ln * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32) / 255
    else:
        fc = f
    out["D False colour"] = fc * a + bgB * (1 - a)
    return {k: np.clip(vv * 255, 0, 255).astype(np.uint8) for k, vv in out.items()}

if __name__ == "__main__":
    mask_vid = sys.argv[1]; frames = [int(x) for x in sys.argv[2].split(",")]; outp = sys.argv[3]
    rec = recs[1]; hd = rec["hdClips"][0]; bt = rec["boardTracks"]; wN, w12 = bt.get("wNut", .067), bt.get("w12", .083)
    V = cv2.VideoCapture(REPO + "/media/margaret1_hd_w1.mp4"); M = cv2.VideoCapture(mask_vid)
    vf = V.get(5)
    rows = []
    for k in frames:
        V.set(1, k); _, f = V.read(); M.set(1, k); _, mk = M.read()
        hand = (cv2.cvtColor(mk, cv2.COLOR_BGR2GRAY) > 127).astype(np.float32) if mk is not None else np.zeros(f.shape[:2], np.float32)
        pi = int(round(k / vf * hd["fps"])); pi = min(pi, len(hd["p"]) - 1)
        row = hd["p"][pi]
        Hm = board_H(row, wN, w12)
        o = modes(f, hand, Hm, wN, w12)
        tiles = [("Original", f)] + list(o.items())
        ts = []
        for name, im in tiles:
            im = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA).copy()
            cv2.putText(im, name, (8, 22), 0, 0.6, (0, 0, 0), 3); cv2.putText(im, name, (8, 22), 0, 0.6, (0, 255, 255), 1)
            ts.append(im)
        rows.append(np.hstack(ts))
    cv2.imwrite(outp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
