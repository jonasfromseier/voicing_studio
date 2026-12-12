"""Render grid_judge_sheet1/2/3.jpg (36 frames across all 9 HD clips) + 2 SD Orig verification frames."""
import os

import json, re
from pathlib import Path
import numpy as np
import cv2

REPO = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
ART = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")))

def load_recs():
    raw = (REPO / "data/recordings.js").read_text()
    m = re.search(r"window\.__PRACTICE_RECORDINGS__\s*=\s*(\[.*\]);?\s*$", raw, re.S)
    return json.loads(m.group(1))

def homog4(src, dst):
    A, b = [], []
    for i in range(4):
        x, y = src[i]; X, Y = dst[i]
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y]); b.append(X)
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y]); b.append(Y)
    h = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)

def sample_p(p_arr, fps, t_rel):
    fpos = float(np.clip(t_rel * fps, 0, len(p_arr) - 1))
    i0 = int(fpos); i1 = min(len(p_arr) - 1, i0 + 1); a = fpos - i0
    r0, r1 = p_arr[i0], p_arr[i1]
    if not isinstance(r0, list) and not isinstance(r1, list): return None
    a0 = r0 if isinstance(r0, list) else r1
    a1 = r1 if isinstance(r1, list) else r0
    c0 = a0[8] if len(a0) > 8 else 1.0
    c1 = a1[8] if len(a1) > 8 else 1.0
    if c0 * (1 - a) + c1 * a < 0.35: return None
    return [[a0[0]*(1-a)+a1[0]*a, a0[1]*(1-a)+a1[1]*a],
            [a0[2]*(1-a)+a1[2]*a, a0[3]*(1-a)+a1[3]*a],
            [a0[4]*(1-a)+a1[4]*a, a0[5]*(1-a)+a1[5]*a],
            [a0[6]*(1-a)+a1[6]*a, a0[7]*(1-a)+a1[7]*a]]

def draw_live_grid(img, bt, t_rel, sx=1.0, sy=1.0):
    P4 = sample_p(bt["p"], float(bt["fps"]), t_rel)
    if P4 is None:
        return img
    wNut = bt.get("wNut") or 0.067
    w12 = bt.get("w12") or 0.083
    uOf = lambda f: 1.0 - (2.0 ** (-f / 12.0))
    pl = lambda u, v: [u, (v - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))]
    H = homog4([pl(0, 0), pl(0, 1), pl(0.5, 0), pl(0.5, 1)], P4)
    def ap(u, v):
        uv = pl(u, v)
        q = H @ np.array([uv[0], uv[1], 1.0])
        return (int(round((q[0] / q[2]) * sx)), int(round((q[1] / q[2]) * sy)))

    for vRail in (0.0, 1.0):
        cv2.line(img, ap(uOf(0), vRail), ap(uOf(15), vRail), (210, 210, 210), 1, cv2.LINE_AA)

    for f in range(0, 16):
        u = uOf(f)
        if f == 0:
            col, th = (38, 93, 232), 3
        elif f == 14:
            col, th = (0, 0, 255), 3
        elif f in (3, 5, 7, 9, 12):
            col, th = (71, 224, 253), 2
        else:
            col, th = (225, 225, 225), 1
        cv2.line(img, ap(u, -0.02), ap(u, 1.02), col, th, cv2.LINE_AA)
        if f in (0, 3, 5, 7, 9, 12, 14):
            pt = ap(u - 0.004, -0.45)
            txtCol = (40, 60, 255) if f == 14 else ((60, 130, 255) if f == 0 else (140, 240, 254))
            cv2.putText(img, str(f), (pt[0] - 8, pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(f), (pt[0] - 8, pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txtCol, 1, cv2.LINE_AA)
    return img

def read_frames_seq(video_path, indices):
    want = set(indices)
    out = {}
    cap = cv2.VideoCapture(str(video_path))
    k = 0
    max_i = max(want)
    while k <= max_i:
        ok, im = cap.read()
        if not ok:
            break
        if k in want:
            out[k] = im
        k += 1
    cap.release()
    assert len(out) == len(want), f"Missing frames {want - set(out)} in {video_path}"
    return out

def render_sheet(recs, groups, out_path):
    tiles = []
    for rec_idx, clip_idx, title, times in groups:
        rec = recs[rec_idx]
        bt = rec["boardTracks"]
        clip = rec["hdClips"][clip_idx]
        hd_bt = {"fps": clip["fps"], "w": clip["w"], "h": clip["h"], "wNut": bt.get("wNut"), "w12": bt.get("w12"), "p": clip["p"]}
        src = REPO / clip["src"].split("?")[0]
        cap = cv2.VideoCapture(str(src))
        vfps = float(cap.get(cv2.CAP_PROP_FPS) or clip["fps"])
        vcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        cap.release()
        f_indices = [min(vcnt - 1, max(0, int(round((t - clip["t0"]) * vfps)))) for t in times]
        frames = read_frames_seq(src, f_indices)
        for t, fi in zip(times, f_indices):
            t_rel = fi / vfps
            im = frames[fi].copy()
            im = draw_live_grid(im, hd_bt, t_rel)
            label = f"{title} t={t:.1f}s (FlashVSR+ {vfps:.0f}fps)"
            cv2.putText(im, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 255, 80), 2, cv2.LINE_AA)
            tiles.append(im)
    rows = [np.hstack(tiles[k:k+2]) for k in range(0, len(tiles), 2)]
    sheet = np.vstack(rows)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Wrote {out_path} {sheet.shape[1]}x{sheet.shape[0]}")

def main():
    recs = load_recs()
    s1 = [
        (0, 0, "1. Tom W1",     [11.5, 15.8, 20.4, 24.2]),
        (0, 1, "1. Tom W2",     [47.1, 49.6, 52.2, 54.4]),
        (1, 0, "2. Skinner W1", [60.4, 67.5, 75.0, 81.3]),
    ]
    s2 = [
        (1, 1, "2. Skinner W2",   [133.5, 142.2, 151.3, 159.0]),
        (2, 0, "3. Tom&Jerry W1", [53.7, 58.5, 63.5, 67.7]),
        (3, 0, "4. Reels W1a",    [34.4, 37.6, 40.8, 43.6]),
    ]
    s3 = [
        (3, 1, "4. Reels W1b", [54.1, 56.6, 59.2, 61.4]),
        (3, 2, "4. Reels W2",  [144.8, 149.7, 154.9, 159.2]),
        (4, 0, "5. Jigs W1",   [67.2, 70.8, 74.6, 77.8]),
    ]
    render_sheet(recs, s1, ART / "grid_judge_sheet1.jpg")
    render_sheet(recs, s2, ART / "grid_judge_sheet2.jpg")
    render_sheet(recs, s3, ART / "grid_judge_sheet3.jpg")

    # 2 SD Orig verification frames
    sd_tiles = []
    for rec_idx, t, lbl in [
        (3, 40.8, "Orig 4. Reels t=40.8s"),
        (2, 63.5, "Orig 3. Tom&Jerry t=63.5s"),
    ]:
        rec = recs[rec_idx]
        bt = rec["boardTracks"]
        fps = float(bt["fps"])
        fi = int(round(t * fps))
        im = read_frames_seq(REPO / rec["video"], [fi])[fi]
        H, W = im.shape[:2]
        sx, sy = W / float(bt["w"]), H / float(bt["h"])
        im = draw_live_grid(im, bt, fi / fps, sx, sy)
        im = cv2.resize(im, (960, int(round(960 * H / W))), interpolation=cv2.INTER_CUBIC)
        cv2.putText(im, lbl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
        sd_tiles.append(im)
    cv2.imwrite("/tmp/verify_sd_orig.jpg", np.vstack(sd_tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Wrote /tmp/verify_sd_orig.jpg")

if __name__ == "__main__":
    main()
