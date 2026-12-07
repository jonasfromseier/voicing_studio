import json, re, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('/home/antigravity/voicing-studio')
SCRATCH = Path('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch')

def u_of_fret(f):
    return 1.0 - 2.0 ** (-f / 12.0)

def fret_of_u(u):
    u = float(np.clip(u, 0.0, 0.72))
    return -12.0 * np.log2(max(1e-6, 1.0 - u))

def gaussian_smooth_1d(arr, sigma):
    if sigma <= 0 or len(arr) < 3:
        return arr.copy()
    r = int(np.ceil(3.0 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr, (r, r), mode='edge')
    return np.convolve(padded, k, mode='valid')

def track_rec_hand(rec):
    bt = rec.get('boardTracks')
    if not bt or not bt.get('p') or not rec.get('video'):
        return None
    p = bt['p']
    fps = float(bt.get('fps', 10.0))
    W_bt, H_bt = float(bt['w']), float(bt['h'])
    wNut = float(bt.get('wNut', 0.067))
    w12 = float(bt.get('w12', 0.083))

    # Find contiguous close-up spans where conf >= 0.35
    spans = []
    in_s, s0 = False, 0
    for i, row in enumerate(p):
        on = (row[8] if len(row) > 8 else 1.0) >= 0.35
        if on and not in_s:
            in_s, s0 = True, i
        elif not on and in_s:
            in_s = False
            if i - s0 >= 4:
                spans.append((s0, i))
    if in_s and len(p) - s0 >= 4:
        spans.append((s0, len(p)))

    cap = cv2.VideoCapture(str(ROOT / rec['video']))
    W_vid = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H_vid = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    rx, ry = W_vid / W_bt, H_vid / H_bt

    # Canonical rectified strip: u in [-0.04 .. 0.62] (frets ~ -0.7 .. 16.5), v in [-0.3 .. 1.6]
    SW, SH = 180, 56
    u_min, u_max = -0.04, 0.62
    v_min, v_max = -0.35, 1.65

    def pl(u, v):
        return [u, (v - 0.5) * (wNut + (w12 - wNut) * (u / 0.5))]

    dst_quad = np.array([
        [(0.0 - u_min) / (u_max - u_min) * SW, (0.0 - v_min) / (v_max - v_min) * SH],
        [(0.0 - u_min) / (u_max - u_min) * SW, (1.0 - v_min) / (v_max - v_min) * SH],
        [(0.5 - u_min) / (u_max - u_min) * SW, (0.0 - v_min) / (v_max - v_min) * SH],
        [(0.5 - u_min) / (u_max - u_min) * SW, (1.0 - v_min) / (v_max - v_min) * SH],
    ], dtype=np.float32)

    # Default hand fret = 3.5 when not tracked
    hand_frets = [3.5] * len(p)
    audit_tiles = []

    # Precompute fret grid x-coords in strip
    xs = np.arange(SW, dtype=np.float64)
    us = u_min + (xs / SW) * (u_max - u_min)
    valid_u = (us >= 0.0) & (us <= u_of_fret(13.0))

    for (i0, i1) in spans:
        strips = []
        frames_meta = []
        for i in range(i0, i1):
            t = i / fps
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok:
                strips.append(None)
                frames_meta.append(None)
                continue
            r = p[i]
            src_quad = np.array([
                [r[0]*rx, r[1]*ry],
                [r[2]*rx, r[3]*ry],
                [r[4]*rx, r[5]*ry],
                [r[6]*rx, r[7]*ry],
            ], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src_quad, dst_quad)
            strip = cv2.warpPerspective(fr, M, (SW, SH), flags=cv2.INTER_LINEAR)
            strips.append(strip)
            frames_meta.append((i, t, src_quad))

        valid_strips = [s for s in strips if s is not None]
        if len(valid_strips) < 3:
            continue

        # Temporal median of rectified strip = clean empty fretboard background!
        stack = np.stack(valid_strips, axis=0).astype(np.float32)
        bg = np.median(stack, axis=0)

        # Also check warm/bright skin-like cue in LAB (a*, b*, L*) relative to dark wood
        # Focus vertically on the strings + fingers just below/on neck: v in [0.05 .. 1.35]
        vy0 = int((0.05 - v_min) / (v_max - v_min) * SH)
        vy1 = int((1.35 - v_min) / (v_max - v_min) * SH)

        raw_u = np.zeros(len(strips), dtype=np.float64)
        raw_conf = np.zeros(len(strips), dtype=np.float64)

        for k, s in enumerate(strips):
            if s is None:
                raw_u[k] = u_of_fret(3.5)
                continue
            sf = s.astype(np.float32)
            # Foreground difference from empty-fretboard median (fingers are brighter/different than dark wood)
            diff = np.linalg.norm(sf[vy0:vy1] - bg[vy0:vy1], axis=2)
            # Emphasize brighter-than-wood foreground (fingers/knuckles/palm)
            luma_diff = np.maximum(0.0, sf[vy0:vy1].mean(axis=2) - bg[vy0:vy1].mean(axis=2))
            score_map = diff * 0.65 + luma_diff * 0.85
            # 1D profile along neck u-axis
            prof = score_map.mean(axis=0)
            prof[~valid_u] = 0.0
            # Smooth profile across ~2.2 frets (~22px) to find hand mass center (not single finger spike)
            prof_s = gaussian_smooth_1d(prof, 10.0)
            pk = float(prof_s.max())
            if pk > 8.0:
                # Weighted centroid around top 65% of peak
                mask = prof_s >= pk * 0.65
                u_est = float(np.sum(us[mask] * prof_s[mask]) / max(1e-6, np.sum(prof_s[mask])))
                raw_u[k] = np.clip(u_est, u_of_fret(1.0), u_of_fret(11.5))
                raw_conf[k] = min(1.0, (pk - 8.0) / 25.0)
            else:
                raw_u[k] = raw_u[k-1] if k > 0 else u_of_fret(3.5)
                raw_conf[k] = 0.1

        # Confidence-weighted fill + heavy zero-phase Gaussian smoothing (sigma = 4.5 frames = 0.45s)
        # Reject sudden outliers with a median filter first (window = 7 frames = 0.7s)
        from scipy.ndimage import median_filter
        u_med = median_filter(raw_u, size=min(7, len(raw_u)))
        u_sm = gaussian_smooth_1d(u_med, sigma=4.5)

        for k, meta in enumerate(frames_meta):
            if meta is None: continue
            idx, t, src_quad = meta
            f_est = float(np.clip(fret_of_u(u_sm[k]), 1.0, 11.5))
            hand_frets[idx] = round(f_est, 2)

            # Save audit tile every 2.5s
            if k % 25 == 0 and len(audit_tiles) < 8:
                strip_vis = strips[k].copy()
                ux = int((u_of_fret(f_est) - u_min) / (u_max - u_min) * SW)
                cv2.line(strip_vis, (ux, 0), (ux, SH-1), (0, 255, 255), 2)
                strip_vis = cv2.resize(strip_vis, (360, 112))
                cv2.putText(strip_vis, f"{rec['id'][:4]} t={t:.1f}s hand=f{f_est:.1f}", (6, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 3)
                cv2.putText(strip_vis, f"{rec['id'][:4]} t={t:.1f}s hand=f{f_est:.1f}", (6, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                audit_tiles.append(strip_vis)

    cap.release()
    bt['hand'] = hand_frets
    print(f"{rec['id']}: spans={len(spans)}, hand range=[{min(hand_frets):.1f}..{max(hand_frets):.1f}]")
    return audit_tiles

raw = (ROOT / 'data/recordings.js').read_text()
m = re.search(r'(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$', raw, re.S)
recs = json.loads(m.group(2))

all_tiles = []
for r in recs:
    tiles = track_rec_hand(r)
    if tiles:
        all_tiles.extend(tiles[:6])

# Save compact recordings.js
new_js = m.group(1) + json.dumps(recs, separators=(',', ':')) + m.group(3)
(ROOT / 'data/recordings.js').write_text(new_js)
print(f"Wrote data/recordings.js ({len(new_js)/1024:.1f} KB)")

# Bump cache-buster in index.html
idx_path = ROOT / 'index.html'
idx_txt = idx_path.read_text()
ts = int(time.time())
idx_txt = re.sub(r'data/recordings\.js(\?v=\d+)?', f'data/recordings.js?v={ts}', idx_txt)
idx_path.write_text(idx_txt)
print(f"Bumped cache-buster to ?v={ts}")

if all_tiles:
    cols = 3
    rows = (len(all_tiles) + cols - 1) // cols
    while len(all_tiles) < rows * cols:
        all_tiles.append(np.zeros((112, 360, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(all_tiles[r*cols:(r+1)*cols]) for r in range(rows)])
    out = SCRATCH / 'hand_track_audit.jpg'
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Saved", out)
