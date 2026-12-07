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

    # Find contiguous close-up spans where row is active (list with conf >= 0.35)
    spans = []
    in_s, s0 = False, 0
    for i, row in enumerate(p):
        on = isinstance(row, list) and (row[8] if len(row) > 8 else 1.0) >= 0.35
        if on and not in_s:
            in_s, s0 = True, i
        elif not on and in_s:
            in_s = False
            if i - s0 >= 8:
                spans.append((s0, i))
    if in_s and len(p) - s0 >= 8:
        spans.append((s0, len(p)))

    cap = cv2.VideoCapture(str(ROOT / rec['video']))
    W_vid = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H_vid = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    rx, ry = W_vid / W_bt, H_vid / H_bt

    SW, SH = 180, 56
    u_min, u_max = -0.04, 0.62
    v_min, v_max = -0.35, 1.65

    dst_quad = np.array([
        [(0.0 - u_min) / (u_max - u_min) * SW, (0.0 - v_min) / (v_max - v_min) * SH],
        [(0.0 - u_min) / (u_max - u_min) * SW, (1.0 - v_min) / (v_max - v_min) * SH],
        [(0.5 - u_min) / (u_max - u_min) * SW, (0.0 - v_min) / (v_max - v_min) * SH],
        [(0.5 - u_min) / (u_max - u_min) * SW, (1.0 - v_min) / (v_max - v_min) * SH],
    ], dtype=np.float32)

    hand_fps = 5.0
    dur = len(p) / fps
    hand_frets = [3.5] * (int(round(dur * hand_fps)) + 1)
    audit_tiles = []

    xs = np.arange(SW, dtype=np.float64)
    us = u_min + (xs / SW) * (u_max - u_min)
    valid_u = (us >= 0.0) & (us <= u_of_fret(13.0))

    step = max(1, int(round(fps / 10.0)))
    for (i0, i1) in spans:
        strips = []
        frames_meta = []
        for i in range(i0, i1, step):
            t = i / fps
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok:
                strips.append(None); frames_meta.append(None); continue
            r = p[i]
            if not isinstance(r, list):
                strips.append(None); frames_meta.append(None); continue
            src_quad = np.array([[r[0]*rx, r[1]*ry], [r[2]*rx, r[3]*ry], [r[4]*rx, r[5]*ry], [r[6]*rx, r[7]*ry]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src_quad, dst_quad)
            strips.append(cv2.warpPerspective(fr, M, (SW, SH), flags=cv2.INTER_LINEAR))
            frames_meta.append((i, t))

        valid_strips = [s for s in strips if s is not None]
        if len(valid_strips) < 3:
            continue

        bg = np.median(np.stack(valid_strips, axis=0).astype(np.float32), axis=0)
        vy0 = int((0.05 - v_min) / (v_max - v_min) * SH)
        vy1 = int((1.35 - v_min) / (v_max - v_min) * SH)
        raw_u = np.zeros(len(strips), dtype=np.float64)
        for k, s in enumerate(strips):
            if s is None:
                raw_u[k] = raw_u[k-1] if k > 0 else u_of_fret(3.5)
                continue
            sf = s.astype(np.float32)
            diff = np.linalg.norm(sf[vy0:vy1] - bg[vy0:vy1], axis=2)
            luma_diff = np.maximum(0.0, sf[vy0:vy1].mean(axis=2) - bg[vy0:vy1].mean(axis=2))
            prof = (diff * 0.65 + luma_diff * 0.85).mean(axis=0)
            prof[~valid_u] = 0.0
            prof_s = gaussian_smooth_1d(prof, 10.0)
            pk = float(prof_s.max())
            if pk > 8.0:
                mask = prof_s >= pk * 0.65
                raw_u[k] = np.clip(float(np.sum(us[mask] * prof_s[mask]) / max(1e-6, np.sum(prof_s[mask]))), u_of_fret(1.0), u_of_fret(11.5))
            else:
                raw_u[k] = raw_u[k-1] if k > 0 else u_of_fret(3.5)

        from scipy.ndimage import median_filter
        u_sm = gaussian_smooth_1d(median_filter(raw_u, size=min(7, len(raw_u))), sigma=4.5)
        ts_sample = np.array([m[1] for m in frames_meta if m is not None])
        fs_sample = np.array([float(np.clip(fret_of_u(u_sm[k]), 1.0, 11.5)) for k, m in enumerate(frames_meta) if m is not None])
        if len(ts_sample) >= 2:
            t_start, t_end = ts_sample[0], ts_sample[-1]
            for hi in range(len(hand_frets)):
                th = hi / hand_fps
                if t_start <= th <= t_end:
                    hand_frets[hi] = round(float(np.interp(th, ts_sample, fs_sample)), 2)

    cap.release()
    bt['handFps'] = hand_fps
    bt['hand'] = hand_frets
    print(f"{rec['id']}: spans={len(spans)}, p_len={len(p)} @ {fps}fps, hand range=[{min(hand_frets):.1f}..{max(hand_frets):.1f}]")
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
