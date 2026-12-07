import json, re, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('/home/antigravity/voicing-studio')
MEDIA = ROOT / 'media'
SCRATCH = Path('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch')

# Build clean template of Willie's guitar + neck from standard wide two-shot (margaret_jigs t=30s)
cap_t = cv2.VideoCapture(str(MEDIA / 'margaret_jigs_video.mp4'))
cap_t.set(cv2.CAP_PROP_POS_MSEC, 30000)
ok, fr_t = cap_t.read()
cap_t.release()
assert ok
# In 626x480 wide two-shot, Willie's guitar body + neck sits at x=335..505, y=165..265
tmpl_rgb = fr_t[165:265, 335:505]
tmpl_gray = cv2.cvtColor(tmpl_rgb, cv2.COLOR_BGR2GRAY)
TH, TW = tmpl_gray.shape[:2]
# Center directly on Willie's neck & fretting hand (right-upper portion of guitar)
NECK_RX, NECK_RY = 138.0 / TW, 30.0 / TH

def gaussian_1d(arr, sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
    return np.convolve(np.pad(arr, (r, r), mode='edge'), k, mode='valid')

raw = (ROOT / 'data/recordings.js').read_text()
m = re.search(r'(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$', raw, re.S)
recs = json.loads(m.group(2))

audit_tiles = []
scales = [0.80, 1.0, 1.25]
wf_fps = 2.0

for r in recs:
    if r.get('audioOnly') or not r['id'].startswith('margaret_'):
        continue
    vid_path = ROOT / r['video']
    cap = cv2.VideoCapture(str(vid_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = float(r['timeline']['duration'])
    n_wf = int(round(dur * wf_fps)) + 1

    bt = r.get('boardTracks') or {}
    p_arr = bt.get('p') or []
    bt_fps = float(bt.get('fps', 25.0))

    raw_cx = np.full(n_wf, 0.5)
    raw_cy = np.full(n_wf, 0.5)
    raw_sw = np.full(n_wf, 1.0)
    raw_ok = np.zeros(n_wf, dtype=bool)

    for k in range(n_wf):
        t = k / wf_fps
        # Skip if already inside high-precision close-up window
        bi = min(len(p_arr) - 1, int(round(t * bt_fps))) if p_arr else -1
        if bi >= 0 and isinstance(p_arr[bi], list) and (p_arr[bi][8] if len(p_arr[bi]) > 8 else 1.0) >= 0.35:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        best_s, best_loc, best_sc = -1.0, (0, 0), 1.0
        for sc in scales:
            tw_s, th_s = int(round(TW * sc)), int(round(TH * sc))
            if tw_s >= W or th_s >= H: continue
            ts = cv2.resize(tmpl_gray, (tw_s, th_s))
            res = cv2.matchTemplate(gray, ts, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mloc = cv2.minMaxLoc(res)
            if mx > best_s:
                best_s, best_loc, best_sc = mx, mloc, sc
        if best_s >= 0.62:
            tw_s, th_s = TW * best_sc, TH * best_sc
            nx = (best_loc[0] + tw_s * NECK_RX) / W
            ny = (best_loc[1] + th_s * NECK_RY) / H
            sw = float(np.clip((tw_s * 1.28) / W, 0.28, 0.55))
            raw_cx[k], raw_cy[k], raw_sw[k] = nx, ny, sw
            raw_ok[k] = True

    # Morphological clean: fill 1-frame (0.5s) gaps, drop isolated 1-frame spikes
    clean_ok = raw_ok.copy()
    for k in range(1, n_wf - 1):
        if raw_ok[k-1] and raw_ok[k+1] and not raw_ok[k]:
            clean_ok[k] = True
            raw_cx[k] = 0.5 * (raw_cx[k-1] + raw_cx[k+1])
            raw_cy[k] = 0.5 * (raw_cy[k-1] + raw_cy[k+1])
            raw_sw[k] = 0.5 * (raw_sw[k-1] + raw_sw[k+1])
        elif not raw_ok[k-1] and not raw_ok[k+1] and raw_ok[k]:
            clean_ok[k] = False

    # Smooth contiguous spans heavily (sigma=2.0 @ 2fps = 1.0s)
    wc_list = [0] * n_wf
    in_s, s0 = False, 0
    spans = []
    for k in range(n_wf):
        if clean_ok[k] and not in_s: in_s, s0 = True, k
        elif not clean_ok[k] and in_s:
            in_s = False
            if k - s0 >= 3: spans.append((s0, k))
    if in_s and n_wf - s0 >= 3: spans.append((s0, n_wf))

    for (a, b) in spans:
        scx = gaussian_1d(raw_cx[a:b], 2.0)
        scy = gaussian_1d(raw_cy[a:b], 2.0)
        ssw = gaussian_1d(raw_sw[a:b], 2.5)
        for j in range(b - a):
            wc_list[a + j] = [round(float(scx[j]), 3), round(float(scy[j]), 3), round(float(ssw[j]), 3)]

    r['boardTracks']['wideFps'] = wf_fps
    r['boardTracks']['wide'] = wc_list
    cov_s = sum(1 for x in wc_list if x != 0) / wf_fps
    print(f"{r['shortTag']}: wide guitar zoom = {cov_s:.1f}s across {len(spans)} spans")

    # Save 3 audit tiles per recording showing the zoomed wide-shot crop!
    act = [k for k, x in enumerate(wc_list) if x != 0]
    if act:
        for pick in [act[len(act)//6], act[len(act)//2], act[5*len(act)//6]]:
            t = pick / wf_fps
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok: continue
            cx, cy, sw = wc_list[pick]
            cw_px = sw * W
            ch_px = cw_px * 9.0 / 16.0
            x0 = int(max(0, min(W - cw_px, cx * W - cw_px * 0.5)))
            y0 = int(max(0, min(H - ch_px, cy * H - ch_px * 0.5)))
            crop = cv2.resize(fr[y0:int(min(H, y0+ch_px)), x0:int(min(W, x0+cw_px))], (320, 180))
            cv2.putText(crop, f"{r['id'][19:]} t={t:.0f}s (wide)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,0,0), 3)
            cv2.putText(crop, f"{r['id'][19:]} t={t:.0f}s (wide)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,255,255), 1)
            audit_tiles.append(crop)
    cap.release()

new_js = m.group(1) + json.dumps(recs, separators=(',', ':')) + m.group(3)
(ROOT / 'data/recordings.js').write_text(new_js)
print(f"Updated data/recordings.js ({len(new_js)/1024:.1f} KB)")

idx = ROOT / 'index.html'
ts = int(time.time())
idx.write_text(re.sub(r'data/recordings\.js(\?v=\d+)?', f'data/recordings.js?v={ts}', idx.read_text()))
print(f"Bumped cache-buster to ?v={ts}")

if audit_tiles:
    cols = 3
    rows = (len(audit_tiles) + cols - 1) // cols
    while len(audit_tiles) < rows * cols:
        audit_tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(audit_tiles[r*cols:(r+1)*cols]) for r in range(rows)])
    out = SCRATCH / 'audit_wide_zooms.jpg'
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("Saved", out)
