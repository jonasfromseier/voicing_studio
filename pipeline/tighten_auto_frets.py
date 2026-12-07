import json, re, time, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, '/home/antigravity/pipeline')
import track_all_from_labels as TA
import track_hand_along_neck as TH

ROOT = Path('/home/antigravity/voicing-studio')
MEDIA = ROOT / 'media'
SCRATCH = Path('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch')
LABELS_FILE = ROOT / 'lab/data/fret_labels_all.json'

# 1. Update fret_labels_all.json with all 23 tightened & densified keyframes
labels = json.loads(LABELS_FILE.read_text())
tight_keys = {
    # Tom and Jerry early (51.5-58.5s)
    'm2_52.0':     {'ok': True, 'A': 0, 'B': 14, 'p': [[493.5, 204.0], [504.5, 217.0], [325.0, 241.0], [339.0, 261.0]]},
    'm2_55.5':     {'ok': True, 'A': 0, 'B': 14, 'p': [[494.5, 180.5], [505.5, 192.5], [325.5, 223.0], [338.5, 243.0]]},

    # Opening Reels W1a (33.0-45.0s)
    'reels_33.5':  {'ok': True, 'A': 0, 'B': 14, 'p': [[458.0, 272.0], [463.5, 288.5], [298.0, 290.0], [303.5, 311.0]]},
    'reels_35.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[487.5, 270.5], [492.5, 287.0], [321.5, 289.5], [327.0, 311.0]]},
    'reels_42.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[491.5, 288.0], [498.5, 307.0], [325.5, 302.5], [331.5, 325.0]]},
    'reels_44.5':  {'ok': True, 'A': 0, 'B': 14, 'p': [[555.0, 325.5], [564.5, 348.5], [348.5, 348.5], [357.0, 376.5]]},

    # Opening Reels W1b (53.0-62.5s)
    'reels_54.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[498.5, 277.5], [509.5, 298.5], [299.0, 303.0], [310.0, 329.0]]},
    'reels_56.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[537.5, 250.0], [550.0, 274.5], [295.5, 280.5], [308.0, 311.0]]},
    'reels_58.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[576.0, 259.0], [593.0, 292.0], [235.5, 300.5], [252.5, 342.5]]},
    'reels_59.8':  {'ok': True, 'A': 0, 'B': 14, 'p': [[612.0, 323.0], [624.0, 353.0], [265.0, 353.0], [280.0, 390.0]]},
    'reels_61.5':  {'ok': True, 'A': 0, 'B': 14, 'p': [[605.0, 364.0], [617.5, 389.5], [362.0, 380.5], [374.5, 409.5]]},
    'reels_62.2':  {'ok': True, 'A': 0, 'B': 14, 'p': [[610.5, 361.5], [621.5, 386.0], [374.0, 375.5], [385.0, 402.0]]},

    # Opening Reels W2 (142.5-161.5s)
    'reels_144.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[462.5, 231.5], [474.5, 244.5], [307.5, 276.0], [323.5, 295.5]]},
    'reels_152.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[467.5, 213.0], [480.0, 226.5], [319.0, 265.0], [336.0, 285.0]]},
    'reels_155.5': {'ok': True, 'A': 0, 'B': 14, 'p': [[444.0, 221.5], [456.5, 233.5], [308.5, 272.5], [325.0, 289.5]]},
    'reels_158.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[550.5, 279.0], [573.5, 301.5], [303.0, 362.0], [331.5, 392.0]]},
    'reels_160.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[598.5, 298.5], [625.5, 325.0], [307.0, 394.5], [339.0, 429.5]]},

    # Three-Jig Set W1 (65.5-79.5s)
    'jigs_67.0':   {'ok': True, 'A': 0, 'B': 14, 'p': [[462.5, 209.5], [475.0, 222.5], [312.5, 257.5], [330.5, 277.5]]},
    'jigs_70.5':   {'ok': True, 'A': 0, 'B': 14, 'p': [[419.5, 196.0], [431.0, 206.5], [289.0, 238.5], [305.5, 256.5]]},
    'jigs_73.0':   {'ok': True, 'A': 0, 'B': 14, 'p': [[412.5, 215.0], [424.5, 226.0], [281.0, 260.0], [298.0, 279.0]]},
    'jigs_75.5':   {'ok': True, 'A': 0, 'B': 14, 'p': [[381.0, 267.5], [393.0, 278.5], [267.0, 310.0], [281.5, 324.5]]},
    'jigs_77.5':   {'ok': True, 'A': 0, 'B': 14, 'p': [[479.0, 268.5], [501.0, 290.5], [260.0, 346.5], [286.0, 373.5]]},
    'jigs_78.5':   {'ok': True, 'A': 0, 'B': 12, 'p': [[587.5, 324.0], [621.0, 354.5], [317.0, 428.0], [352.5, 465.0]]},
}
labels.update(tight_keys)
LABELS_FILE.write_text(json.dumps(labels, indent=2))
print(f"Updated {len(tight_keys)} keyframes in {LABELS_FILE}")

def get_keys(prefix, t_lo, t_hi):
    out = []
    for k, v in labels.items():
        if k.startswith(prefix + "_") and isinstance(v, dict) and v.get("ok"):
            t = float(k.split("_", 1)[1])
            if t_lo <= t <= t_hi:
                out.append((t, v))
    return out

def sample_bt_pose(bt, t):
    idx = int(round(t * bt['fps']))
    idx = max(0, min(len(bt['p']) - 1, idx))
    row = bt['p'][idx]
    if not isinstance(row, list) or len(row) < 8:
        return None
    return np.array(row[:8], dtype=np.float64).reshape(4, 2)

def reproject_hd_clips(old_bt, new_bt, hd_clips):
    """Exact re-projection of new_bt into existing rendered HD MP4 frames via reconstructed affine M."""
    if not hd_clips:
        return
    for clip in hd_clips:
        fps_hd = clip['fps']
        t0 = clip['t0']
        new_p = []
        max_resid = 0.0
        for i, old_hd_row in enumerate(clip['p']):
            t = t0 + i / fps_hd
            if not isinstance(old_hd_row, list) or len(old_hd_row) < 8:
                new_p.append(0)
                continue
            old_src = sample_bt_pose(old_bt, t)
            new_src = sample_bt_pose(new_bt, t)
            if old_src is None or new_src is None:
                new_p.append(old_hd_row)
                continue
            old_dst = np.array(old_hd_row[:8], dtype=np.float64).reshape(4, 2)
            # Solve exact 2x3 affine matrix M mapping old_src -> old_dst (4 pts -> 6 unknowns, least-squares)
            A_mat = np.hstack([old_src, np.ones((4, 1))])
            M_T, _, _, _ = np.linalg.lstsq(A_mat, old_dst, rcond=None) # 3x2
            pred_old = A_mat @ M_T
            max_resid = max(max_resid, float(np.max(np.abs(pred_old - old_dst))))
            # Apply exact M to new_src
            new_dst = np.hstack([new_src, np.ones((4, 1))]) @ M_T
            conf = old_hd_row[8] if len(old_hd_row) > 8 else 0.9
            new_p.append([round(float(x), 1) for x in new_dst.reshape(-1)] + [conf])
        clip['p'] = new_p
        print(f"  Reprojected {clip['src']}: {len(new_p)} frames (affine max_resid={max_resid:.3f}px)")

# 2. Load current recordings.js
raw = (ROOT / 'data/recordings.js').read_text()
m = re.search(r'(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$', raw, re.S)
recs = json.loads(m.group(2))
by_id = {r['id']: r for r in recs}

# 3. Retrack Opening Reels, Three-Jig Set, and Tom and Jerry
specs = [
    ('margaret_robertson_reels', 'reels', MEDIA / 'margaret_reels_video.mp4', [(33.0, 45.0), (53.0, 62.5), (142.5, 161.5)]),
    ('margaret_robertson_jigs',  'jigs',  MEDIA / 'margaret_jigs_video.mp4',  [(65.5, 79.5)]),
    ('margaret_robertson_set2',  'm2',    MEDIA / 'margaret2_video.mp4',      [(51.5, 70.0)]),
]

for rec_id, prefix, vid_path, windows in specs:
    rec = by_id[rec_id]
    old_bt = rec['boardTracks']
    old_wide = old_bt.get('wide')
    win_tracks = []
    for (t0, t1) in windows:
        ks = get_keys(prefix, t0 - 1.5, t1 + 1.5)
        print(f"\nTracking {rec_id} [{t0}-{t1}s] with {len(ks)} keyframes: {[round(k[0],1) for k in ks]}")
        win_tracks.append(TA.track_window_brownian(vid_path, t0, t1, ks))
    new_bt, _ = TA.assemble_board_tracks(prefix, vid_path, win_tracks, sample_fps=0.0)
    if old_wide is not None:
        new_bt['wide'] = old_wide
    reproject_hd_clips(old_bt, new_bt, rec.get('hdClips'))
    rec['boardTracks'] = new_bt
    TH.track_rec_hand(rec)

# 4. Save recordings.js and bump cache-buster
new_js = m.group(1) + json.dumps(recs, separators=(',', ':')) + m.group(3)
(ROOT / 'data/recordings.js').write_text(new_js)
print(f"\nSaved data/recordings.js ({len(new_js)/1024:.1f} KB)")

idx_path = ROOT / 'index.html'
ts = int(time.time())
idx_path.write_text(re.sub(r'data/recordings\.js(\?v=\d+)?', f'data/recordings.js?v={ts}', idx_path.read_text()))
print(f"Bumped cache-buster to ?v={ts}")
