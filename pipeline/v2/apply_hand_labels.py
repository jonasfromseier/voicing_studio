"""Apply hand-labelled fret-wire keyframes from scratch/labels/*.json to:
  1) rec['hdClips'][ci]['p']
  2) rec['boardTracks']['p'] inside each HD clip window [t0, t1] via exact 65e30ba inverse similarity transform
Also updates cache-buster data/recordings.js?v=<ts> in index.html.
"""
import os

import json, re, subprocess, time
from pathlib import Path
import numpy as np
import cv2
import fitlab

REPO = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
LAB_DIR = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels"))

CLIPS = {
    "tom1": (0, 0),
    "tom2": (0, 1),
    "sk1":  (1, 0),
    "sk2":  (1, 1),
    "tj":   (2, 0),
    "r1a":  (3, 0),
    "r1b":  (3, 1),
    "r2":   (3, 2),
    "jig":  (4, 0),
}

# Unlabelable camera-cut / non-visible frame ranges (inclusive) per clip key
CUT_RANGES = {
    "sk1": [(346, 346)],
    "sk2": [(0, 16)],
}

def load_rev(rev):
    raw = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{rev}:data/recordings.js"]
    ).decode()
    m = re.search(r"window\.__PRACTICE_RECORDINGS__\s*=\s*(\[.*\]);?\s*$", raw, re.S)
    return json.loads(m.group(1))

def is_cut(key, idx):
    for a, b in CUT_RANGES.get(key, []):
        if a <= idx <= b:
            return True
    return False

def interp_hd_clip(key, n_frames):
    raw = json.load(open(LAB_DIR / f"{key}.json"))
    L = {int(k): {int(f): v for f, v in d.items()} for k, d in raw.items()}
    ks = sorted(L)
    Ps = {k: fitlab.fit(L[k])[0] for k in ks}
    out = []
    for i in range(n_frames):
        if i <= ks[0]:
            pts = Ps[ks[0]]
        elif i >= ks[-1]:
            pts = Ps[ks[-1]]
        elif i in Ps:
            pts = Ps[i]
        else:
            j = max(k for k in ks if k < i)
            k2 = min(k for k in ks if k > i)
            a = (i - j) / (k2 - j)
            pts = [round(Ps[j][m] * (1 - a) + Ps[k2][m] * a, 1) for m in range(8)]
        conf = 0.0 if is_cut(key, i) else 0.99
        out.append([round(float(v), 1) for v in pts] + [conf])
    return out

def sample_bt_ref(p_arr, bt_fps, t):
    fpos = float(np.clip(t * bt_fps, 0, len(p_arr) - 1))
    i0 = int(fpos)
    i1 = min(len(p_arr) - 1, i0 + 1)
    a = fpos - i0
    r0, r1 = p_arr[i0], p_arr[i1]
    if not isinstance(r0, list) and not isinstance(r1, list):
        return None
    a0 = r0 if isinstance(r0, list) else r1
    a1 = r1 if isinstance(r1, list) else r0
    return np.array([a0[m] * (1 - a) + a1[m] * a for m in range(8)], dtype=np.float32).reshape(4, 2)

def main():
    rec_path = REPO / "data/recordings.js"
    raw = rec_path.read_text()
    m = re.search(r"^(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$", raw, re.S)
    assert m, "Could not parse data/recordings.js"
    recs = json.loads(m.group(2))
    ref_recs = load_rev("65e30ba")

    for key, (ri, ci) in CLIPS.items():
        rec = recs[ri]
        ref_rec = ref_recs[ri]
        hd_clip = rec["hdClips"][ci]
        ref_hd = ref_rec["hdClips"][ci]
        n_frames = len(hd_clip["p"])
        assert n_frames == len(ref_hd["p"]), f"Length mismatch on {key}"

        # 1. Replace hdClip.p
        new_hd_p = interp_hd_clip(key, n_frames)
        hd_clip["p"] = new_hd_p

        # 2. Map each new HD frame back to 65e30ba SD coordinates
        bt = rec["boardTracks"]
        ref_bt = ref_rec["boardTracks"]
        bt_fps = float(bt["fps"])
        hd_fps = float(hd_clip["fps"])
        t0, t1 = float(hd_clip["t0"]), float(hd_clip["t1"])

        M_list = [None] * n_frames
        inv_errs = []
        last_good_M = None
        for k in range(n_frames):
            t = t0 + k / hd_fps
            sd_ref = sample_bt_ref(ref_bt["p"], float(ref_bt["fps"]), t)
            hd_ref = np.array(ref_hd["p"][k][:8], dtype=np.float32).reshape(4, 2)
            M_inv = None
            if sd_ref is not None and float(ref_hd["p"][k][8]) >= 0.35:
                M_inv, _ = cv2.estimateAffinePartial2D(hd_ref, sd_ref)
                if M_inv is not None:
                    pred = hd_ref @ M_inv[:, :2].T + M_inv[:, 2]
                    err = float(np.max(np.linalg.norm(pred - sd_ref, axis=1)))
                    if err < 2.0:
                        inv_errs.append(err)
                        last_good_M = M_inv
                    else:
                        M_inv = last_good_M
            if M_inv is None:
                M_inv = last_good_M
            M_list[k] = M_inv
        first_good = next(m for m in M_list if m is not None)
        sd_at_hd = [None] * n_frames
        for k in range(n_frames):
            M_inv = M_list[k] if M_list[k] is not None else first_good
            pts_hd = np.array(new_hd_p[k][:8], dtype=np.float32).reshape(4, 2)
            pts_sd = pts_hd @ M_inv[:, :2].T + M_inv[:, 2]
            sd_at_hd[k] = [round(float(v), 1) for pt in pts_sd for v in pt]

        # 3. Update boardTracks.p inside [t0, t1]
        j0 = max(0, int(np.ceil(t0 * bt_fps - 1e-6)))
        j1 = min(len(bt["p"]) - 1, int(np.floor(t1 * bt_fps + 1e-6)))
        updated_bt = 0
        for j in range(j0, j1 + 1):
            tj = j / bt_fps
            kpos = float(np.clip((tj - t0) * hd_fps, 0, n_frames - 1))
            k0 = int(kpos)
            k1 = min(n_frames - 1, k0 + 1)
            a = kpos - k0
            c0 = new_hd_p[k0][8]
            c1 = new_hd_p[k1][8]
            if c0 >= 0.5 and c1 >= 0.5:
                pts = [round(sd_at_hd[k0][idx] * (1 - a) + sd_at_hd[k1][idx] * a, 1) for idx in range(8)]
                bt["p"][j] = pts + [0.99]
            elif c0 >= 0.5 or c1 >= 0.5:
                src = sd_at_hd[k0] if (a < 0.5 and c0 >= 0.5) or c1 < 0.5 else sd_at_hd[k1]
                c_interp = c0 * (1 - a) + c1 * a
                bt["p"][j] = list(src) + ([0.99] if c_interp >= 0.5 else [0.0])
            else:
                bt["p"][j] = list(sd_at_hd[k0]) + [0.0]
            updated_bt += 1

        print(f"{key:4s}: hd={n_frames:3d} frames, bt[{j0}..{j1}]={updated_bt:3d} frames updated, inv_M med={np.median(inv_errs):.3f}px max={np.max(inv_errs):.3f}px")

    new_js = m.group(1) + json.dumps(recs, separators=(",", ":")) + m.group(3)
    rec_path.write_text(new_js)

    idx_path = REPO / "index.html"
    ts = int(time.time())
    idx_txt = idx_path.read_text()
    new_idx = re.sub(r"data/recordings\.js(\?v=\d+)?", f"data/recordings.js?v={ts}", idx_txt)
    assert new_idx != idx_txt, "Did not update recordings.js cache-buster in index.html"
    idx_path.write_text(new_idx)
    print(f"Saved data/recordings.js ({len(new_js)} bytes) and bumped index.html ?v={ts}")

if __name__ == "__main__":
    main()
