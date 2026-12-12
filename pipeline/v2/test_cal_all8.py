"""Step 2B pre-flight check: build T1 + cov1 from *_final.json and run calibrate_template on all 8 clips (~30s)."""
import os

import gc, json, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import recs, H_from_row
from ecc_track3 import build_template, calibrate_template, prep, Ai

CLIPS = [
    ("tom1", 0, 0), ("tom2", 0, 1), ("sk2", 1, 1), ("tj", 2, 0),
    ("r1a", 3, 0), ("r1b", 3, 1), ("r2", 3, 2), ("jig", 4, 0),
]

k19 = np.ones((19, 19), np.uint8)
k9 = np.ones((9, 9), np.uint8)
tiles = []

for tag, ri, ci in CLIPS:
    rec = recs[ri]; hd = rec["hdClips"][ci]; bt = rec["boardTracks"]
    wN, w12 = bt.get("wNut", 0.067), bt.get("w12", 0.083)
    E0 = json.load(open(f"/tmp/sam/{tag}_final.json"))
    vc = cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/" + hd["src"].split("?")[0])
    hc = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")
    bc = cv2.VideoCapture(f"/tmp/sam/{tag}_board_sam.mp4")
    frames, vis_masks, warps0, valid0 = [], [], [], []
    n = len(E0["p"])
    # sample evenly every ~3rd frame so preflight runs in ~20s total across all 8 clips
    for k in range(n):
        ok, f = vc.read(); okh, hm = hc.read(); okb, bm = bc.read()
        if not ok: break
        row = E0["p"][k]
        if k % 3 != 0 or row is None or not E0["acc"][k]:
            continue
        hb = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros((540, 960), bool)
        bb = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros((540, 960), bool)
        vis = ((cv2.dilate(bb.astype(np.uint8), k19) > 0) & (cv2.dilate(hb.astype(np.uint8), k9) == 0)).astype(np.uint8)
        frames.append(prep(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
        vis_masks.append(vis)
        warps0.append(H_from_row(row, wN, w12) @ Ai)
        valid0.append(len(frames) - 1)
    vc.release(); hc.release(); bc.release()
    print(f"--- {tag} (sampled {len(frames)} valid frames) ---", flush=True)
    T1, cov1 = build_template(frames, warps0, vis_masks, valid0)
    uv_p = f"/tmp/sam/preflight_{tag}.jpg"
    H_cal, _ = calibrate_template(T1, cov1, wN, w12, save_uv_path=uv_p)
    im = cv2.imread(uv_p)
    cv2.putText(im, f"{tag} T1_cal", (10, 26), 0, 0.8, (0, 0, 0), 4)
    cv2.putText(im, f"{tag} T1_cal", (10, 26), 0, 0.8, (0, 255, 255), 2)
    tiles.append((tag, im))
    del frames, vis_masks, warps0
    gc.collect()

cv2.imwrite("/tmp/sam/preflight_cal_1.jpg", np.vstack([t[1] for t in tiles[:4]]), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite("/tmp/sam/preflight_cal_2.jpg", np.vstack([t[1] for t in tiles[4:]]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("wrote /tmp/sam/preflight_cal_1.jpg and /tmp/sam/preflight_cal_2.jpg")
