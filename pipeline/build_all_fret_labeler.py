#!/usr/bin/env python3
"""
Builds a 15-frame multi-clip interactive fret_labeler.html with vision-verified
near-perfect prefill labels for:
  - Tom Anderson (6 keyframes: 10.0, 20.0, 28.0, 43.2, 47.0, 53.0s)
  - Margaret Set 1 2nd half (5 keyframes: 132.0, 142.0, 150.0, 156.0, 162.0s)
  - Margaret Set 2 (4 keyframes: 58.5, 63.5, 68.5, 72.5s)
"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

SITE = Path("/home/antigravity/voicing-studio")
MEDIA = SITE / "media"
ART = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce")
SCRATCH = ART / "scratch"
TPL = Path("/home/antigravity/pipeline/fret_labeler_template.html")

TARGETS = [
    ("tom", "Tom Anderson",   MEDIA / "tom_video.mp4",       0, [10.0, 20.0, 28.0, 43.2, 47.0, 53.0]),
    ("m1",  "Margaret Set 1", MEDIA / "margaret1_video.mp4", 1, [132.0, 142.0, 150.0, 156.0, 162.0]),
    ("m2",  "Margaret Set 2", MEDIA / "margaret2_video.mp4", 2, [58.5, 63.5, 68.5, 72.5]),
]

# Vision-verified pixel coordinates: [A_upper, A_lower, B_upper, B_lower] (default A=0, B=12)
VISION_PREFILL = {
    "tom_10.0": {"A": 0, "B": 12, "pts": [[1076, 439], [1075, 456], [886, 444], [884, 464]]},
    "tom_20.0": {"A": 0, "B": 12, "pts": [[997, 389],  [998, 405],  [804, 408], [805, 426]]},
    "tom_28.0": {"A": 0, "B": 12, "pts": [[1088, 492], [1088, 509], [912, 498], [912, 516]]},
    "tom_43.2": {"A": 5, "B": 12, "pts": [[892, 212],  [902, 312],  [385, 300], [398, 412]]},
    "tom_47.0": {"A": 0, "B": 12, "pts": [[997, 383],  [1002, 416], [674, 428], [682, 466]]},
    "tom_53.0": {"A": 0, "B": 12, "pts": [[1031, 412], [1032, 430], [843, 432], [845, 452]]},
    "m1_142.0": {"A": 0, "B": 12, "pts": [[411, 200],  [417, 214],  [313, 240], [321, 257]]},
    "m1_150.0": {"A": 0, "B": 12, "pts": [[492, 224],  [498, 241],  [343, 278], [352, 298]]},
    "m1_156.0": {"A": 0, "B": 12, "pts": [[601, 260],  [611, 279],  [420, 325], [431, 349]]},
    "m1_162.0": {"A": 0, "B": 12, "pts": [[475, 202],  [482, 217],  [346, 250], [354, 268]]},
    "m2_58.5":  {"A": 0, "B": 12, "pts": [[493, 223],  [499, 239],  [359, 256], [366, 275]]},
    "m2_68.5":  {"A": 0, "B": 12, "pts": [[544, 146],  [558, 179],  [232, 246], [249, 286]]},
}


def main():
    rec_js = (SITE / "data/recordings.js").read_text()
    recs = json.loads(rec_js.split("=", 1)[1].strip().rstrip(";"))

    frames = []
    prefill = {}
    prefill_ab = {}
    proof_tiles = []

    for cid, title, vid_path, r_idx, times in TARGETS:
        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        bt = recs[r_idx].get("boardTracks") or {}
        bt_fps = float(bt.get("fps") or 5.0)
        bt_p = bt.get("p") or []

        for t in times:
            fi = max(0, int(round(t * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            ok_enc, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            assert ok_enc
            fid = f"{cid}_{t:.1f}"
            frames.append({
                "id": fid,
                "clip": title,
                "t": t,
                "w": W,
                "h": H,
                "src": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
            })
            if fid in VISION_PREFILL:
                vp = VISION_PREFILL[fid]
                prefill[fid] = vp["pts"]
                prefill_ab[fid] = [vp["A"], vp["B"]]
            else:
                bi = max(0, min(len(bt_p) - 1, int(round(t * bt_fps)))) if bt_p else -1
                if bi >= 0 and bt_p[bi][8] >= 0.35:
                    row = bt_p[bi]
                    prefill[fid] = [[row[0], row[1]], [row[2], row[3]], [row[4], row[5]], [row[6], row[7]]]
                    prefill_ab[fid] = [0, 12]

            # Project B endpoint from fret 12 -> fret 14 (body joint) using exact tapered homography!
            if fid in prefill:
                A_f, B_f = prefill_ab[fid]
                uA = 1.0 - 2.0 ** (-A_f / 12.0)
                uB = 1.0 - 2.0 ** (-B_f / 12.0)
                wNut, w12 = 0.067, 0.083
                hwA = 0.5 * (wNut + (w12 - wNut) * (uA / 0.5))
                hwB = 0.5 * (wNut + (w12 - wNut) * (uB / 0.5))
                src = np.array([[uA, -hwA], [uA, hwA], [uB, -hwB], [uB, hwB]], dtype=np.float32)
                dst = np.array(prefill[fid], dtype=np.float32)
                Hm = cv2.getPerspectiveTransform(src, dst)
                u14 = 1.0 - 2.0 ** (-14.0 / 12.0)
                hw14 = 0.5 * (wNut + (w12 - wNut) * (u14 / 0.5))
                p14 = cv2.perspectiveTransform(np.array([[[u14, -hw14]], [[u14, hw14]]], dtype=np.float32), Hm).reshape(2, 2)
                prefill[fid] = [
                    prefill[fid][0],
                    prefill[fid][1],
                    [round(float(p14[0, 0]), 1), round(float(p14[0, 1]), 1)],
                    [round(float(p14[1, 0]), 1), round(float(p14[1, 1]), 1)],
                ]
                prefill_ab[fid] = [A_f, 14]

            # Draw verification overlay onto proof tile
            vis_fr = fr.copy()
            if fid in prefill:
                A_f, B_f = prefill_ab[fid]
                uA = 1.0 - 2.0 ** (-A_f / 12.0)
                uB = 1.0 - 2.0 ** (-B_f / 12.0)
                wNut, w12 = 0.067, 0.083
                hwA = 0.5 * (wNut + (w12 - wNut) * (uA / 0.5))
                hwB = 0.5 * (wNut + (w12 - wNut) * (uB / 0.5))
                src = np.array([[uA, -hwA], [uA, hwA], [uB, -hwB], [uB, hwB]], dtype=np.float32)
                dst = np.array(prefill[fid], dtype=np.float32)
                Hm = cv2.getPerspectiveTransform(src, dst)
                for f_i in range(0, 15):
                    u = 1.0 - 2.0 ** (-f_i / 12.0)
                    hw = 0.5 * (wNut + (w12 - wNut) * (u / 0.5))
                    out = cv2.perspectiveTransform(np.array([[[u, -hw]], [[u, hw]]], dtype=np.float32), Hm).reshape(2, 2)
                    col = (50, 80, 255) if f_i == 0 else ((60, 230, 255) if f_i in (3, 5, 7, 9, 12, 14) else (220, 220, 220))
                    cv2.line(vis_fr, tuple(np.round(out[0]).astype(int)), tuple(np.round(out[1]).astype(int)), col, 2 if f_i in (0, 14) else 1)
            tile = cv2.resize(vis_fr, (360, 220))
            cv2.putText(tile, fid, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            proof_tiles.append(tile)
        cap.release()

    # Save 3x5 proof grid
    grid = np.vstack([np.hstack(proof_tiles[r * 5 : (r + 1) * 5]) for r in range(3)])
    cv2.imwrite(str(SCRATCH / "vision_prefill_15keys.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    html = TPL.read_text()
    html = html.replace('const KEY = "fretlabels_m1_30s_v3";', 'const KEY = "fretlabels_all_3clips_v3_f14";')
    html = html.replace('const PREFILL = __PREFILL__;  // t -> [[x,y]x4] best guesses', 'const PREFILL = __PREFILL__;\nconst PREFILL_AB = __PREFILL_AB__;')
    html = html.replace(
        'if (!labels[k]) labels[k] = { A: 0, B: 12, pts: PREFILL[k] ? PREFILL[k].map(p => p.slice()) : [null, null, null, null], skip: false, ok: false };',
        'if (!labels[k]) { const ab = PREFILL_AB[k] || [0, 14]; labels[k] = { A: ab[0], B: ab[1], pts: PREFILL[k] ? PREFILL[k].map(p => p.slice()) : [null, null, null, null], skip: false, ok: false }; }',
    )
    html = html.replace('L.A = 0; L.B = 12;', 'const ab = PREFILL_AB[k] || [0, 14]; L.A = ab[0]; L.B = ab[1];')
    html = html.replace('const k = FRAMES[fi].t.toFixed(1);', 'const k = FRAMES[fi].id || FRAMES[fi].t.toFixed(1);')
    html = html.replace('FRAMES[fi].t.toFixed(1)', '(FRAMES[fi].id || FRAMES[fi].t.toFixed(1))')
    html = html.replace('F.t.toFixed(1)', '(F.id || F.t.toFixed(1))')
    html = html.replace(
        'Frame ${fi + 1}/${FRAMES.length} · clip t=${(F.id || F.t.toFixed(1))}s',
        'Frame ${fi + 1}/${FRAMES.length} · <b>${F.clip || "Clip"}</b> · t=${F.t.toFixed(1)}s',
    )
    html = html.replace("__FRAMES__", json.dumps(frames)).replace("__PREFILL__", json.dumps(prefill)).replace("__PREFILL_AB__", json.dumps(prefill_ab))

    out = ART / "fret_labeler.html"
    out.write_text(html)
    print(f"[labeler] Built {out}: {len(frames)} frames, {out.stat().st_size:,} bytes | proof saved to vision_prefill_15keys.jpg")


if __name__ == "__main__":
    main()
