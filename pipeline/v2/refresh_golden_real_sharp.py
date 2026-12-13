#!/usr/bin/env python3
"""Refresh data/golden_review.json and data/golden_frames_*.json from the baked
Real + Mild Sharp clip["src"] videos without re-sharpening, dropping imgAi/ai frames
while keeping all 72 items, beat IDs, options, and audio intact.
"""
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import poc_grip_solver_sk1 as P  # noqa: E402
from build_ab_widget_data import draw_neck_crop_b64  # noqa: E402
from rebuild_fullneck_ai import M_3x3, gimbal_M  # noqa: E402
from rollout_marg6_gimbal import fill_poses  # noqa: E402

CLIP_MAP = {
    "sk1": (1, 0),
    "sk2": (1, 1),
    "tom1": (0, 0),
    "tom2": (0, 1),
}
EXTRA_OFFSETS = [-3, -2, -1, 1, 2]


def render_real_crop(f_idx, cap, P_fill, wN, w12, target_w, target_h, cache):
    n_frames = len(P_fill)
    fi = max(0, min(n_frames - 1, int(f_idx)))
    if fi in cache:
        fr = cache[fi]
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok, f"Failed reading frame {fi}"
        cache[fi] = fr
    M_r = gimbal_M(P_fill[fi], 960, 540)
    H_r = M_3x3(M_r) @ P.H_from_row(P_fill[fi], wN, w12)
    fr_g = cv2.warpAffine(fr, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return draw_neck_crop_b64(fr_g, H_r, wN, w12, target_w=target_w, target_h=target_h)


def main():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("[") : raw_js.rindex("]") + 1])

    review_path = os.path.join(REPO, "data/golden_review.json")
    key_path = os.path.join(HERE, "golden_review_key.json")
    review = json.load(open(review_path, "r", encoding="utf-8"))
    key_data = json.load(open(key_path, "r", encoding="utf-8"))

    fi_by_id = {it["id"]: int(it["fi_sync"]) for it in key_data["items"]}
    items_by_clip = {}
    for it in review["items"]:
        it.pop("imgAi", None)
        items_by_clip.setdefault(it["clip"], []).append(it)

    for tag, (ri, ci) in CLIP_MAP.items():
        rec = recs[ri]
        clip = rec["hdClips"][ci]
        assert clip.get("mildSharpened") is True, f"{tag} clip missing mildSharpened=True!"
        bt = rec["boardTracks"]
        wN, w12 = float(bt["wNut"]), float(bt["w12"])
        P_fill = fill_poses(clip["p"])

        vid_rel = clip["src"].split("?")[0]
        cap = cv2.VideoCapture(os.path.join(REPO, vid_rel))
        assert cap.isOpened(), f"Cannot open {vid_rel}"
        cache = {}
        clip_frames = {}

        for it in items_by_clip.get(tag, []):
            item_id = it["id"]
            fi_sync = fi_by_id[item_id]
            it["imgReal"] = render_real_crop(fi_sync, cap, P_fill, wN, w12, 560, 182, cache)
            clip_frames[item_id] = {}
            for df in EXTRA_OFFSETS:
                ex_real = render_real_crop(fi_sync + df, cap, P_fill, wN, w12, 500, 162, cache)
                clip_frames[item_id][str(df)] = {"real": ex_real}

        cap.release()
        cache.clear()

        frames_path = os.path.join(REPO, f"data/golden_frames_{tag}.json")
        tmp_f = frames_path + ".tmp"
        with open(tmp_f, "w", encoding="utf-8") as f:
            json.dump(clip_frames, f, separators=(",", ":"))
        os.replace(tmp_f, frames_path)
        print(f"Refreshed {frames_path} ({os.path.getsize(frames_path)/1024.0:.1f} KB, {len(clip_frames)} beats from {vid_rel})", flush=True)

    tmp_r = review_path + ".tmp"
    with open(tmp_r, "w", encoding="utf-8") as f:
        json.dump(review, f, separators=(",", ":"))
    os.replace(tmp_r, review_path)
    print(f"Refreshed {review_path} ({os.path.getsize(review_path)/1024.0:.1f} KB, {len(review['items'])} items, imgAi removed)", flush=True)


if __name__ == "__main__":
    main()
