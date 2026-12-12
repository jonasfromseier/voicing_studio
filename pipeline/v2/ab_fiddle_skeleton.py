"""Compare chord detections Before vs After adding fiddle-melody chord skeleton prior."""
import json
import os
import sys
import cv2
import numpy as np

SCRATCH = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SCRATCH)

import poc_grip_solver_sk1 as P
import neural_amt as NA
import solve_sk2_and_tom as ST
import fiddle_skeleton as FS


def make_bias_fns(all_beats, by_m_half, strength=0.45):
    fns = []
    for b in all_beats:
        half = 0 if b["sub"] in ("1", "1&", "2", "2&") else 1
        sl = by_m_half.get((b["m"], half)) or by_m_half.get((b["m"], 0))
        sub = b["sub"]
        fns.append(lambda g, _sl=sl, _sub=sub, _st=strength: FS.skeleton_grip_bias(g, _sl, _sub, strength=_st))
    return fns


def run_clip_ab(grips, rec, ci, tag, by_m_half, key_fn, strength=0.45):
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    clip = rec["hdClips"][ci]
    is_canon = "aiCanonPose" in clip
    hand_name = f"{tag}_ai" if tag in ("sk1", "sk2") else tag
    cache_name = "sk1_full_wilor_cache.json" if tag == "sk1" else f"{tag}_wilor_cache.json"
    hdata = json.load(open(os.path.join(REPO, f"data/hands/{hand_name}.json"), "r", encoding="utf-8"))
    n_frames = len(hdata["f"])
    t0_clip, t1_clip = float(clip["t0"]), float(clip["t1"])
    t_eff = float(clip.get("aiT0") or t0_clip) if is_canon else None
    all_beats, seen_fis = ST.collect_clip_beats(rec, clip, n_frames, t_start_eff=t_eff)

    wilor_cache = json.load(open(os.path.join(SCRATCH, cache_name), "r", encoding="utf-8"))
    cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
    frames_gray_g, masks_g, neck_band_g, H_g_map = {}, {}, {}, {}
    if is_canon:
        H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
        neck_band_c = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
        for fi in sorted(seen_fis.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok
            frames_gray_g[fi] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            H_g_map[fi] = H_canon
        masks_arg = hdata["f"]
        neck_arg = neck_band_c
    else:
        P_fill = ST.fill_poses(clip["p"])
        for fi in sorted(seen_fis.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok
            M = ST.gimbal_M(P_fill[fi], 960, 540)
            H_g = ST.M_3x3(M) @ P.H_from_row(P_fill[fi], wN, w12)
            fr_g = cv2.warpAffine(fr, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hm_raw = P.decode_mask(hdata["f"][fi]).astype(np.uint8) * 255
            hm_g = cv2.warpAffine(hm_raw, M, (960, 540), flags=cv2.INTER_NEAREST) > 0
            frames_gray_g[fi] = cv2.cvtColor(fr_g, cv2.COLOR_BGR2GRAY)
            masks_g[fi] = hm_g
            neck_band_g[fi] = P.poly_fill_mask(H_g, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
            H_g_map[fi] = H_g
        masks_arg = masks_g
        neck_arg = neck_band_g
    cap.release()

    aud = NA.extract_neural_amt_beats(
        tag, os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
        all_beats, clip_t0=t0_clip, clip_t1=t1_clip,
    )
    beat_frames = []
    key_specs = []
    for b in all_beats:
        fi = b["fi"]
        kp2d = np.array(wilor_cache[str(fi)], dtype=np.float64)
        H_inv_g = np.linalg.inv(H_g_map[fi])
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv_g, wN, w12)
        beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
        key_specs.append(key_fn(b["m"]))

    pair_motion = P.compute_boom_chik_stillness(frames_gray_g, masks_arg, neck_arg, beat_frames)
    inter_motion = P.compute_inter_beat_motion(frames_gray_g, masks_arg, neck_arg, beat_frames)

    res_base = P.solve_sequence(grips, beat_frames, aud=aud, key_specs=key_specs, aud_weight=1.40, pair_motion=pair_motion, inter_motion=inter_motion)
    sb_fns = make_bias_fns(all_beats, by_m_half, strength=strength)
    res_skel = P.solve_sequence(grips, beat_frames, aud=aud, key_specs=key_specs, aud_weight=1.40, pair_motion=pair_motion, inter_motion=inter_motion, skeleton_bias_fns=sb_fns)

    diffs = []
    for i, b in enumerate(all_beats):
        p0, _, _, g0 = res_base[i][0][0]
        p1, _, _, g1 = res_skel[i][0][0]
        if g0["name"] != g1["name"] or g0["frets"] != g1["frets"]:
            half = 0 if b["sub"] in ("1", "1&", "2", "2&") else 1
            sl = by_m_half.get((b["m"], half)) or by_m_half.get((b["m"], 0))
            t0 = "-".join("x" if x < 0 else str(x) for x in g0["frets"])
            t1 = "-".join("x" if x < 0 else str(x) for x in g1["frets"])
            diffs.append((b["bname"], sl["chord"] if sl else "?", f"{g0['name']}({t0},{p0:.2f})", f"{g1['name']}({t1},{p1:.2f})"))

    print(f"\n=== {tag} ({len(diffs)}/{len(all_beats)} beats changed, strength={strength}) ===", flush=True)
    for bn, skc, old_s, new_s in diffs:
        print(f"  {bn:8s} [skel={skc:4s}]:  {old_s:26s}  -->  {new_s}", flush=True)
    return len(diffs), len(all_beats)


def load_or_extract_skeleton(cache_name, rec, violin_mp3, key_fn):
    cp = os.path.join(SCRATCH, cache_name)
    if os.path.exists(cp):
        slots = json.load(open(cp, "r", encoding="utf-8"))
    else:
        slots, _ = FS.extract_tune_skeleton(rec, violin_mp3, key_fn=key_fn)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(slots, f)
    return {(sl["m"], sl["half"]): sl for sl in slots}


def main():
    grips = P.apply_peerie_willie_style_bias(P.build_playable_grip_dictionary())
    with open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8") as f:
        raw = f.read()
    recs = json.loads(raw[len("window.__PRACTICE_RECORDINGS__ = "):raw.rindex("]") + 1])

    tom_by_mh = load_or_extract_skeleton("fiddle_skel_tom.json", recs[0], os.path.join(REPO, "media/tom_violin.mp3"), lambda mn: (2, False))
    run_clip_ab(grips, recs[0], 0, "tom1", tom_by_mh, lambda mn: (2, False), strength=0.45)
    run_clip_ab(grips, recs[0], 1, "tom2", tom_by_mh, lambda mn: (2, False), strength=0.45)

    sk_key_fn = lambda mn: (2, True) if mn >= 67 else (9, False)
    sk_by_mh = load_or_extract_skeleton("fiddle_skel_skinner.json", recs[1], os.path.join(REPO, "media/margaret1_violin.mp3"), sk_key_fn)
    run_clip_ab(grips, recs[1], 0, "sk1", sk_by_mh, lambda mn: (9, False), strength=0.45)
    run_clip_ab(grips, recs[1], 1, "sk2", sk_by_mh, sk_key_fn, strength=0.45)


if __name__ == "__main__":
    main()
