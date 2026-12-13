"""Roll out the upgraded WiLoR 3D + >1-fret pairwise + BS-RoFormer/Apollo audio + motion-gated
BOOM<->CHIK voicing solver to:
  --target sk2 : margaret_robertson_set1 hdClips[1] (M60 2 .. M75, A Major -> Bb Major modulation)
                 merged cleanly with existing sk1 beats into data/voicings/sk1.json
  --target tom : tom_anderson_auld_resting_chair hdClips[0] (tom1 M4..M12) + hdClips[1] (tom2 M22..M27)
                 (D Major, gimbaled monochrome frames), saved into data/voicings/tom.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from wilor_mini.models.wilor import WiLor

SCRATCH = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

sys.path.insert(0, SCRATCH)
import poc_grip_solver_sk1 as P
from rebuild_fullneck_ai import gimbal_M, M_3x3
from rollout_marg6_gimbal import fill_poses
from solve_full_sk1 import format_sal_peaks


def load_wilor_model():
    torch.set_num_threads(2)
    model = WiLor(
        mano_model_path=P.WILOR_DIR + "MANO_RIGHT_clean.pkl",
        mano_mean_path=P.WILOR_DIR + "mano_mean_params.npz",
        focal_length=5000,
        image_size=256,
    )
    model.load_state_dict(
        torch.load(P.WILOR_DIR + "wilor_final.ckpt", map_location="cpu", weights_only=False)["state_dict"],
        strict=False,
    )
    model.eval()
    return model


def draw_dual_scoreboard(bname, fi, role, key_label, rk_vk, rk_full, aud_item, motion_info=None, tw=470, th=180):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    m_tag = ""
    if motion_info is not None:
        s_st = motion_info[0]
        m_tag = " [HOLD]" if s_st >= 0.50 else (" [SOFT]" if s_st >= 0.15 else " [MOVE]")
    cv2.putText(
        im,
        f"{bname} (f={fi}, {key_label}){m_tag}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(im, f"Vis+Key ({key_label}) Top 3:", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 195, 235), 1, cv2.LINE_AA)
    y = 52
    for ri, (pr, sv, _, g) in enumerate(rk_vk[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (240, 210, 110) if ri == 0 else (155, 165, 180)
        cv2.putText(
            im,
            f"v#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f}]",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            col,
            1,
            cv2.LINE_AA,
        )
        y += 17

    cv2.putText(im, "Full (Key+ResAud+MotionGate) Top 3:", (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (125, 240, 175), 1, cv2.LINE_AA)
    y = 124
    for ri, (pr, sv, sa, g) in enumerate(rk_full[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (110, 255, 175) if ri == 0 else (155, 165, 180)
        cv2.putText(
            im,
            f"f#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f} a{sa:+.1f}]",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            col,
            1,
            cv2.LINE_AA,
        )
        y += 17

    cv2.putText(im, format_sal_peaks(aud_item), (10, th - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def draw_panel1_crop(fr, skel, bt, H_mat, x_lo=100, x_hi=920, tw=380, th=180):
    vis = fr.copy()
    wN, w12 = bt["wNut"], bt["w12"]
    for s in range(6):
        pa = P.apply_H_pts(H_mat, np.float32([P.pl(0.0, P.STR_V[s], wN, w12)]))[0]
        pb = P.apply_H_pts(H_mat, np.float32([P.pl(float(P.uOf(16)), P.STR_V[s], wN, w12)]))[0]
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), (255, 220, 140), 1, cv2.LINE_AA)
    for fn, _, _ in P.FINGERS:
        info = skel[fn]
        pt = tuple(info["px"].astype(int))
        cv2.circle(vis, pt, 7, info["bgr"], -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 7, (10, 10, 10), 1, cv2.LINE_AA)
        cv2.putText(vis, fn, (pt[0] - 4, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 2, cv2.LINE_AA)
    return cv2.resize(vis[110:440, x_lo:x_hi], (tw, th), interpolation=cv2.INTER_AREA)


def collect_clip_beats(rec, clip, n_frames, t_start_eff=None):
    t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
    t_lo = t0_clip if t_start_eff is None else float(t_start_eff)
    beats = []
    seen_fis = {}
    for m in rec["measures"]:
        for bi, b in enumerate(m["beats"]):
            b_dur = min(0.32, max(0.08, float(b["end"]) - float(b["t"])))
            mid = float(b["t"]) + 0.5 * b_dur
            if t_lo <= mid <= t1_clip:
                fi = max(0, min(n_frames - 1, int(round((mid - t0_clip) * fps))))
                role = (b.get("role") or ("chik" if bi % 2 else "boom")).lower()
                bname = f"M{m['num']} {b['sub']} {role.upper()}"
                beats.append({
                    "m": int(m["num"]),
                    "bi": int(bi),
                    "sub": b["sub"],
                    "role": role,
                    "bname": bname,
                    "t": float(b["t"]),
                    "end": float(b["end"]),
                    "fi": fi,
                })
                seen_fis[fi] = bname
    return beats, seen_fis


def serialize_beats(all_beats, res_fl, aud):
    out_beats = {}
    by_measure = {}
    probs = []
    for idx, b in enumerate(all_beats):
        rk_fl, _, _ = res_fl[idx]
        peaks = format_sal_peaks(aud[b["fi"]])
        cands = []
        for pr, sv, sa, g in rk_fl[:4]:
            cands.append({
                "name": g["name"],
                "frets": [int(x) for x in g["frets"]],
                "fg": [f if f is not None else "" for f in g["fingers"]],
                "tab": "-".join("x" if x < 0 else str(x) for x in g["frets"]),
                "pr": round(float(pr), 3),
            })
        probs.append(float(cands[0]["pr"]))
        key_id = f"{b['m']}:{b['bi']}"
        out_beats[key_id] = {
            "m": b["m"],
            "bi": b["bi"],
            "sub": b["sub"],
            "role": b["role"],
            "fi": b["fi"],
            "t": round(b["t"], 3),
            "end": round(b["end"], 3),
            "peaks": peaks,
            "cands": cands,
        }
        by_measure.setdefault(b["m"], []).append((b["sub"], cands[0]["name"], cands[0]["tab"], int(round(cands[0]["pr"] * 100))))
    return out_beats, by_measure, float(np.mean(probs)) if probs else 0.0


def run_sk2(recs, grips):
    rec = recs[1]
    clip = rec["hdClips"][1]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H_canon)
    neck_core = P.poly_fill_mask(H_canon, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0

    hdata = json.load(open(os.path.join(REPO, "data/hands/sk2_ai.json"), "r", encoding="utf-8"))
    n_frames = len(hdata["f"])
    t0_clip, t1_clip = float(clip["t0"]), float(clip["t1"])
    t_eff = float(clip.get("aiT0") or t0_clip)

    all_beats, seen_fis = collect_clip_beats(rec, clip, n_frames, t_start_eff=t_eff)
    print(f"\n[sk2] Collected {len(all_beats)} beats [{t_eff}..{t1_clip}s] ({len(seen_fis)} unique frames)", flush=True)

    cache_p = os.path.join(SCRATCH, "sk2_wilor_cache.json")
    wilor_cache = json.load(open(cache_p, "r", encoding="utf-8")) if os.path.exists(cache_p) else {}
    needed_fis = sorted([fi for fi in seen_fis.keys() if str(fi) not in wilor_cache])
    print(f"[sk2] WiLoR cache hits: {len(seen_fis) - len(needed_fis)} | to run: {len(needed_fis)}", flush=True)

    cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
    if needed_fis:
        model = load_wilor_model()
        for idx_n, fi in enumerate(needed_fis, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok, f"sk2 could not read frame {fi}"
            hm = P.decode_mask(hdata["f"][fi])
            bb = P.hand_bbox_from_frame(hm, neck_core)
            kp2d = P.run_wilor_2d(model, fr, bb)
            wilor_cache[str(fi)] = kp2d.tolist()
            if idx_n % 10 == 0 or idx_n == len(needed_fis):
                print(f"  [sk2] WiLoR progress: {idx_n}/{len(needed_fis)} (f={fi})", flush=True)
            if idx_n % 15 == 0 or idx_n == len(needed_fis):
                tmp_p = cache_p + ".tmp"
                with open(tmp_p, "w", encoding="utf-8") as cf:
                    json.dump(wilor_cache, cf)
                os.replace(tmp_p, cache_p)

    # Extract Neural Guitar-to-MIDI Trio probabilities on sk2 window
    import neural_amt as NA
    aud = NA.extract_neural_amt_beats(
        "sk2",
        os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
        all_beats,
        clip_t0=t0_clip,
        clip_t1=t1_clip,
    )

    beat_frames = []
    key_specs = []
    for b in all_beats:
        kp2d = np.array(wilor_cache[str(b["fi"])], dtype=np.float64)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        beat_frames.append((b["bname"], b["fi"], b["role"], skel, fw_lo, fw_hi))
        # M60..M66 = A Major (9, False); M67..M75 = Bb Major (10, False)
        key_specs.append((9, False) if b["m"] <= 66 else (10, False))

    # Measure fretboard hand stillness on canonical AI frames
    frames_gray = {}
    for fi in sorted(seen_fis.keys()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok
        frames_gray[fi] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    neck_band = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
    pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], neck_band, beat_frames)
    inter_motion = P.compute_inter_beat_motion(frames_gray, hdata["f"], neck_band, beat_frames)
    n_hold = sum(1 for v in pair_motion.values() if v[0] >= 0.50)
    n_move = sum(1 for v in pair_motion.values() if v[0] < 0.15)
    print(f"[sk2] Motion gate: {len(pair_motion)} pairs | HOLD={n_hold}, SOFT={len(pair_motion)-n_hold-n_move}, MOVE={n_move}", flush=True)

    import fiddle_skeleton as FS
    _, skel_fns = FS.get_clip_skeleton_bias_fns(
        os.path.join(SCRATCH, "fiddle_skel_skinner.json"),
        rec,
        os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
        key_fn=lambda mn: (10, False) if mn >= 67 else (9, False),
        all_beats=all_beats,
        strength=0.45,
    )

    res_vk = P.solve_sequence(grips, beat_frames, aud=None, key_specs=key_specs, aud_weight=0.0)
    res_fl = P.solve_sequence(grips, beat_frames, aud=aud, key_specs=key_specs, aud_weight=1.40, pair_motion=pair_motion, inter_motion=inter_motion, skeleton_bias_fns=skel_fns)

    sk2_beats, by_measure, mean_pr = serialize_beats(all_beats, res_fl, aud)
    print(f"[sk2] Mean top-1 prob: {mean_pr*100:.1f}% across {len(sk2_beats)} beats", flush=True)

    # Merge cleanly into existing data/voicings/sk1.json (preserving sk1 M24..M36)
    sk1_json_p = os.path.join(REPO, "data/voicings/sk1.json")
    existing = json.load(open(sk1_json_p, "r", encoding="utf-8"))
    merged_beats = {k: v for k, v in existing["beats"].items() if int(k.split(":")[0]) < 59}
    merged_beats.update(sk2_beats)
    payload = {
        "recId": rec["id"],
        "clipTag": "sk1+sk2",
        "key": "A Major / Bb Major",
        "keyPc": 9,
        "t0": existing.get("t0", 57.0),
        "t1": t1_clip,
        "beats": merged_beats,
    }
    with open(sk1_json_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[sk2] Merged into {sk1_json_p} ({len(merged_beats)} total beats, {os.path.getsize(sk1_json_p)} bytes)", flush=True)

    print("\n=== sk2 PROGRESSION SUMMARY (M60..M66 A Major | M67..M75 Bb Major) ===")
    for m_num in sorted(by_measure.keys()):
        ktag = "Amaj" if m_num <= 66 else "Bbmaj"
        items = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
        print(f"  M{m_num:2d} [{ktag}]: {items}")

    # Render 12-beat sampling proof sheet across BOTH A major (M60..M66) and Bb major (M67..M75)
    sample_targets = [
        (60, "2"), (61, "1"), (62, "1"), (63, "1"),
        (64, "1"), (66, "1"), (67, "1"), (68, "1"),
        (69, "1"), (70, "1"), (72, "1"), (74, "1"),
    ]
    rows = []
    for sm, ssub in sample_targets:
        match_idx = next((i for i, b in enumerate(all_beats) if b["m"] == sm and b["sub"] == ssub), None)
        if match_idx is None:
            continue
        b = all_beats[match_idx]
        fi = b["fi"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok
        _, _, _, skel, _, _ = beat_frames[match_idx]
        rk_vk, _, _ = res_vk[match_idx]
        rk_fl, mg_fl, pm_fl = res_fl[match_idx]
        klabel = "A Maj" if b["m"] <= 66 else "Bb Maj"
        m_info = pair_motion.get(match_idx) or pair_motion.get(match_idx + 1)
        p1 = draw_panel1_crop(fr, skel, bt, H_canon, x_lo=140, x_hi=910)
        p2 = P.draw_panel2_prob_tab(rk_fl, mg_fl, pm_fl, b["role"])
        p3 = draw_dual_scoreboard(b["bname"], fi, b["role"], klabel, rk_vk, rk_fl, aud[fi], motion_info=m_info)
        cv2.rectangle(p1, (0, 0), (p1.shape[1], 22), (18, 20, 25), -1)
        cv2.putText(p1, f"{b['bname']} (f={fi}) [{klabel}]", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([p1, p2, p3]))
    cap.release()

    out_jpg = os.path.join(ART, "sk2_voicings_overview.jpg")
    cv2.imwrite(out_jpg, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[sk2] Saved {out_jpg}", flush=True)


def run_tom(recs, grips):
    rec = recs[0]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    model = None

    merged_beats = {}
    all_sample_rows = []
    sample_plan = {
        0: [(6, "1"), (7, "1"), (8, "1"), (9, "1"), (10, "1"), (11, "1"), (12, "1"), (13, "1")],
        1: [(24, "1"), (25, "1"), (26, "1"), (27, "1")],
    }

    for ci, tag in [(0, "tom1"), (1, "tom2")]:
        clip = rec["hdClips"][ci]
        hdata = json.load(open(os.path.join(REPO, f"data/hands/{tag}.json"), "r", encoding="utf-8"))
        n_frames = len(hdata["f"])
        t0_clip, t1_clip = float(clip["t0"]), float(clip["t1"])
        P_fill = fill_poses(clip["p"])

        all_beats, seen_fis = collect_clip_beats(rec, clip, n_frames)
        print(f"\n[{tag}] Collected {len(all_beats)} beats [{t0_clip}..{t1_clip}s] ({len(seen_fis)} unique frames)", flush=True)

        cache_p = os.path.join(SCRATCH, f"{tag}_wilor_cache.json")
        wilor_cache = json.load(open(cache_p, "r", encoding="utf-8")) if os.path.exists(cache_p) else {}
        needed_fis = sorted([fi for fi in seen_fis.keys() if str(fi) not in wilor_cache])
        print(f"[{tag}] WiLoR cache hits: {len(seen_fis) - len(needed_fis)} | to run: {len(needed_fis)}", flush=True)

        cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
        frames_g = {}
        frames_gray_g = {}
        masks_g = {}
        neck_band_g = {}
        H_g_map = {}

        # Warp all unique beat frames into gimbal space once (fast & exact)
        for fi in sorted(seen_fis.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok, f"{tag} could not read frame {fi}"
            M = gimbal_M(P_fill[fi], 960, 540)
            H_g = M_3x3(M) @ P.H_from_row(P_fill[fi], wN, w12)
            fr_g = cv2.warpAffine(fr, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hm_raw = P.decode_mask(hdata["f"][fi]).astype(np.uint8) * 255
            hm_g = cv2.warpAffine(hm_raw, M, (960, 540), flags=cv2.INTER_NEAREST) > 0
            frames_g[fi] = fr_g
            frames_gray_g[fi] = cv2.cvtColor(fr_g, cv2.COLOR_BGR2GRAY)
            masks_g[fi] = hm_g
            neck_band_g[fi] = P.poly_fill_mask(H_g, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
            H_g_map[fi] = H_g
        cap.release()

        if needed_fis:
            if model is None:
                model = load_wilor_model()
            for idx_n, fi in enumerate(needed_fis, 1):
                H_g = H_g_map[fi]
                neck_core_g = P.poly_fill_mask(H_g, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0
                bb = P.hand_bbox_from_frame(masks_g[fi], neck_core_g)
                kp2d = P.run_wilor_2d(model, frames_g[fi], bb)
                wilor_cache[str(fi)] = kp2d.tolist()
                if idx_n % 10 == 0 or idx_n == len(needed_fis):
                    print(f"  [{tag}] WiLoR progress: {idx_n}/{len(needed_fis)} (f={fi})", flush=True)
                if idx_n % 15 == 0 or idx_n == len(needed_fis):
                    tmp_p = cache_p + ".tmp"
                    with open(tmp_p, "w", encoding="utf-8") as cf:
                        json.dump(wilor_cache, cf)
                    os.replace(tmp_p, cache_p)

        import neural_amt as NA
        aud = NA.extract_neural_amt_beats(
            tag,
            os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
            all_beats,
            clip_t0=t0_clip,
            clip_t1=t1_clip,
        )

        beat_frames = []
        for b in all_beats:
            fi = b["fi"]
            kp2d = np.array(wilor_cache[str(fi)], dtype=np.float64)
            H_inv_g = np.linalg.inv(H_g_map[fi])
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv_g, wN, w12)
            beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))

        pair_motion = P.compute_boom_chik_stillness(frames_gray_g, masks_g, neck_band_g, beat_frames)
        inter_motion = P.compute_inter_beat_motion(frames_gray_g, masks_g, neck_band_g, beat_frames)
        n_hold = sum(1 for v in pair_motion.values() if v[0] >= 0.50)
        n_move = sum(1 for v in pair_motion.values() if v[0] < 0.15)
        print(f"[{tag}] Motion gate: {len(pair_motion)} pairs | HOLD={n_hold}, SOFT={len(pair_motion)-n_hold-n_move}, MOVE={n_move}", flush=True)

        import fiddle_skeleton as FS
        _, skel_fns = FS.get_clip_skeleton_bias_fns(
            os.path.join(SCRATCH, "fiddle_skel_tom.json"),
            rec,
            os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
            key_fn=lambda mn: (2, False),
            all_beats=all_beats,
            strength=0.45,
        )

        # Tom Anderson reel is in D Major (key_pc=2, is_minor=False)
        res_vk = P.solve_sequence(grips, beat_frames, aud=None, key_pc=2, is_minor=False, aud_weight=0.0)
        res_fl = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=2, is_minor=False, aud_weight=1.40, pair_motion=pair_motion, inter_motion=inter_motion, skeleton_bias_fns=skel_fns)

        clip_beats, by_measure, mean_pr = serialize_beats(all_beats, res_fl, aud)
        merged_beats.update(clip_beats)
        print(f"[{tag}] Mean top-1 prob: {mean_pr*100:.1f}% across {len(clip_beats)} beats", flush=True)

        print(f"\n=== {tag} PROGRESSION SUMMARY (D Major) ===")
        for m_num in sorted(by_measure.keys()):
            items = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
            print(f"  M{m_num:2d}: {items}")

        for sm, ssub in sample_plan[ci]:
            match_idx = next((i for i, b in enumerate(all_beats) if b["m"] == sm and b["sub"] == ssub), None)
            if match_idx is None:
                continue
            b = all_beats[match_idx]
            fi = b["fi"]
            _, _, _, skel, _, _ = beat_frames[match_idx]
            rk_vk, _, _ = res_vk[match_idx]
            rk_fl, mg_fl, pm_fl = res_fl[match_idx]
            m_info = pair_motion.get(match_idx) or pair_motion.get(match_idx + 1)
            p1 = draw_panel1_crop(frames_g[fi], skel, bt, H_g_map[fi], x_lo=100, x_hi=920)
            p2 = P.draw_panel2_prob_tab(rk_fl, mg_fl, pm_fl, b["role"])
            p3 = draw_dual_scoreboard(b["bname"], fi, b["role"], "D Maj", rk_vk, rk_fl, aud[fi], motion_info=m_info)
            cv2.rectangle(p1, (0, 0), (p1.shape[1], 22), (18, 20, 25), -1)
            cv2.putText(p1, f"{tag} {b['bname']} (f={fi}) [D Maj]", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
            all_sample_rows.append(np.hstack([p1, p2, p3]))

    out_json_p = os.path.join(REPO, "data/voicings/tom.json")
    payload = {
        "recId": rec["id"],
        "clipTag": "tom1+tom2",
        "key": "D Major",
        "keyPc": 2,
        "t0": float(rec["hdClips"][0]["t0"]),
        "t1": float(rec["hdClips"][1]["t1"]),
        "beats": merged_beats,
    }
    with open(out_json_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"\n[tom] Saved {out_json_p} ({len(merged_beats)} total beats, {os.path.getsize(out_json_p)} bytes)", flush=True)

    out_jpg = os.path.join(ART, "tom_voicings_overview.jpg")
    cv2.imwrite(out_jpg, np.vstack(all_sample_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[tom] Saved {out_jpg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["sk2", "tom", "both"], required=True)
    args = ap.parse_args()

    grips = P.apply_peerie_willie_style_bias(P.build_playable_grip_dictionary())
    print(f"Loaded grip dictionary: {len(grips)} grips (gentle Peerie Willie bias)", flush=True)
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    if args.target in ("sk2", "both"):
        run_sk2(recs, grips)
    if args.target in ("tom", "both"):
        run_tom(recs, grips)


if __name__ == "__main__":
    main()
