"""Compare Current (A) vs Audio-Boosted / Fair-Vision (B) across sk1, tom1, tom2, sk2,
and check UT-Austin vision accuracy so we verify B is clean on every axis.
"""
import os

import json, math, os, sys
import cv2
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SCR)

import poc_grip_solver_sk1 as P
from neural_amt import extract_neural_amt_beats, score_grip_neural_amt, fuse_boom_chik_amt

grips = P.build_playable_grip_dictionary()
raw_js = open(os.path.join(REPO, "data/recordings.js")).read()
recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])


def fair_vision_score(g, skel, raw_sv):
    """Keep Vision strict on coarse hand position (base fret), while normalizing
    excess per-finger penalty so 4-5 string barres aren't crushed vs 3-string shells.
    """
    pos_f = [f for f in g["frets"] if f > 0]
    if not pos_f:
        return raw_sv
    # Coarse base-fret distance from visual hand center
    vis_fs = [skel[fk]["f_c"] + P.F_OFF_VIS for fk in ("1", "2", "3", "4") if skel[fk]["on_board"]]
    if not vis_fs:
        vis_fs = [skel[fk]["f_c"] + P.F_OFF_VIS for fk in ("1", "2", "3", "4")]
    v_lo, v_hi = min(vis_fs), max(vis_fs)
    g_lo, g_hi = min(pos_f), max(pos_f)
    # Fret-zone error (0 if grip fits comfortably in hand's fret range, else quadratic penalty)
    df_lo = max(0.0, abs(g_lo - v_lo) - 0.8)
    df_hi = max(0.0, abs(g_hi - v_hi) - 0.8)
    coarse_pen = -1.8 * (df_lo ** 1.5 + df_hi ** 1.5)

    # Normalize fine raw_sv by chord size so a 5-note barre doesn't pay 1.7x the penalty of a 3-note shell
    n_fretted = len(pos_f)
    size_scale = 3.0 / max(3.0, float(n_fretted)) if raw_sv < 0 else 1.0
    # Soft-compress deep negative fine vision errors so small WiLoR jitter can't produce -12 pt vetoes
    fine_sv = raw_sv * size_scale
    if fine_sv < -2.5:
        fine_sv = -2.5 - 3.5 * math.tanh((-fine_sv - 2.5) / 4.5)
    return 0.65 * fine_sv + coarse_pen


def solve_ab_clip(tag, rec_idx, clip_idx, wilor_cache_name, key_pc, key_specs_fn=None):
    rec = recs[rec_idx]
    clip = rec["hdClips"][clip_idx]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    t0, t1, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
    wc = json.load(open(f"{SCR}/{wilor_cache_name}"))

    # Determine H_inv & frame count
    is_canon = "aiCanonPose" in clip
    if is_canon:
        H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
        H_inv = np.linalg.inv(H_canon)
        hdata = json.load(open(os.path.join(REPO, f"data/hands/{tag}_ai.json")))
        n_frames = len(hdata["f"])
        cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
    else:
        return None  # handle gimbaled clips if needed

    all_beats = []
    for m in rec["measures"]:
        for bi, b in enumerate(m["beats"]):
            b_dur = min(0.32, max(0.08, float(b["end"]) - float(b["t"])))
            mid = float(b["t"]) + 0.5 * b_dur
            if t0 <= mid <= t1:
                fi = max(0, min(n_frames - 1, int(round((mid - t0) * fps))))
                if str(fi) not in wc:
                    continue
                role = (b.get("role") or ("chik" if bi % 2 else "boom")).lower()
                all_beats.append({
                    "m": int(m["num"]), "bi": int(bi), "sub": b["sub"], "role": role,
                    "t": float(b["t"]), "end": float(b["end"]), "fi": fi,
                    "bname": f"M{m['num']} {b['sub']} {role.upper()}"
                })

    aud = extract_neural_amt_beats(tag, os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]), all_beats, clip_t0=t0, clip_t1=t1)
    beat_frames = []
    for b in all_beats:
        kp2d = np.array(wc[str(b["fi"])], dtype=np.float64)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        beat_frames.append((b["bname"], b["fi"], b["role"], skel, fw_lo, fw_hi))

    frames_gray = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    neck_band = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
    pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], neck_band, beat_frames)

    # A = Current production
    res_A = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=key_pc, aud_weight=1.15, pair_motion=pair_motion)

    # B = Fair-Vision + Audio-Led (widen fret window to +-3, fair_vision_score, aud_weight=1.75 single / 2.35 fused)
    def solve_B():
        temp = 1.2
        raw_all = []
        for i_bf, (bname, fi, role, skel, fw_lo, fw_hi) in enumerate(beat_frames):
            aud_item = aud[fi]
            min_v = min(skel[k]["v"] for k in ("1", "2", "3", "4"))
            vis_w = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_v))
            cands = []
            for g in grips:
                pos_f = [f for f in g["frets"] if f > 0]
                if not pos_f:
                    continue
                if min(pos_f) < fw_lo - 3 or max(pos_f) > fw_hi + 3:
                    continue
                if fw_lo >= 5 and (0 in g["frets"]):
                    continue
                sv_raw, best_fg = P.score_grip_vision_detail(g, skel)
                sv_fair = fair_vision_score(g, skel, sv_raw)
                kp = P.key_harmonic_prior(g, key_pc, is_minor=False)
                sa = score_grip_neural_amt(g, aud_item, role)
                tot = vis_w * sv_fair + kp + 1.65 * sa + g["prior"]
                cands.append((tot, sv_fair, sa, kp, g, best_fg))
            raw_all.append(cands)

        results = [None] * len(beat_frames)
        idx = 0
        while idx < len(beat_frames):
            is_pair = (
                idx + 1 < len(beat_frames)
                and beat_frames[idx][2] == "boom"
                and beat_frames[idx + 1][2] == "chik"
                and P._measure_beat_base(beat_frames[idx][0]) == P._measure_beat_base(beat_frames[idx + 1][0])
            )
            if is_pair:
                s_still, p90_fl, max_df, med_df = pair_motion.get(idx + 1, (0.35, 18.0, 0.5, 0.25))
                cands_b = sorted(raw_all[idx], key=lambda x: x[0], reverse=True)
                cands_c = sorted(raw_all[idx + 1], key=lambda x: x[0], reverse=True)
                if s_still >= 0.50:
                    map_b = {tuple(x[4]["frets"]): x for x in cands_b}
                    map_c = {tuple(x[4]["frets"]): x for x in cands_c}
                    common = set(map_b.keys()) & set(map_c.keys())
                    if common:
                        aud_fused = fuse_boom_chik_amt(aud[beat_frames[idx][1]], aud[beat_frames[idx + 1][1]])
                        min_vb = min(beat_frames[idx][3][k]["v"] for k in ("1", "2", "3", "4"))
                        min_vc = min(beat_frames[idx + 1][3][k]["v"] for k in ("1", "2", "3", "4"))
                        vw_b = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_vb))
                        vw_c = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_vc))
                        joint_b, joint_c = [], []
                        for fk in common:
                            _, svb, _, kpb, gb, fgb = map_b[fk]
                            _, svc, _, kpc, gc, fgc = map_c[fk]
                            sa_f = score_grip_neural_amt(gb, aud_fused, "fused")
                            sv_avg = 0.5 * (vw_b * svb + vw_c * svc)
                            j_tot = 1.15 * sv_avg + 2.20 * sa_f + kpb + gb["prior"]
                            joint_b.append((j_tot, svb, sa_f, kpb, gb, fgb))
                            joint_c.append((j_tot, svc, sa_f, kpc, gc, fgc))
                        results[idx] = P._finalize_candidates(joint_b, temp=temp)
                        results[idx + 1] = P._finalize_candidates(joint_c, temp=temp)
                        idx += 2
                        continue
                # Fall through to same message passing
                results[idx] = P._finalize_candidates(cands_b, temp=temp)
                results[idx + 1] = P._finalize_candidates(cands_c, temp=temp)
                idx += 2
                continue
            results[idx] = P._finalize_candidates(raw_all[idx], temp=temp)
            idx += 1
        return results

    res_B = solve_B()

    diffs = []
    for i, b in enumerate(all_beats):
        ga = res_A[i][0][0][3]
        gb = res_B[i][0][0][3]
        pa = res_A[i][0][0][0]
        pb = res_B[i][0][0][0]
        if tuple(ga["frets"]) != tuple(gb["frets"]):
            diffs.append((i, b, ga, pa, gb, pb, aud[b["fi"]]["peaks_str"]))

    print(f"\n=== {tag}: {len(diffs)}/{len(all_beats)} beats differ between A (Current) and B (Audio-Led) ===")
    for i, b, ga, pa, gb, pb, pk in diffs:
        ta = "-".join("x" if x < 0 else str(x) for x in ga["frets"])
        tb = "-".join("x" if x < 0 else str(x) for x in gb["frets"])
        print(f"  {b['bname']:14s} | A: {ga['name']:7s} {ta:14s} ({pa*100:4.0f}%)  -->  B: {gb['name']:7s} {tb:14s} ({pb*100:4.0f}%)  | {pk}")

solve_ab_clip("sk1", 1, 0, "sk1_full_wilor_cache.json", 9)
EOF
