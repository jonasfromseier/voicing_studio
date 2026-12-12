"""Build apples-to-apples A (Current) vs B (Audio-Boosted / Fair Vision) comparison
across Skinner (sk1) and Tom (tom1 + tom2), and export compact base64 images + audio
snippets to scratch/ab_widget_payload.json for the interactive A/B HTML artifact.
"""
import base64
import json
import math
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SCR)

import poc_grip_solver_sk1 as P
from neural_amt import extract_neural_amt_beats, score_grip_neural_amt, fuse_boom_chik_amt


def fair_vision_score(g, skel, raw_sv):
    """Keep Vision strict on coarse hand position (base fret), while normalizing
    excess per-finger penalty so 4-5 string barres aren't crushed vs 3-string shells.
    """
    pos_f = [f for f in g["frets"] if f > 0]
    if not pos_f:
        return raw_sv
    vis_fs = [skel[fk]["f_c"] + P.F_OFF_VIS for fk in ("1", "2", "3", "4") if skel[fk]["on_board"]]
    if not vis_fs:
        vis_fs = [skel[fk]["f_c"] + P.F_OFF_VIS for fk in ("1", "2", "3", "4")]
    v_lo, v_hi = min(vis_fs), max(vis_fs)
    g_lo, g_hi = min(pos_f), max(pos_f)
    df_lo = max(0.0, abs(g_lo - v_lo) - 0.8)
    df_hi = max(0.0, abs(g_hi - v_hi) - 0.8)
    coarse_pen = -1.8 * (df_lo ** 1.5 + df_hi ** 1.5)

    n_fretted = len(pos_f)
    size_scale = 3.0 / max(3.0, float(n_fretted)) if raw_sv < 0 else 1.0
    fine_sv = raw_sv * size_scale
    if fine_sv < -2.5:
        fine_sv = -2.5 - 3.5 * math.tanh((-fine_sv - 2.5) / 4.5)
    return 0.65 * fine_sv + coarse_pen


def solve_sequence_B(grips, beat_frames, aud, key_pc=9, is_minor=False, pair_motion=None):
    """Exact apples-to-apples counterpart to P.solve_sequence (same HARD-HOLD + same
    SOFT 2-node message passing), changing ONLY Vision/Audio balance:
    - fair_vision_score (size-normalized & soft-capped fine vision, strict fret zone)
    - wider fret window (+-3 instead of +-2)
    - stronger Audio vote (1.65 single, 2.20 fused BOOM+CHIK)
    """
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
            kp = P.key_harmonic_prior(g, key_pc, is_minor=is_minor)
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
            if pair_motion is not None and (idx + 1) in pair_motion:
                s_still, p90_fl, max_df, med_df = pair_motion[idx + 1]
            else:
                s_still, p90_fl, max_df, med_df = 0.35, 18.0, 0.5, 0.25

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

            rb_same = 2.40 * s_still if s_still >= 0.15 else 0.0
            rb_chord = 1.20 * s_still if s_still >= 0.15 else 0.0
            if s_still < 0.05 and med_df >= 1.5:
                rb_same = -1.20

            top_b = cands_b[:30]
            top_c = cands_c[:30]
            if abs(rb_same) > 1e-4 or abs(rb_chord) > 1e-4:
                def msg_pass(src_cands, nbr_top):
                    m_nbr = nbr_top[0][0]
                    nbr_info = [
                        (math.exp((nt[0] - m_nbr) / temp), tuple(nt[4]["frets"]), (nt[4]["root_pc"], nt[4]["quality"]))
                        for nt in nbr_top
                    ]
                    out_cands = []
                    for tot, sv, sa, kp, g, best_fg in src_cands:
                        fk = tuple(g["frets"])
                        rq = (g["root_pc"], g["quality"])
                        acc = 0.0
                        for w_n, fk_n, rq_n in nbr_info:
                            if fk_n == fk:
                                acc += w_n * math.exp(rb_same / temp)
                            elif rq_n == rq:
                                acc += w_n * math.exp(rb_chord / temp)
                            else:
                                acc += w_n
                        out_cands.append((tot + temp * math.log(max(acc, 1e-30)), sv, sa, kp, g, best_fg))
                    return out_cands

                results[idx] = P._finalize_candidates(msg_pass(cands_b, top_c), temp=temp)
                results[idx + 1] = P._finalize_candidates(msg_pass(cands_c, top_b), temp=temp)
            else:
                results[idx] = P._finalize_candidates(cands_b, temp=temp)
                results[idx + 1] = P._finalize_candidates(cands_c, temp=temp)
            idx += 2
            continue

        results[idx] = P._finalize_candidates(raw_all[idx], temp=temp)
        idx += 1
    return results


from rebuild_fullneck_ai import gimbal_M, M_3x3
from rollout_marg6_gimbal import fill_poses


def draw_neck_crop_b64(frame_bgr, H_board, wN, w12, hand_f_center=None, target_w=480, target_h=156):
    """Crop cleanly around the neck/hand with labeled fret numbers (0, 3, 5, 7, 9, 12)."""
    im = frame_bgr.copy()

    def b2i(u, v):
        wu = wN + (w12 - wN) * (u / 0.5)
        vec = H_board @ np.array([u, (v - 0.5) * wu, 1.0], dtype=np.float64)
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    xs_all, ys_all = [], []
    for f in range(0, 14):
        u = float(P.uOf(f))
        x0, y0 = b2i(u, -0.45)
        x1, y1 = b2i(u, 1.55)
        xs_all.extend([x0, x1])
        ys_all.extend([y0, y1])

    for f in [0, 3, 5, 7, 9, 12]:
        u_mid = float(P.uOf(max(0.0, f - 0.5))) if f > 0 else float(P.uOf(0.0))
        xt, yt = b2i(u_mid, -0.42)
        if 8 <= xt < im.shape[1] - 18 and 18 <= yt < im.shape[0] - 8:
            col = (80, 220, 255) if f in (3, 5, 7, 9, 12) else (130, 200, 255)
            cv2.putText(im, str(f), (int(xt) - 6, int(yt)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, str(f), (int(xt) - 6, int(yt)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

    x_lo = max(0, int(min(xs_all)) - 20)
    x_hi = min(im.shape[1], int(max(xs_all)) + 25)
    y_lo = max(0, int(min(ys_all)) - 22)
    y_hi = min(im.shape[0], int(max(ys_all)) + 28)

    cw, ch = max(80, x_hi - x_lo), max(60, y_hi - y_lo)
    want_ar = target_w / float(target_h)
    cur_ar = cw / float(ch)
    if cur_ar < want_ar:
        new_cw = int(ch * want_ar)
        pad = (new_cw - cw) // 2
        x_lo = max(0, x_lo - pad)
        x_hi = min(im.shape[1], x_lo + new_cw)
    else:
        new_ch = int(cw / want_ar)
        pad = (new_ch - ch) // 2
        y_lo = max(0, y_lo - pad)
        y_hi = min(im.shape[0], y_lo + new_ch)

    crop = im[y_lo:y_hi, x_lo:x_hi]
    crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 76])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def cut_mp3_b64(src_path, t_start, dur, bitrate="48k"):
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        out_p = tf.name
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, t_start):.3f}",
            "-t", f"{dur:.3f}",
            "-i", src_path,
            "-ac", "1", "-ar", "24000", "-b:a", bitrate,
            out_p,
        ]
        subprocess.run(cmd, check=True)
        raw = open(out_p, "rb").read()
        return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii")
    finally:
        if os.path.exists(out_p):
            os.remove(out_p)


def run_all():
    grips = P.build_playable_grip_dictionary()
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    audio_bank = {}  # key -> {"g100": b64, "g50": b64, "m100": b64, "t0": float, "dur": float}
    items = []

    def ensure_measure_audio(rec_key, rec, m_obj):
        akey = f"{rec_key}_M{m_obj['num']}"
        if akey in audio_bank:
            return akey
        beats_m = m_obj["beats"]
        m_t0 = max(0.0, float(beats_m[0]["t"]) - 0.15)
        m_t1 = float(beats_m[-1]["end"]) + 0.25
        dur = min(3.4, max(1.4, m_t1 - m_t0))
        g100_p = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
        g50_p = g100_p.replace(".mp3", "_50.mp3")
        m100_p = os.path.join(REPO, rec["audio"]["mix"].split("?")[0])
        audio_bank[akey] = {
            "t0": round(m_t0, 3),
            "dur": round(dur, 3),
            "g100": cut_mp3_b64(g100_p, m_t0, dur, "48k"),
            "g50": cut_mp3_b64(g50_p, m_t0 * 2.0, dur * 2.0, "48k"),
            "m100": cut_mp3_b64(m100_p, m_t0, dur, "48k"),
        }
        return akey

    # Process sk1 (canonical), tom1 (gimbaled), tom2 (gimbaled)
    configs = [
        ("sk1", "Skinner", 1, 0, "sk1_full_wilor_cache.json", 9, True),
        ("tom1", "Tom", 0, 0, "tom1_wilor_cache.json", 2, False),
        ("tom2", "Tom", 0, 1, "tom2_wilor_cache.json", 2, False),
    ]

    for tag, song_label, rec_idx, clip_idx, wc_name, key_pc, is_canon in configs:
        rec = recs[rec_idx]
        clip = rec["hdClips"][clip_idx]
        bt = rec["boardTracks"]
        wN, w12 = bt["wNut"], bt["w12"]
        t0, t1, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
        wc = json.load(open(f"{SCR}/{wc_name}"))

        hand_tag = f"{tag}_ai" if is_canon else tag
        hdata = json.load(open(os.path.join(REPO, f"data/hands/{hand_tag}.json")))
        n_frames = len(hdata["f"])
        m_map = {int(m["num"]): m for m in rec["measures"]}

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

        cap_ai = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
        cap_real = cv2.VideoCapture(os.path.join(REPO, clip["src"].split("?")[0]))
        P_fill = fill_poses(clip["p"])

        beat_frames = []
        frames_ai_map = {}
        frames_real_map = {}
        H_ai_map = {}
        H_real_map = {}

        if is_canon:
            H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
            H_inv = np.linalg.inv(H_canon)
            frames_gray = []
            while True:
                ok, fr = cap_ai.read()
                if not ok:
                    break
                frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            for b in all_beats:
                fi = b["fi"]
                kp2d = np.array(wc[str(fi)], dtype=np.float64)
                skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
                beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
                H_ai_map[fi] = H_canon
            neck_band = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
            pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], neck_band, beat_frames)
        else:
            frames_gray_g = {}
            masks_g = {}
            neck_band_g = {}
            uniq_fis = sorted({b["fi"] for b in all_beats})
            for fi in uniq_fis:
                cap_ai.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap_ai.read()
                assert ok
                M = gimbal_M(P_fill[fi], 960, 540)
                H_g = M_3x3(M) @ P.H_from_row(P_fill[fi], wN, w12)
                fr_g = cv2.warpAffine(fr, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                hm_raw = P.decode_mask(hdata["f"][fi]).astype(np.uint8) * 255
                hm_g = cv2.warpAffine(hm_raw, M, (960, 540), flags=cv2.INTER_NEAREST) > 0
                frames_ai_map[fi] = fr_g
                frames_gray_g[fi] = cv2.cvtColor(fr_g, cv2.COLOR_BGR2GRAY)
                masks_g[fi] = hm_g
                neck_band_g[fi] = P.poly_fill_mask(H_g, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
                H_ai_map[fi] = H_g
            for b in all_beats:
                fi = b["fi"]
                kp2d = np.array(wc[str(fi)], dtype=np.float64)
                skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, np.linalg.inv(H_ai_map[fi]), wN, w12)
                beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
            pair_motion = P.compute_boom_chik_stillness(frames_gray_g, masks_g, neck_band_g, beat_frames)

        res_A = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=key_pc, is_minor=False, aud_weight=1.15, pair_motion=pair_motion)
        res_B = solve_sequence_B(grips, beat_frames, aud=aud, key_pc=key_pc, is_minor=False, pair_motion=pair_motion)

        # Collect differing beats (merge held boom+chik pairs that have identical A and identical B)
        diffs_idx = []
        i = 0
        while i < len(all_beats):
            ga = res_A[i][0][0][3]
            gb = res_B[i][0][0][3]
            if tuple(ga["frets"]) != tuple(gb["frets"]):
                # Check if next beat is the paired chik with identical A and B
                merged = False
                if i + 1 < len(all_beats):
                    b0, b1 = all_beats[i], all_beats[i + 1]
                    if b0["role"] == "boom" and b1["role"] == "chik" and b0["m"] == b1["m"] and b0["sub"] == b1["sub"].rstrip("&"):
                        ga1 = res_A[i + 1][0][0][3]
                        gb1 = res_B[i + 1][0][0][3]
                        if tuple(ga1["frets"]) == tuple(ga["frets"]) and tuple(gb1["frets"]) == tuple(gb["frets"]):
                            diffs_idx.append((i, i + 1))
                            i += 2
                            merged = True
                if not merged:
                    diffs_idx.append((i, None))
                    i += 1
            else:
                i += 1

        print(f"\n=== {tag} ({song_label}): {len(diffs_idx)} differing cards across {len(all_beats)} beats ===", flush=True)
        for i0, i1 in diffs_idx:
            b0 = all_beats[i0]
            b1 = all_beats[i1] if i1 is not None else None
            pa, _, _, ga = res_A[i0][0][0]
            pb, _, _, gb = res_B[i0][0][0]
            # Pick representative frame (chik if paired, else b0)
            b_show = b1 if b1 is not None else b0
            fi = b_show["fi"]

            # Load AI frame + Real gimbaled frame
            if fi in frames_ai_map:
                fr_ai = frames_ai_map[fi]
            else:
                cap_ai.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr_ai = cap_ai.read()
                assert ok
            img_ai = draw_neck_crop_b64(fr_ai, H_ai_map[fi], wN, w12)

            # Real video frame warped horizontal via gimbal_M
            real_fi = min(len(P_fill) - 1, fi)
            cap_real.set(cv2.CAP_PROP_POS_FRAMES, real_fi)
            ok_r, fr_real = cap_real.read()
            if ok_r:
                M_r = gimbal_M(P_fill[real_fi], 960, 540)
                H_r = M_3x3(M_r) @ P.H_from_row(P_fill[real_fi], wN, w12)
                fr_real_g = cv2.warpAffine(fr_real, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                img_real = draw_neck_crop_b64(fr_real_g, H_r, wN, w12)
            else:
                img_real = img_ai

            akey = ensure_measure_audio(f"{song_label.lower()}", rec, m_map[b0["m"]])
            a_t0 = audio_bank[akey]["t0"]
            beat_start_rel = max(0.0, b0["t"] - a_t0)
            beat_end_rel = (b1["end"] if b1 else b0["end"]) - a_t0

            same_chord_name = (ga["name"] == gb["name"])
            sub_lbl = f"{b0['sub']}–{b1['sub']}" if b1 else b0["sub"]
            role_lbl = "BOOM+CHIK" if b1 else b0["role"].upper()
            ta = "-".join("x" if x < 0 else str(x) for x in ga["frets"])
            tb = "-".join("x" if x < 0 else str(x) for x in gb["frets"])
            print(f"  [{ 'TWEAK' if same_chord_name else 'CHORD' }] M{b0['m']:2d} {sub_lbl:5s} ({role_lbl:9s}) | A: {ga['name']:7s} {ta:14s} ({pa*100:2.0f}%) vs B: {gb['name']:7s} {tb:14s} ({pb*100:2.0f}%)")

            items.append({
                "id": f"{tag}_m{b0['m']}_{sub_lbl.replace('&','a')}",
                "clip": tag,
                "song": song_label,
                "key": "Key of A" if key_pc == 9 else "Key of D",
                "m": b0["m"],
                "sub": sub_lbl,
                "role": role_lbl,
                "sameChord": same_chord_name,
                "audioKey": akey,
                "beatStart": round(beat_start_rel, 3),
                "beatEnd": round(beat_end_rel, 3),
                "peaks": aud[b_show["fi"]]["peaks_str"],
                "imgReal": img_real,
                "imgAi": img_ai,
                "A": {
                    "name": ga["name"],
                    "frets": [int(x) for x in ga["frets"]],
                    "tab": ta,
                    "prob": round(float(pa) * 100.0, 1),
                },
                "B": {
                    "name": gb["name"],
                    "frets": [int(x) for x in gb["frets"]],
                    "tab": tb,
                    "prob": round(float(pb) * 100.0, 1),
                },
            })

        cap_ai.release()
        cap_real.release()

    payload = {"audio": audio_bank, "items": items}
    out_p = os.path.join(SCR, "ab_widget_payload.json")
    payload_str = json.dumps(payload, separators=(",", ":"))
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(payload_str)
    n_chord = sum(1 for x in items if not x["sameChord"])
    print(f"\nSaved {out_p} ({len(payload_str)/1024:.1f} KB) | {len(items)} total cards ({n_chord} chord changes, {len(items)-n_chord} same-chord voicing tweaks)", flush=True)

    art_html = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")), "voicing_ab_vision_vs_audio.html")
    html_src = open(art_html, "r", encoding="utf-8").read()
    m0 = "/*__AB_DATA__*/"
    m1 = "/*__END_AB_DATA__*/"
    assert m0 in html_src and m1 in html_src, "Placeholder markers missing in HTML!"
    i0 = html_src.index(m0) + len(m0)
    i1 = html_src.index(m1)
    html_out = html_src[:i0] + payload_str + html_src[i1:]
    with open(art_html, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"Injected into {art_html} ({len(html_out)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    run_all()
