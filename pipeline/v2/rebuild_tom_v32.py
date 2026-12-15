#!/usr/bin/env python3
"""Stage, audit, and optionally publish Tom Anderson (tom1 M5..M13 + tom2 M23..M28, 104 beats)
voicings using Solver D (v3.2) + Real + Mild Sharp.

Usage:
  python3 pipeline/v2/rebuild_tom_v32.py --stage solve
  python3 pipeline/v2/rebuild_tom_v32.py --stage publish --src /tmp/tom_v32_audit/tom_v32_staged.json
"""
import argparse
import gc
import json
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
AUDIT_DIR = "/tmp/tom_v32_audit"
FRAMES_DIR = os.path.join(AUDIT_DIR, "frames")
CACHE_DIR = os.path.join(HERE, "cache_v3")
os.makedirs(AUDIT_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

sys.path.insert(0, HERE)
import bench_solver_v3 as B  # noqa: E402
import fiddle_skeleton as FS  # noqa: E402
import neural_amt as NA  # noqa: E402
import poc_grip_solver_sk1 as P  # noqa: E402
from hand_rule_grips import build_hand_rule_grip_library  # noqa: E402
from rebuild_fullneck_ai import M_3x3, gimbal_M  # noqa: E402
from rollout_marg6_gimbal import fill_poses  # noqa: E402
from save_golden_test_set import is_lookalike  # noqa: E402
from solve_sk2_and_tom import collect_clip_beats, draw_panel1_crop, format_sal_peaks  # noqa: E402

STAGED_JSON = os.path.join(AUDIT_DIR, "tom_v32_staged.json")
RERANKED_JSON = os.path.join(AUDIT_DIR, "tom_v32_reranked.json")
DIAG_JSON = os.path.join(AUDIT_DIR, "tom_v32_diag.json")
CANDS_JSON = os.path.join(AUDIT_DIR, "rerank_candidates.json")
LIVE_TOM_JSON = os.path.join(REPO, "data/voicings/tom.json")
INDEX_HTML = os.path.join(REPO, "index.html")
AV_OFFSET_TOM = 0.0


def atomic_json_save(path, obj, compact=False):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, separators=(",", ":"))
        else:
            json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_tom_context():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("[") : raw_js.rindex("]") + 1])
    rec = next(r for r in recs if r["id"] == "tom_anderson_auld_resting_chair")
    live_tom = json.load(open(LIVE_TOM_JSON, "r", encoding="utf-8"))
    overrides = json.load(open(os.path.join(HERE, "visual_audit_overrides.json"), "r", encoding="utf-8"))["tom"]
    return rec, live_tom, overrides


def draw_overview_panel(bname, fi, role, klabel, old_beat, new_cands, peaks_str, tw=540, th=180):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    cv2.putText(
        im,
        f"{bname} (f={fi}, {role.upper()}, {klabel})  Old v2 vs Solver D v3.2",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    old_cands = (old_beat or {}).get("cands", [])
    cv2.putText(im, "Old Live (v2):", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 180, 200), 1, cv2.LINE_AA)
    y = 54
    for ri, c in enumerate(old_cands[:2]):
        col = (220, 175, 120) if ri == 0 else (140, 150, 165)
        cv2.putText(
            im,
            f"o#{ri+1} {c['pr']*100:4.1f}% {c['name']:8s} {c['tab']:14s}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            col,
            1,
            cv2.LINE_AA,
        )
        y += 16

    cv2.putText(im, "Solver D (v3.2) Real+Sharp Top 3:", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 245, 175), 1, cv2.LINE_AA)
    y = 113
    for ri, c in enumerate(new_cands[:3]):
        col = (110, 255, 175) if ri == 0 else (165, 175, 190)
        cv2.putText(
            im,
            f"n#{ri+1} {c['pr']*100:4.1f}% {c['name']:8s} {c['tab']:14s}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            col,
            1,
            cv2.LINE_AA,
        )
        y += 17

    cv2.putText(im, peaks_str, (10, th - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def run_stage_solve():
    rec, live_tom, overrides = load_tom_context()
    bt = rec["boardTracks"]
    wN, w12 = float(bt["wNut"]), float(bt["w12"])

    rule_grips = B.apply_peerie_willie_style_bias_v3(build_hand_rule_grip_library())
    n_sb = sum(1 for g in rule_grips if g.get("family") == "single_bass")
    grip_to_cid = B.build_lookalike_classes(rule_grips)
    n_classes = len(set(grip_to_cid.values()))
    print(f"Grip library: {len(rule_grips)} grips -> {n_classes} lookalike classes (single_bass={n_sb}, chik_aware_sb=True)", flush=True)

    wilor_box = [None]
    parity_box = [False]

    merged_beats = {}
    diag_beats = {}
    all_solved_seq = []

    for ci, tag in [(0, "tom1"), (1, "tom2")]:
        clip = rec["hdClips"][ci]
        P_fill = fill_poses(clip["p"])
        n_frames = len(P_fill)
        t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])

        all_beats, _ = collect_clip_beats(rec, clip, n_frames)
        aud_old = NA.extract_neural_amt_beats(
            tag,
            os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
            all_beats,
            clip_t0=t0_clip,
            clip_t1=t1_clip,
        )

        aud_sync = {}
        for b in all_beats:
            fi_old = int(b["fi"])
            t_snap = float(aud_old[fi_old]["t_snap"])
            fi_sync = max(0, min(n_frames - 1, int(round((t_snap + 0.080 + AV_OFFSET_TOM - t0_clip) * fps))))
            b["fi_old"] = fi_old
            b["fi_sync"] = fi_sync
            b["fi"] = fi_sync
            aud_sync[fi_sync] = aud_old[fi_old]
        assert len(aud_sync) == len(all_beats), f"Duplicate fi_sync collision on {tag}: {len(aud_sync)} vs {len(all_beats)}"

        needed_fis = sorted({b["fi_sync"] for b in all_beats})
        need_set = set(needed_fis)
        print(
            f"\n[{tag}] Collected {len(all_beats)} beats ({all_beats[0]['m']}:{all_beats[0]['bi']}..{all_beats[-1]['m']}:{all_beats[-1]['bi']}) "
            f"| {len(needed_fis)} unique frames",
            flush=True,
        )

        h_real = json.load(open(os.path.join(REPO, f"data/hands/{tag}.json"), "r", encoding="utf-8"))
        raw_masks = h_real["f"]
        valid_idxs = [i for i, polys in enumerate(raw_masks) if polys]

        def get_polys(fi_idx):
            if raw_masks[fi_idx]:
                return raw_masks[fi_idx]
            nearest = min(valid_idxs, key=lambda idx_v: abs(idx_v - fi_idx))
            return raw_masks[nearest]

        cap_real = cv2.VideoCapture(os.path.join(REPO, clip["src"].split("?")[0]))
        already_sharp = bool(clip.get("mildSharpened"))
        sharp_frames_g, gray_dict, masks_g, H_real_map, nb_real = {}, {}, {}, {}, {}
        max_fi = max(need_set)
        for fi in range(max_fi + 1):
            ok_r, fr = cap_real.read()
            assert ok_r, f"Short video read on {tag} frame {fi}"
            if fi in need_set:
                M_r = gimbal_M(P_fill[fi], 960, 540)
                H_r = M_3x3(M_r) @ P.H_from_row(P_fill[fi], wN, w12)
                fr_g = cv2.warpAffine(fr, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                hm_raw = P.decode_mask(get_polys(fi)).astype(np.uint8) * 255
                hm_g = cv2.warpAffine(hm_raw, M_r, (960, 540), flags=cv2.INTER_NEAREST) > 0
                sh_g = fr_g if already_sharp else B.mild_sharpen_bgr(fr_g)
                nb_r = P.poly_fill_mask(H_r, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0

                sharp_frames_g[fi] = sh_g
                gray_dict[fi] = cv2.cvtColor(sh_g, cv2.COLOR_BGR2GRAY)
                masks_g[fi] = hm_g
                H_real_map[fi] = H_r
                nb_real[fi] = nb_r

                frame_png = os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png")
                cv2.imwrite(frame_png, sh_g)
        cap_real.release()

        cache_p = os.path.join(CACHE_DIR, f"{tag}_real_sharp_wilor.json")
        wilor_cache = json.load(open(cache_p, "r", encoding="utf-8")) if os.path.exists(cache_p) else {}
        to_run = [fi for fi in needed_fis if str(fi) not in wilor_cache]
        print(f"[{tag}:real_sharp] WiLoR hits={len(needed_fis)-len(to_run)} | to_run={len(to_run)}", flush=True)
        if to_run:
            if wilor_box[0] is None:
                wilor_box[0] = B.load_wilor()
            model = wilor_box[0]
            bs = 2 if B.mem_avail_gb() < 1.8 else 4
            idx_done = 0
            while idx_done < len(to_run):
                chunk_fis = to_run[idx_done : idx_done + bs]
                chunk_imgs = [sharp_frames_g[fi] for fi in chunk_fis]
                chunk_bbs = []
                for fi in chunk_fis:
                    nc = P.poly_fill_mask(H_real_map[fi], None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0
                    chunk_bbs.append(P.hand_bbox_from_frame(masks_g[fi], nc))
                do_par = not parity_box[0]
                kp_list = B.run_wilor_2d_batch(model, chunk_imgs, chunk_bbs, verify_first_parity=do_par)
                if do_par:
                    parity_box[0] = True
                for fi, kp2d in zip(chunk_fis, kp_list):
                    assert np.isfinite(kp2d).all(), f"NaN WiLoR kp2d for {tag} fi={fi}"
                    wilor_cache[str(fi)] = kp2d.tolist()
                idx_done += len(chunk_fis)
                if idx_done % 12 < len(chunk_fis) or idx_done == len(to_run):
                    print(f"  [{tag}:real_sharp] {idx_done}/{len(to_run)} (f={chunk_fis[-1]})", flush=True)
                    atomic_json_save(cache_p, wilor_cache, compact=True)
        else:
            atomic_json_save(cache_p, wilor_cache, compact=True)

        sharp_frames_g.clear()
        gc.collect()

        beat_frames = []
        key_specs = [(2, False)] * len(all_beats)  # Tom Anderson is in D Major
        for b in all_beats:
            fi = b["fi_sync"]
            kp2d = np.array(wilor_cache[str(fi)], dtype=np.float64)
            H_inv = np.linalg.inv(H_real_map[fi])
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
            beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))

        pair_motion = P.compute_boom_chik_stillness(gray_dict, masks_g, nb_real, beat_frames)
        inter_motion = P.compute_inter_beat_motion(gray_dict, masks_g, nb_real, beat_frames)
        n_hold = sum(1 for v in pair_motion.values() if v[0] >= 0.50)
        n_move = sum(1 for v in pair_motion.values() if v[0] < 0.15)
        print(f"[{tag}] Motion gate: {len(pair_motion)} pairs | HOLD={n_hold}, SOFT={len(pair_motion)-n_hold-n_move}, MOVE={n_move}", flush=True)

        gray_dict.clear()
        masks_g.clear()
        nb_real.clear()
        gc.collect()

        _, skel_fns = FS.get_clip_skeleton_bias_fns(
            os.path.join(HERE, "fiddle_skel_tom.json"),
            rec,
            os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
            key_fn=lambda mn: (2, False),
            all_beats=all_beats,
            strength=0.35,
        )
        sfns = [(lambda g, _f=fn: 0.0 if g.get("family") == "single_bass" else _f(g)) for fn in skel_fns]

        res = B.solve_sequence_custom(
            rule_grips,
            beat_frames,
            aud_sync,
            key_specs,
            pair_motion,
            inter_motion,
            sfns,
            meta_map=None,
            is_kling_flags=[False] * len(beat_frames),
            grip_to_cid=grip_to_cid,
            v3_key_mode=True,
            use_struck_audio=True,
            use_lookalike=True,
            use_coarse_pos=False,
            chik_aware_sb=True,
            aud_weight=1.90,
            vis_weight=0.85,
        )

        by_measure = {}
        old_by_measure = {}
        for idx, b in enumerate(all_beats):
            rk, _, _ = res[idx]
            fi = b["fi_sync"]
            bk = f"{b['m']}:{b['bi']}"
            peaks = aud_sync[fi].get("peaks_str") or format_sal_peaks(aud_sync[fi])
            cands = []
            for pr, sv, sa, g in rk[:4]:
                cands.append({
                    "name": g["name"],
                    "frets": [int(x) for x in g["frets"]],
                    "fg": [f if f is not None else "" for f in g["fingers"]],
                    "tab": "-".join("x" if x < 0 else str(x) for x in g["frets"]),
                    "pr": round(float(pr), 3),
                })
            entry = {
                "m": b["m"],
                "bi": b["bi"],
                "sub": b["sub"],
                "role": b["role"],
                "fi": fi,
                "t": round(b["t"], 3),
                "end": round(b["end"], 3),
                "peaks": peaks,
                "cands": cands,
            }
            merged_beats[bk] = entry

            p1 = float(rk[0][0])
            s1 = float(rk[0][3]["tot"])
            s2 = float(rk[1][3]["tot"]) if len(rk) > 1 else s1 - 10.0
            margin = s1 - s2
            skel_json = {
                fk: {
                    "px": [round(float(beat_frames[idx][3][fk]["px"][0]), 2), round(float(beat_frames[idx][3][fk]["px"][1]), 2)],
                    "bgr": [int(x) for x in beat_frames[idx][3][fk]["bgr"]],
                }
                for fk, _, _ in P.FINGERS
            }
            diag_entry = {
                "clip": tag,
                "beatKey": bk,
                "m": b["m"],
                "bi": b["bi"],
                "sub": b["sub"],
                "role": b["role"],
                "bname": b["bname"],
                "fi_sync": fi,
                "peaks": peaks,
                "p1": round(p1, 4),
                "margin": round(margin, 4),
                "H_r": H_real_map[fi].tolist(),
                "skel": skel_json,
                "top4": [
                    {
                        "rank": j + 1,
                        "name": g["name"],
                        "tab": "-".join("x" if x < 0 else str(x) for x in g["frets"]),
                        "pr": round(float(pr), 4),
                        "sv": round(float(sv_j), 3),
                        "sa": round(float(sa_j), 3),
                        "tot": round(float(g["tot"]), 3),
                    }
                    for j, (pr, sv_j, sa_j, g) in enumerate(rk[:4])
                ],
            }
            diag_beats[bk] = diag_entry
            all_solved_seq.append(diag_entry)

            old_c0 = live_tom["beats"][bk]["cands"][0]
            old_by_measure.setdefault(b["m"], []).append((b["sub"], old_c0["name"], old_c0["tab"]))
            by_measure.setdefault(b["m"], []).append((b["sub"], cands[0]["name"], cands[0]["tab"], int(round(cands[0]["pr"] * 100))))

        print(f"\n=== {tag} PROGRESSION COMPARISON (Old Live v2 -> Solver D v3.2 Real+Sharp, D Major) ===", flush=True)
        for m_num in sorted(by_measure.keys()):
            old_str = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab in old_by_measure[m_num])
            new_str = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
            print(f"  M{m_num:2d} OLD: {old_str}")
            print(f"  M{m_num:2d} NEW: {new_str}")

    wilor_box[0] = None
    gc.collect()

    assert len(merged_beats) == 104, f"Expected 104 merged beats, got {len(merged_beats)}"
    assert set(merged_beats.keys()) == set(live_tom["beats"].keys()), "Beat keys mismatch vs live data/voicings/tom.json!"

    staged_payload = {
        "recId": rec["id"],
        "clipTag": "tom1+tom2",
        "key": "D Major",
        "keyPc": 2,
        "t0": float(rec["hdClips"][0]["t0"]),
        "t1": float(rec["hdClips"][1]["t1"]),
        "beats": merged_beats,
    }
    atomic_json_save(STAGED_JSON, staged_payload, compact=True)
    atomic_json_save(DIAG_JSON, {"order": [d["beatKey"] for d in all_solved_seq], "beats": diag_beats}, compact=False)
    print(f"\nStaged {STAGED_JSON} ({len(merged_beats)} beats, {os.path.getsize(STAGED_JSON)} bytes)", flush=True)

    # Agreement vs Old Live Top-1 across all 104 beats
    n_same_tab = 0
    n_same_near = 0
    n_same_name = 0
    changed_seq = []
    for d in all_solved_seq:
        bk = d["beatKey"]
        old_c0 = live_tom["beats"][bk]["cands"][0]
        new_c0 = merged_beats[bk]["cands"][0]
        if old_c0["tab"] == new_c0["tab"]:
            n_same_tab += 1
        else:
            changed_seq.append(d)
        if is_lookalike(old_c0["tab"], new_c0["tab"]):
            n_same_near += 1
        if old_c0["name"] == new_c0["name"]:
            n_same_name += 1
    print(f"\nAll 104 Tom Beats Old Live vs Solver D v3.2: same_tab={n_same_tab}/104 | near={n_same_near}/104 | same_name={n_same_name}/104 | changed={len(changed_seq)}")

    # Agreement on the 26 visually audited Tom overrides
    ov_ex = ov_nr = ov_t3ex = ov_t3nr = 0
    ov_diffs = []
    for bk, spec in sorted(overrides.items(), key=lambda kv: (int(kv[0].split(":")[0]), int(kv[0].split(":")[1]))):
        want_tab = spec["tab"]
        want_name = spec["name"]
        cands = merged_beats[bk]["cands"]
        got_tab = cands[0]["tab"]
        got_name = cands[0]["name"]
        tabs3 = [c["tab"] for c in cands[:3]]
        is_ex = got_tab == want_tab
        is_nr = is_lookalike(got_tab, want_tab)
        is_t3ex = want_tab in tabs3
        is_t3nr = any(is_lookalike(t, want_tab) for t in tabs3)
        ov_ex += int(is_ex)
        ov_nr += int(is_nr)
        ov_t3ex += int(is_t3ex)
        ov_t3nr += int(is_t3nr)
        tag_s = "EXACT" if is_ex else ("NEAR" if is_nr else ("TOP3" if is_t3ex else "MISS"))
        ov_diffs.append(f"  [{tag_s:5s}] {bk:5s} | Audited={want_name:7s} {want_tab:14s} | New={got_name:7s} {got_tab:14s} ({cands[0]['pr']*100:.1f}%) | top3={tabs3}")
    n_ov = len(overrides)
    print(f"\n=== Audited Tom Overrides ({n_ov} beats): Exact={ov_ex}/{n_ov} ({ov_ex*100/n_ov:.1f}%) | Ex+Near={ov_nr}/{n_ov} ({ov_nr*100/n_ov:.1f}%) | Top3Ex={ov_t3ex}/{n_ov} | Top3Nr={ov_t3nr}/{n_ov} ===")
    for line in ov_diffs:
        print(line)

    # Explicit user-verified anchor check: M12, M13, M28
    print("\n=== User-Verified Anchor Check ===")
    for m_chk, desc in [(12, "M12 expected ~ G | F#7 | G/D | A7"), (13, "M13 expected ~ D | D7/A - D/F# | Em6"), (28, "M28 expected ~ final D")]:
        bks = sorted([k for k in merged_beats if int(k.split(":")[0]) == m_chk], key=lambda k: int(k.split(":")[1]))
        line_items = " | ".join(f"{merged_beats[bk]['sub']}:{merged_beats[bk]['cands'][0]['name']}({merged_beats[bk]['cands'][0]['tab']})" for bk in bks)
        print(f"  M{m_chk} ({desc}):\n    -> {line_items}")

    # Overview contact sheet: prioritize changed beats + anchor beats (M12, M13, M24..M28), up to 24 rows
    anchor_bks = ["12:0", "12:2", "12:4", "12:6", "13:0", "13:2", "13:4", "24:0", "25:0", "26:0", "27:0", "28:2"]
    chosen_bks = [d["beatKey"] for d in changed_seq]
    for abk in anchor_bks:
        if abk not in chosen_bks and abk in diag_beats:
            chosen_bks.append(abk)
    if len(chosen_bks) > 24:
        # Keep anchors + evenly spaced subset of changed beats so total <= 24
        anchor_set = [bk for bk in anchor_bks if bk in diag_beats]
        rem_slots = max(0, 24 - len(anchor_set))
        other_changed = [d["beatKey"] for d in changed_seq if d["beatKey"] not in anchor_set]
        if len(other_changed) > rem_slots and rem_slots > 0:
            idxs = [int(round(k * (len(other_changed) - 1) / max(1, rem_slots - 1))) for k in range(rem_slots)]
            other_changed = [other_changed[i] for i in idxs]
        chosen_bks = anchor_set + other_changed[:rem_slots]

    chosen_set = set(chosen_bks)
    ov_items = [d for d in all_solved_seq if d["beatKey"] in chosen_set]

    ov_rows = []
    for d in ov_items:
        tag = d["clip"]
        fi = d["fi_sync"]
        fr = cv2.imread(os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png"))
        H_mat = np.array(d["H_r"], dtype=np.float64)
        skel_pts = {
            fk: {"px": np.array(v["px"], dtype=np.float64), "bgr": tuple(v["bgr"])}
            for fk, v in d["skel"].items()
        }
        p1_img = draw_panel1_crop(fr, skel_pts, bt, H_mat, x_lo=100, x_hi=920, tw=380, th=180)
        cv2.rectangle(p1_img, (0, 0), (380, 22), (16, 18, 24), -1)
        cv2.putText(
            p1_img,
            f"{tag} {d['bname']} (f={fi}) [D Maj]",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        old_b = live_tom["beats"].get(d["beatKey"])
        new_b = staged_payload["beats"][d["beatKey"]]
        p2_img = draw_overview_panel(
            d["bname"], fi, d["role"], "D Maj", old_b, new_b["cands"], d["peaks"], tw=540, th=180
        )
        ov_rows.append(np.hstack([p1_img, p2_img]))

    ov_hdr = np.full((32, ov_rows[0].shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(
        ov_hdr,
        f"TOM ANDERSON v3.2 OVERVIEW ({len(ov_items)} beats: changed={len(changed_seq)} | Real + Mild Sharp | Old v2 vs Solver D v3.2)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    out_ov = os.path.join(ART, "tom_v32_real_sharp_overview.jpg")
    cv2.imwrite(out_ov, np.vstack([ov_hdr] + ov_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_ov} ({len(ov_items)} beats)", flush=True)

    # Select up to 32 strictly blind uncertain beats across tom1+tom2 (p1 < 0.65 or margin < 1.20)
    amb_pool = []
    for pos_i, d in enumerate(all_solved_seq):
        top4 = d["top4"]
        if len(top4) < 2:
            continue
        diff_top = (top4[0]["name"] != top4[1]["name"] or top4[0]["tab"] != top4[1]["tab"])
        if len(top4) >= 3:
            diff_top = diff_top or (top4[0]["name"] != top4[2]["name"] or top4[0]["tab"] != top4[2]["tab"])
        if not diff_top:
            continue
        if d["p1"] < 0.65 or d["margin"] < 1.20:
            amb_pool.append((d["margin"], -d["p1"], pos_i, d))

    amb_pool.sort(key=lambda x: (x[0], x[1], x[2]))
    selected_items = [x[3] for x in sorted(amb_pool[:32], key=lambda x: x[2])]

    blind_cands = [
        {
            "key": f"{d['clip']} {d['beatKey']}",
            "clip": d["clip"],
            "beatKey": d["beatKey"],
            "m": d["m"],
            "bi": d["bi"],
            "role": d["role"],
            "fi": d["fi_sync"],
            "peaks": d["peaks"],
            "p1": d["p1"],
            "margin": d["margin"],
            "top3": [{"idx": t["rank"], "name": t["name"], "tab": t["tab"], "pr": t["pr"]} for t in d["top4"][:3]],
        }
        for d in selected_items
    ]
    atomic_json_save(CANDS_JSON, blind_cands, compact=False)
    print(f"\nSelected {len(selected_items)} strictly blind uncertain beats (out of {len(amb_pool)} qualifying) -> {CANDS_JSON}", flush=True)

    tw, img_h, hdr_h, ftr_h = 480, 210, 28, 66
    n_pages = max(0, (len(selected_items) + 15) // 16)
    for page_idx in range(n_pages):
        chunk_sel = selected_items[page_idx * 16:(page_idx + 1) * 16]
        tiles = []
        for d in chunk_sel:
            tag = d["clip"]
            fi = d["fi_sync"]
            fr = cv2.imread(os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png"))
            H_mat = np.array(d["H_r"], dtype=np.float64)
            crop = B.draw_clean_neck_crop(fr, bt, H_mat, x_lo=100, x_hi=920, tw=tw, th=img_h)

            hdr = np.full((hdr_h, tw, 3), (24, 28, 36), np.uint8)
            cv2.putText(
                hdr,
                f"{tag} {d['beatKey']} ({d['role'].upper()}, D Maj, f={fi}) | {d['peaks']}",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (230, 240, 255), 1, cv2.LINE_AA,
            )
            ftr = np.full((ftr_h, tw, 3), (20, 23, 30), np.uint8)
            for j, c in enumerate(d["top4"][:3]):
                line = f"[{j+1}] {c['name']:10s} {c['tab']:14s} ({c['pr']*100:4.1f}%)"
                cv2.putText(ftr, line, (10, 18 + j * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 250), 1, cv2.LINE_AA)
            tiles.append(np.vstack([hdr, crop, ftr]))

        if len(tiles) % 2 == 1:
            tiles.append(np.full((hdr_h + img_h + ftr_h, tw, 3), (18, 20, 25), np.uint8))

        rows_img = []
        for r in range(0, len(tiles), 2):
            gap = np.full((tiles[r].shape[0], 10, 3), (14, 16, 20), np.uint8)
            rows_img.append(np.hstack([tiles[r], gap, tiles[r + 1]]))
        title_bar = np.full((34, rows_img[0].shape[1], 3), (16, 18, 24), np.uint8)
        cv2.putText(
            title_bar,
            f"TOM ANDERSON BLIND TOP-3 RERANK P{page_idx+1} ({len(chunk_sel)} tiles | Clean Real+Sharp)",
            (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA,
        )
        out_pg = os.path.join(ART, f"tom_v32_rerank_p{page_idx+1}.jpg")
        cv2.imwrite(out_pg, np.vstack([title_bar] + rows_img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_pg} ({len(chunk_sel)} tiles)", flush=True)


def run_stage_apply_rerank(picks_path, base_src=STAGED_JSON):
    rec, _, overrides = load_tom_context()
    bt = rec["boardTracks"]
    payload = json.load(open(base_src, "r", encoding="utf-8"))
    diag = json.load(open(DIAG_JSON, "r", encoding="utf-8"))
    picks = json.load(open(picks_path, "r", encoding="utf-8"))

    promoted = []
    warnings_missing = []

    for key_str, spec in picks.items():
        bk = key_str.split(None, 1)[1] if " " in key_str else key_str
        b_obj = payload["beats"][bk]
        cands = b_obj["cands"]

        reason = ""
        idx = None
        if isinstance(spec, dict):
            reason = str(spec.get("reason", ""))
            if "tab" in spec or "tabs" in spec:
                targets = [spec["tab"]] if "tab" in spec else list(spec["tabs"])
                cands_tabs = [c["tab"] for c in cands]
                for tgt in targets:
                    if tgt in cands_tabs:
                        idx = cands_tabs.index(tgt)
                        break
                if idx is None:
                    msg = f"{key_str} targets {targets} not in top4: {[(c['name'], c['tab']) for c in cands]}"
                    print(f"[WARN] {msg}", flush=True)
                    warnings_missing.append(msg)
                    continue
                if idx == 0:
                    print(f"[ALREADY #1] {key_str:10s} -> {cands[0]['name']} {cands[0]['tab']} ({cands[0]['pr']*100:.1f}%)", flush=True)
                    continue
            else:
                choice = int(spec["pick"])
                if choice not in (1, 2, 3, 4):
                    raise ValueError(f"Invalid pick {choice} for {key_str}")
                if choice == 1:
                    print(f"[ALREADY #1] {key_str:10s} -> {cands[0]['name']} {cands[0]['tab']}", flush=True)
                    continue
                if choice > len(cands):
                    raise ValueError(f"Pick {choice} out of range for {key_str} (len={len(cands)})")
                idx = choice - 1
        else:
            choice = int(spec)
            if choice not in (1, 2, 3, 4):
                raise ValueError(f"Invalid pick {choice} for {key_str}")
            if choice == 1:
                continue
            if choice > len(cands):
                raise ValueError(f"Pick {choice} out of range for {key_str} (len={len(cands)})")
            idx = choice - 1

        old_top = dict(cands[0])
        picked = cands.pop(idx)
        picked = dict(picked)
        picked["pr"] = round(max(float(picked.get("pr", 0.0)), float(old_top.get("pr", 0.0)) + 0.01), 3)
        cands.insert(0, picked)
        promoted.append({
            "key": key_str,
            "beatKey": bk,
            "choice": idx + 1,
            "old_top": old_top,
            "new_top": picked,
            "reason": reason,
        })

    atomic_json_save(RERANKED_JSON, payload, compact=True)
    print(f"Applied {len(promoted)} blind Top-3/4 promotions on Tom -> {RERANKED_JSON} (warnings={len(warnings_missing)})", flush=True)
    for p in promoted:
        print(
            f"  [#{p['choice']}->#1] {p['key']:10s} | {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%) "
            f"-> {p['new_top']['name']} {p['new_top']['tab']} ({p['new_top']['pr']*100:.1f}%) | {p['reason']}",
            flush=True,
        )

    ov_ex = ov_nr = ov_t3ex = ov_t3nr = 0
    for bk, spec in sorted(overrides.items(), key=lambda kv: (int(kv[0].split(":")[0]), int(kv[0].split(":")[1]))):
        want_tab = spec["tab"]
        cands = payload["beats"][bk]["cands"]
        got_tab = cands[0]["tab"]
        tabs3 = [c["tab"] for c in cands[:3]]
        ov_ex += int(got_tab == want_tab)
        ov_nr += int(is_lookalike(got_tab, want_tab))
        ov_t3ex += int(want_tab in tabs3)
        ov_t3nr += int(any(is_lookalike(t, want_tab) for t in tabs3))
    n_ov = len(overrides)
    print(f"\n=== Post-Rerank Audited Tom Overrides ({n_ov} beats): Exact={ov_ex}/{n_ov} ({ov_ex*100/n_ov:.1f}%) | Ex+Near={ov_nr}/{n_ov} ({ov_nr*100/n_ov:.1f}%) | Top3Ex={ov_t3ex}/{n_ov} | Top3Nr={ov_t3nr}/{n_ov} ===", flush=True)
    for m_chk, desc in [(12, "M12 expected ~ G | F#7 | G/D | A7"), (13, "M13 expected ~ D | D7/A - D/F# | Em6"), (28, "M28 expected ~ final D")]:
        bks = sorted([k for k in payload["beats"] if int(k.split(":")[0]) == m_chk], key=lambda k: int(k.split(":")[1]))
        line_items = " | ".join(f"{payload['beats'][bk]['sub']}:{payload['beats'][bk]['cands'][0]['name']}({payload['beats'][bk]['cands'][0]['tab']})" for bk in bks)
        print(f"  M{m_chk} ({desc}):\n    -> {line_items}", flush=True)

    if promoted:
        rows = []
        tw, th = 440, 195
        for p in promoted:
            d = diag["beats"][p["beatKey"]]
            tag, fi = d["clip"], d["fi_sync"]
            fr = cv2.imread(os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png"))
            H_mat = np.array(d["H_r"], dtype=np.float64)
            crop = B.draw_clean_neck_crop(fr, bt, H_mat, x_lo=100, x_hi=920, tw=tw, th=th)
            panel = np.full((th, 500, 3), (20, 23, 30), np.uint8)
            cv2.putText(panel, f"{p['key']} ({d['role'].upper()}, D Maj, f={fi})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 242, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Was #1: {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%)", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (160, 170, 185), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Now #1: {p['new_top']['name']} {p['new_top']['tab']} (was #{p['choice']}, {p['new_top']['pr']*100:.1f}%)", (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 255, 175), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Audio: {d['peaks']}", (12, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 210, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Reason: {p['reason'][:56]}", (12, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 225, 160), 1, cv2.LINE_AA)
            rows.append(np.hstack([crop, panel]))
        out_proof = os.path.join(ART, "tom_v32_rerank_proof.jpg")
        cv2.imwrite(out_proof, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_proof} ({len(promoted)} promoted beats)", flush=True)


def run_stage_publish(src_path):
    payload = json.load(open(src_path, "r", encoding="utf-8"))
    live_old = json.load(open(LIVE_TOM_JSON, "r", encoding="utf-8"))
    assert len(payload["beats"]) == 104, f"Expected 104 beats, got {len(payload['beats'])}"
    assert set(payload["beats"].keys()) == set(live_old["beats"].keys()), "Beat keys mismatch vs live tom.json!"

    for bk, b in payload["beats"].items():
        assert len(b.get("cands", [])) >= 1, f"Beat {bk} has no candidates"
        for c in b["cands"]:
            assert len(c["frets"]) == 6 and all(isinstance(x, int) for x in c["frets"]), f"Invalid frets on {bk}: {c}"
            assert len(c["fg"]) == 6 and all(isinstance(x, str) for x in c["fg"]), f"Invalid fg on {bk}: {c}"

    atomic_json_save(LIVE_TOM_JSON, payload, compact=True)
    html = open(INDEX_HTML, "r", encoding="utf-8").read()
    new_html, n_sub = re.subn(r"data/voicings/tom\.json\?v=\d+", "data/voicings/tom.json?v=14", html)
    assert n_sub == 1, f"Expected 1 tom.json cache-buster replacement in index.html, got {n_sub}"
    open(INDEX_HTML, "w", encoding="utf-8").write(new_html)
    print(f"Published {src_path} -> {LIVE_TOM_JSON} ({len(payload['beats'])} beats) and bumped index.html to tom.json?v=14", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["solve", "apply-rerank", "publish"], default="solve")
    ap.add_argument("--picks", default=None)
    ap.add_argument("--src", default=STAGED_JSON)
    args = ap.parse_args()

    if args.stage == "solve":
        run_stage_solve()
    elif args.stage == "apply-rerank":
        if not args.picks:
            raise SystemExit("--picks is required for --stage apply-rerank")
        run_stage_apply_rerank(args.picks, base_src=args.src)
    elif args.stage == "publish":
        run_stage_publish(args.src)


if __name__ == "__main__":
    main()
