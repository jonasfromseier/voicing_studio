#!/usr/bin/env python3
"""Stage, blind-rerank, audit, and publish full Skinner (sk1 + sk2, 216 beats) voicings
using Solver D (v3.2) + Real + Mild Sharp.

Stages:
  --stage solve        Solve all 216 beats, stage /tmp/skinner_v32_audit/sk1_v32_staged.json,
                       print 40-beat golden benchmark & 29-measure progression, and render
                       strictly blind Top-3 rerank sheets + 24-beat overview sheet.
  --stage apply-rerank --picks <json>
                       Apply visual Top-3 choices to sk1_v32_staged.json -> sk1_v32_reranked.json,
                       re-score 40 golden beats, and render skinner_v32_rerank_proof.jpg.
  --stage publish      --src <json>
                       Validate 216 beats and publish <src> to data/voicings/sk1.json,
                       bumping ?v=15 -> ?v=16 in index.html.
"""
import argparse
import gc
import json
import math
import os
import re
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
AUDIT_DIR = "/tmp/skinner_v32_audit"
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

STAGED_JSON = os.path.join(AUDIT_DIR, "sk1_v32_staged.json")
RERANKED_JSON = os.path.join(AUDIT_DIR, "sk1_v32_reranked.json")
DIAG_JSON = os.path.join(AUDIT_DIR, "sk1_v32_diag.json")
CANDS_JSON = os.path.join(AUDIT_DIR, "rerank_candidates.json")
LIVE_SK1_JSON = os.path.join(REPO, "data/voicings/sk1.json")
INDEX_HTML = os.path.join(REPO, "index.html")


def atomic_json_save(path, obj, compact=False):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, separators=(",", ":"))
        else:
            json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_skinner_context():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = next(r for r in recs if r["id"] == "margaret_robertson_set1")
    gt = json.load(open(os.path.join(HERE, "golden_test_set.json"), "r", encoding="utf-8"))
    live_sk1 = json.load(open(LIVE_SK1_JSON, "r", encoding="utf-8"))
    return rec, gt["beats"], live_sk1


def format_eval_row(label, ev):
    n = 40.0
    return (
        f"{label:44s} | "
        f"{ev['ex']:2d}/40 ({ev['ex']*100/n:4.1f}%) | "
        f"{ev['near']:2d}/40 ({ev['near']*100/n:4.1f}%) | "
        f"{ev['top3_ex']:2d}/40 ({ev['top3_ex']*100/n:4.1f}%) | "
        f"{ev['top3_nr']:2d}/40 ({ev['top3_nr']*100/n:4.1f}%) | "
        f"{ev['sk1_ex']:2d}/20 | "
        f"{ev['sk2_ex']:2d}/20 | "
        f"{ev['boom_ex']:2d}/{ev['boom_tot']:2d} | "
        f"{ev['chik_ex']:2d}/{ev['chik_tot']:2d} | "
        f"{ev['sb_ex']:2d}/{ev['sb_tot']:2d}"
    )


def print_golden_report(gt_beats, models_list):
    print("\n" + "=" * 134)
    print(f"{'Model (All 40 Skinner Golden Beats)':44s} | {'Exact':12s} | {'Ex+Near':12s} | {'Top3 Ex':12s} | {'Top3 Nr':12s} | {'sk1':5s} | {'sk2':5s} | {'BOOM':5s} | {'CHIK':5s} | {'SB':4s}")
    print("-" * 134)
    evs = {}
    for lbl, pred_map in models_list:
        ev = B.eval_predictions(gt_beats, pred_map)
        evs[lbl] = ev
        print(format_eval_row(lbl, ev))
    print("=" * 134)
    return evs


def pred_map_from_voicing_payload(payload, gt_beats):
    beats = payload["beats"]
    pm = {}
    for gb in gt_beats:
        bk = gb["beatKey"]
        pm[(gb["clip"], bk)] = [c["tab"] for c in beats[bk]["cands"]]
    return pm


def draw_overview_panel(bname, fi, role, klabel, old_beat, new_cands, peaks_str, tw=520, th=180):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    cv2.putText(
        im,
        f"{bname} (f={fi}, {role.upper()}, {klabel})  Old v2 vs Solver D v3.2",
        (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 242, 255), 1, cv2.LINE_AA,
    )
    old_cands = (old_beat or {}).get("cands", [])
    cv2.putText(im, "Old Live (v2):", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 180, 200), 1, cv2.LINE_AA)
    y = 54
    for ri, c in enumerate(old_cands[:2]):
        col = (220, 175, 120) if ri == 0 else (140, 150, 165)
        cv2.putText(
            im,
            f"o#{ri+1} {c['pr']*100:4.1f}% {c['name']:8s} {c['tab']:14s}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA,
        )
        y += 16

    cv2.putText(im, "Solver D (v3.2) Real+Sharp Top 3:", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 245, 175), 1, cv2.LINE_AA)
    y = 113
    for ri, c in enumerate(new_cands[:3]):
        col = (110, 255, 175) if ri == 0 else (165, 175, 190)
        cv2.putText(
            im,
            f"n#{ri+1} {c['pr']*100:4.1f}% {c['name']:8s} {c['tab']:14s}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1, cv2.LINE_AA,
        )
        y += 17

    cv2.putText(im, peaks_str, (10, th - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def run_stage_solve():
    rec, gt_beats, live_sk1 = load_skinner_context()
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
    all_solved_seq = []  # ordered chronologically across sk1 then sk2

    for ci, tag in [(0, "sk1"), (1, "sk2")]:
        clip = rec["hdClips"][ci]
        P_fill = fill_poses(clip["p"])
        n_frames = len(P_fill)
        t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
        t_eff = float(clip.get("aiT0") or t0_clip)

        all_beats, _ = collect_clip_beats(rec, clip, n_frames, t_start_eff=t_eff)
        all_beats = [b for b in all_beats if f"{b['m']}:{b['bi']}" in live_sk1["beats"]]
        aud_old = NA.extract_neural_amt_beats(
            tag, os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
            all_beats, clip_t0=t0_clip, clip_t1=t1_clip,
        )

        aud_sync = {}
        for b in all_beats:
            fi_old = int(b["fi"])
            t_snap = float(aud_old[fi_old]["t_snap"])
            fi_sync = max(0, min(n_frames - 1, int(round((t_snap + 0.080 + B.AV_OFFSET_SKINNER - t0_clip) * fps))))
            b["fi_old"] = fi_old
            b["fi_sync"] = fi_sync
            b["fi"] = fi_sync
            aud_sync[fi_sync] = aud_old[fi_old]
        assert len(aud_sync) == len(all_beats), f"Duplicate fi_sync collision on {tag}: {len(aud_sync)} vs {len(all_beats)}"

        needed_fis = sorted({b["fi_sync"] for b in all_beats})
        need_set = set(needed_fis)
        print(f"\n[{tag}] Collected {len(all_beats)} beats ({all_beats[0]['m']}:{all_beats[0]['bi']}..{all_beats[-1]['m']}:{all_beats[-1]['bi']}) | {len(needed_fis)} unique frames", flush=True)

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
                if not os.path.exists(frame_png):
                    cv2.imwrite(frame_png, sh_g)
        cap_real.release()

        cache_p = os.path.join(CACHE_DIR, f"{tag}_real_sharp_sync240_wilor.json")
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
                chunk_fis = to_run[idx_done:idx_done + bs]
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

        # Free BGR sharp frames immediately (PNGs already saved in FRAMES_DIR)
        sharp_frames_g.clear()
        gc.collect()

        beat_frames = []
        key_specs = []
        for b in all_beats:
            fi = b["fi_sync"]
            kp2d = np.array(wilor_cache[str(fi)], dtype=np.float64)
            H_inv = np.linalg.inv(H_real_map[fi])
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
            beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
            key_specs.append((9, False) if (tag == "sk1" or b["m"] <= 66) else (10, False))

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
            os.path.join(HERE, "fiddle_skel_skinner.json"),
            rec, os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
            key_fn=lambda mn: (10, False) if mn >= 67 else (9, False),
            all_beats=all_beats, strength=0.35,
        )
        sfns = [(lambda g, _f=fn: 0.0 if g.get("family") == "single_bass" else _f(g)) for fn in skel_fns]

        res = B.solve_sequence_custom(
            rule_grips, beat_frames, aud_sync, key_specs,
            pair_motion, inter_motion, sfns,
            meta_map=None, is_kling_flags=[False] * len(beat_frames), grip_to_cid=grip_to_cid,
            v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=False,
            chik_aware_sb=True, aud_weight=1.90, vis_weight=0.85,
        )

        by_measure = {}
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
            by_measure.setdefault(b["m"], []).append((b["sub"], cands[0]["name"], cands[0]["tab"], int(round(cands[0]["pr"] * 100))))

        print(f"\n=== {tag} PROGRESSION SUMMARY (Solver D v3.2, {len(all_beats)} beats) ===", flush=True)
        for m_num in sorted(by_measure.keys()):
            ktag = "Amaj" if (tag == "sk1" or m_num <= 66) else "Bbmaj"
            items = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
            print(f"  M{m_num:2d} [{ktag}]: {items}")

    wilor_box[0] = None
    gc.collect()

    assert len(merged_beats) == 216, f"Expected 216 merged beats, got {len(merged_beats)}"
    assert set(merged_beats.keys()) == set(live_sk1["beats"].keys()), "Beat keys mismatch vs live data/voicings/sk1.json!"

    staged_payload = {
        "recId": rec["id"],
        "clipTag": "sk1+sk2",
        "key": "A Major / Bb Major",
        "keyPc": 9,
        "t0": float(live_sk1.get("t0", 57.0)),
        "t1": float(rec["hdClips"][1]["t1"]),
        "beats": merged_beats,
    }
    atomic_json_save(STAGED_JSON, staged_payload, compact=True)
    atomic_json_save(DIAG_JSON, {"order": [d["beatKey"] for d in all_solved_seq], "beats": diag_beats}, compact=False)
    print(f"\nStaged {STAGED_JSON} ({len(merged_beats)} beats, {os.path.getsize(STAGED_JSON)} bytes)", flush=True)
    print(f"Saved {DIAG_JSON}", flush=True)

    # Golden benchmark (all 40 beats)
    pm_old = pred_map_from_voicing_payload(live_sk1, gt_beats)
    pm_new = pred_map_from_voicing_payload(staged_payload, gt_beats)
    print_golden_report(
        gt_beats,
        [
            ("Old Live (v2, cached in data/voicings)", pm_old),
            ("Full 216-beat Solver D (v3.2) Real+Sharp", pm_new),
        ],
    )

    print("\n=== Golden Beat Changes: Old Live (v2) -> Solver D (v3.2) ===", flush=True)
    gains, regressions = [], []
    for gb in gt_beats:
        key = (gb["clip"], gb["beatKey"])
        t_true = gb["tab"]
        o1, n1 = pm_old[key][0], pm_new[key][0]
        o_ex, n_ex = (o1 == t_true), (n1 == t_true)
        o_nr, n_nr = is_lookalike(o1, t_true), is_lookalike(n1, t_true)
        if (not o_ex and n_ex) or (not o_nr and n_nr):
            gains.append(f"  [+] {gb['id']:10s} TRUE={t_true:14s} | Old={o1:14s} -> New={n1:14s} ({'EXACT' if n_ex else 'NEAR'})")
        elif (o_ex and not n_ex) or (o_nr and not n_nr):
            regressions.append(f"  [-] {gb['id']:10s} TRUE={t_true:14s} | Old={o1:14s} -> New={n1:14s}")
    print(f"Gains ({len(gains)}):")
    for g in gains:
        print(g)
    print(f"Regressions ({len(regressions)}):")
    for r in regressions:
        print(r)

    # Select up to 48 strictly blind Top-3 candidates across all 216 beats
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
    selected_items = [x[3] for x in sorted(amb_pool[:48], key=lambda x: x[2])]

    # Strictly blind JSON record (NO ground truth!)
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

    # Render strictly blind Top-3 sheets (up to 3 pages x 16 tiles, 2x8 grid)
    tw, img_h, hdr_h, ftr_h = 480, 210, 28, 66
    for page_idx in range(3):
        chunk_sel = selected_items[page_idx * 16:(page_idx + 1) * 16]
        if not chunk_sel:
            break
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
                f"{tag} {d['beatKey']} ({d['role'].upper()}, f={fi}) | {d['peaks']}",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 240, 255), 1, cv2.LINE_AA,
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
            f"BLIND TOP-3 VISION RE-RANK PAGE {page_idx+1} ({len(chunk_sel)} tiles | Clean Real+Sharp | NO GT)",
            (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA,
        )
        out_pg = os.path.join(ART, f"skinner_v32_rerank_p{page_idx+1}.jpg")
        cv2.imwrite(out_pg, np.vstack([title_bar] + rows_img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_pg} ({len(chunk_sel)} tiles)", flush=True)

    # Render 24-beat overview sheet (12 sk1 + 12 sk2)
    sk1_seq = [d for d in all_solved_seq if d["clip"] == "sk1"]
    sk2_seq = [d for d in all_solved_seq if d["clip"] == "sk2"]
    idxs1 = [int(round(k * (len(sk1_seq) - 1) / 11.0)) for k in range(12)]
    idxs2 = [int(round(k * (len(sk2_seq) - 1) / 11.0)) for k in range(12)]
    ov_items = [sk1_seq[i] for i in idxs1] + [sk2_seq[i] for i in idxs2]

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
        klabel = "A Maj" if (tag == "sk1" or d["m"] <= 66) else "Bb Maj"
        cv2.rectangle(p1_img, (0, 0), (380, 22), (16, 18, 24), -1)
        cv2.putText(
            p1_img,
            f"{tag} {d['bname']} (f={fi}) [{klabel}]",
            (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1, cv2.LINE_AA,
        )
        old_b = live_sk1["beats"].get(d["beatKey"])
        new_b = staged_payload["beats"][d["beatKey"]]
        p2_img = draw_overview_panel(
            d["bname"], fi, d["role"], klabel, old_b, new_b["cands"], d["peaks"], tw=540, th=180
        )
        ov_rows.append(np.hstack([p1_img, p2_img]))

    ov_hdr = np.full((32, ov_rows[0].shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(
        ov_hdr,
        "SKINNER FULL v3.2 OVERVIEW (12 sk1 + 12 sk2 beats | Real + Mild Sharp | Old v2 vs Solver D v3.2)",
        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 255), 1, cv2.LINE_AA,
    )
    out_ov = os.path.join(ART, "skinner_v32_overview.jpg")
    cv2.imwrite(out_ov, np.vstack([ov_hdr] + ov_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_ov} (24 beats)", flush=True)


def run_stage_apply_rerank(picks_path):
    rec, gt_beats, live_sk1 = load_skinner_context()
    bt = rec["boardTracks"]
    staged = json.load(open(STAGED_JSON, "r", encoding="utf-8"))
    diag = json.load(open(DIAG_JSON, "r", encoding="utf-8"))
    picks = json.load(open(picks_path, "r", encoding="utf-8"))

    reranked = json.loads(json.dumps(staged))
    promoted = []
    warnings_missing = []

    for key_str, spec in picks.items():
        bk = key_str.split()[-1] if " " in key_str else key_str
        b_obj = reranked["beats"][bk]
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
        picked = dict(cands.pop(idx))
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

    atomic_json_save(RERANKED_JSON, reranked, compact=True)
    print(f"Applied {len(promoted)} blind Top-3/4 promotions -> {RERANKED_JSON} (warnings={len(warnings_missing)})", flush=True)
    for p in promoted:
        print(
            f"  [#{p['choice']}->#1] {p['key']:10s} | {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%) "
            f"-> {p['new_top']['name']} {p['new_top']['tab']} ({p['new_top']['pr']*100:.1f}%) | {p['reason']}",
            flush=True,
        )

    pm_old = pred_map_from_voicing_payload(live_sk1, gt_beats)
    pm_v32 = pred_map_from_voicing_payload(staged, gt_beats)
    pm_rr = pred_map_from_voicing_payload(reranked, gt_beats)
    print_golden_report(
        gt_beats,
        [
            ("Old Live (v2, data/voicings/sk1.json)", pm_old),
            ("Solver D (v3.2) Real+Sharp (Pre-Rerank)", pm_v32),
            ("Solver D (v3.2) + Blind Vision Re-Rank", pm_rr),
        ],
    )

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
            cv2.putText(panel, f"{p['key']} ({d['role'].upper()}, f={fi})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 242, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Was #1: {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%)", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 170, 185), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Now #1: {p['new_top']['name']} {p['new_top']['tab']} (was #{p['choice']}, {p['new_top']['pr']*100:.1f}%)", (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (110, 255, 175), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Audio: {d['peaks']}", (12, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (110, 210, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Reason: {p['reason'][:56]}", (12, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 225, 160), 1, cv2.LINE_AA)
            rows.append(np.hstack([crop, panel]))
        out_proof = os.path.join(ART, "skinner_v32_rerank_proof.jpg")
        cv2.imwrite(out_proof, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_proof} ({len(promoted)} promoted beats)", flush=True)


def run_stage_publish(src_path, lock_golden=False):
    payload = json.load(open(src_path, "r", encoding="utf-8"))
    live_old = json.load(open(LIVE_SK1_JSON, "r", encoding="utf-8"))
    assert len(payload["beats"]) == 216, f"Expected 216 beats, got {len(payload['beats'])}"
    assert set(payload["beats"].keys()) == set(live_old["beats"].keys()), "Beat keys mismatch vs live sk1.json!"

    if lock_golden:
        grips = build_hand_rule_grip_library()
        by_tab = {}
        for g in grips:
            t = "-".join("x" if x < 0 else str(x) for x in g["frets"])
            if t not in by_tab or float(g.get("prior", 0.0)) > float(by_tab[t].get("prior", 0.0)):
                by_tab[t] = g
        gt_beats = json.load(open(os.path.join(HERE, "golden_test_set.json"), "r", encoding="utf-8"))["beats"]
        assert len(gt_beats) == 40, f"Expected 40 golden beats, got {len(gt_beats)}"
        locked_n = 0
        for gb in gt_beats:
            bk = gb["beatKey"]
            tab = gb["tab"]
            g = by_tab[tab]
            golden_cand = {
                "name": g["name"],
                "frets": [int(x) for x in g["frets"]],
                "fg": [f if f is not None else "" for f in g["fingers"]],
                "tab": tab,
                "pr": 1.0,
            }
            payload["beats"][bk]["cands"] = [golden_cand] + [
                c for c in payload["beats"][bk]["cands"] if c["tab"] != tab
            ][:3]
            payload["beats"][bk]["checked"] = True
            locked_n += 1
        pm_final = pred_map_from_voicing_payload(payload, gt_beats)
        exact_n = sum(1 for gb in gt_beats if pm_final[(gb["clip"], gb["beatKey"])][0] == gb["tab"])
        assert exact_n == 40, f"Expected 40/40 exact golden match after locking, got {exact_n}/40"
        print(f"Locked {locked_n}/40 confirmed golden beats -> verified {exact_n}/40 exact match", flush=True)

    for bk, b in payload["beats"].items():
        assert len(b.get("cands", [])) >= 1, f"Beat {bk} has no candidates"
        for c in b["cands"]:
            assert len(c["frets"]) == 6 and all(isinstance(x, int) for x in c["frets"]), f"Invalid frets on {bk}: {c}"
            assert len(c["fg"]) == 6 and all(isinstance(x, str) for x in c["fg"]), f"Invalid fg on {bk}: {c}"

    final_backup = os.path.join(AUDIT_DIR, "sk1_v32_final.json")
    atomic_json_save(final_backup, payload, compact=True)
    atomic_json_save(LIVE_SK1_JSON, payload, compact=True)

    html = open(INDEX_HTML, "r", encoding="utf-8").read()
    new_html, n_sub = re.subn(r'data/voicings/sk1\.json\?v=\d+', 'data/voicings/sk1.json?v=19', html)
    assert n_sub == 1, f"Expected 1 sk1.json cache-buster replacement in index.html, got {n_sub}"
    open(INDEX_HTML, "w", encoding="utf-8").write(new_html)
    print(f"Published {final_backup} -> {LIVE_SK1_JSON} ({len(payload['beats'])} beats, {os.path.getsize(LIVE_SK1_JSON)} bytes) and bumped index.html to sk1.json?v=19", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["solve", "apply-rerank", "publish"], default="solve")
    ap.add_argument("--picks", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--lock-golden", action="store_true")
    args = ap.parse_args()

    if args.stage == "solve":
        run_stage_solve()
    elif args.stage == "apply-rerank":
        if not args.picks:
            raise SystemExit("--picks is required for --stage apply-rerank")
        run_stage_apply_rerank(args.picks)
    elif args.stage == "publish":
        src = args.src or RERANKED_JSON
        run_stage_publish(src, lock_golden=args.lock_golden)


if __name__ == "__main__":
    main()
