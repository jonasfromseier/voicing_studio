#!/usr/bin/env python3
"""Stage, blind-rerank, audit, and publish voicings for the remaining 5 Peerie Willie
HD close-up windows across Margaret Robertson Set 2 (tj), Reels (r1a+r1b+r2), and
Three-Jig Set (jig) using Solver D (v3.2) + Real + Mild Sharp.

Stages:
  --stage solve        Precompute AMT, fiddle skeletons, and Real+Mild Sharp WiLoR
                       caches; solve all 5 clips; stage JSONs in /tmp/marg_remaining_v32/;
                       print diagnostics & bar-by-bar progressions; and render overview +
                       strictly blind Top-3 rerank sheets.
  --stage apply-rerank --picks <json>
                       Apply visual Top-3 choices to staged JSONs -> *_reranked.json
                       and render marg_v32_rerank_proof.jpg.
  --stage publish      Validate and copy finalized JSONs -> data/voicings/{tj,reels,jigs}.json.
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
INDEX_HTML = os.path.join(REPO, "index.html")
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
AUDIT_DIR = "/tmp/marg_remaining_v32"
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
from solve_sk2_and_tom import draw_panel1_crop, format_sal_peaks  # noqa: E402

AV_OFFSET_MARGARET = -0.240  # verified 6-frame VHS offset across 25 Nov 1999 tape

DIAG_JSON = os.path.join(AUDIT_DIR, "diag_all5.json")
CANDS_JSON = os.path.join(AUDIT_DIR, "rerank_candidates.json")

PC_SHORT = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _key_fn_tj(mn):
    return (9, False)


def _key_fn_reels(mn):
    return (7, False) if 23 <= mn <= 41 else (2, False)


def _key_fn_jigs(mn):
    return (9, False) if mn <= 17 else (2, False)


GROUPS = {
    "tj": {
        "rec_idx": 1,
        "rec_id": "margaret_robertson_set2",
        "clipTag": "tj",
        "key": "A Major",
        "keyPc": 9,
        "t0": 51.5,
        "t1": 70.0,
        "skel_cache": os.path.join(HERE, "fiddle_skel_tj.json"),
        "key_fn": _key_fn_tj,
        "clips": [(0, "tj")],
        "staged": os.path.join(AUDIT_DIR, "tj_staged.json"),
        "reranked": os.path.join(AUDIT_DIR, "tj_reranked.json"),
        "live": os.path.join(REPO, "data/voicings/tj.json"),
    },
    "reels": {
        "rec_idx": 2,
        "rec_id": "margaret_robertson_reels",
        "clipTag": "r1a+r1b+r2",
        "key": "D Major / G Major",
        "keyPc": 2,
        "t0": 33.0,
        "t1": 161.5,
        "skel_cache": os.path.join(HERE, "fiddle_skel_reels.json"),
        "key_fn": _key_fn_reels,
        "clips": [(0, "r1a"), (1, "r1b"), (2, "r2")],
        "staged": os.path.join(AUDIT_DIR, "reels_staged.json"),
        "reranked": os.path.join(AUDIT_DIR, "reels_reranked.json"),
        "live": os.path.join(REPO, "data/voicings/reels.json"),
    },
    "jigs": {
        "rec_idx": 3,
        "rec_id": "margaret_robertson_jigs",
        "clipTag": "jig",
        "key": "D Major",
        "keyPc": 2,
        "t0": 101.5,
        "t1": 115.5,
        "skel_cache": os.path.join(HERE, "fiddle_skel_jigs.json"),
        "key_fn": _key_fn_jigs,
        "clips": [(0, "jig")],
        "staged": os.path.join(AUDIT_DIR, "jigs_staged.json"),
        "reranked": os.path.join(AUDIT_DIR, "jigs_reranked.json"),
        "live": os.path.join(REPO, "data/voicings/jigs.json"),
    },
}

CLIP_TO_GROUP = {
    tag: gname
    for gname, gcfg in GROUPS.items()
    for _, tag in gcfg["clips"]
}


def atomic_json_save(path, obj, compact=False):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, separators=(",", ":"))
        else:
            json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_recordings():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    return json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])


def key_label(key_pc, is_minor):
    nm = PC_SHORT[key_pc % 12]
    return f"{nm} Min" if is_minor else f"{nm} Maj"


def key_short(key_pc, is_minor):
    nm = PC_SHORT[key_pc % 12]
    return f"{nm}min" if is_minor else f"{nm}maj"


def collect_clip_beats_safe(rec, clip, n_frames):
    """Schema-tolerant beat collector handling both rec 0..3 (role/sub/end)
    and rec 4 (type/lbl, missing end), keeping only beats starting inside clip.
    """
    t0_clip = float(clip["t0"])
    t1_clip = float(clip["t1"])
    fps = float(clip.get("fps", 25))
    beats = []
    seen_fis = {}
    for m in rec["measures"]:
        m_beats = m.get("beats", [])
        for bi, b in enumerate(m_beats):
            bt = float(b["t"])
            if "end" in b:
                end = float(b["end"])
            elif bi + 1 < len(m_beats):
                end = float(m_beats[bi + 1]["t"])
            else:
                end = float(m["end"])
            role = str(b.get("role") or b.get("type") or ("chik" if bi % 2 else "boom")).lower()
            sub = str(b.get("sub") or b.get("lbl") or f"{bi // 2 + 1}{'&' if bi % 2 else ''}")
            b_dur = min(0.32, max(0.08, end - bt))
            mid = bt + 0.5 * b_dur
            if bt >= t0_clip - 0.01 and mid <= t1_clip:
                fi = max(0, min(n_frames - 1, int(round((mid - t0_clip) * fps))))
                bname = f"M{m['num']} {sub} {role.upper()}"
                beats.append({
                    "m": int(m["num"]),
                    "bi": int(bi),
                    "sub": sub,
                    "role": role,
                    "bname": bname,
                    "t": bt,
                    "end": end,
                    "fi": fi,
                })
                seen_fis[fi] = bname
    return beats, seen_fis


def draw_overview_panel(d, tw=560, th=185):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    m_tag = d["motion_tag"]
    m_col = (110, 240, 175) if m_tag == "HOLD" else ((240, 200, 110) if m_tag == "SOFT" else (240, 130, 130))
    cv2.putText(
        im,
        f"{d['clip']} {d['bname']} (f={d['fi_sync']}, {d['key_label']})",
        (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        im,
        f"[{m_tag}]",
        (tw - 70, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, m_col, 1, cv2.LINE_AA,
    )
    cv2.putText(
        im,
        "Solver D (v3.2) Real+Sharp Top 4:",
        (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 245, 175), 1, cv2.LINE_AA,
    )
    y = 58
    for c in d["top4"][:4]:
        is_top = (c["rank"] == 1)
        is_sb = (c.get("family") == "single_bass")
        col = ((255, 220, 110) if is_sb else (110, 255, 175)) if is_top else (170, 180, 195)
        line = (
            f"#{c['rank']} {c['pr']*100:4.1f}% {c['name']:8s} {c['tab']:14s} "
            f"[v{c['sv']:+.1f} a{c['sa']:+.1f} k{c['kp']:+.1f}]"
        )
        cv2.putText(im, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        y += 22

    if d.get("motion_info") is not None:
        s_st, flow, mx_df, md_df = d["motion_info"]
        cv2.putText(
            im,
            f"motion: s_still={s_st:.2f} flow={flow:.1f}px med_df={md_df:.2f} max_df={mx_df:.2f}",
            (10, th - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (175, 185, 200), 1, cv2.LINE_AA,
        )
    cv2.putText(im, d["peaks"], (10, th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def render_overview_sheet(out_path, title, items, bt):
    ov_rows = []
    for d in items:
        tag = d["clip"]
        fi = d["fi_sync"]
        fr = cv2.imread(os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png"))
        assert fr is not None, f"Missing saved frame for {tag} f={fi}"
        H_mat = np.array(d["H_r"], dtype=np.float64)
        skel_pts = {
            fk: {"px": np.array(v["px"], dtype=np.float64), "bgr": tuple(v["bgr"])}
            for fk, v in d["skel"].items()
        }
        p1_img = draw_panel1_crop(fr, skel_pts, bt, H_mat, x_lo=100, x_hi=920, tw=380, th=185)
        cv2.rectangle(p1_img, (0, 0), (380, 22), (16, 18, 24), -1)
        cv2.putText(
            p1_img,
            f"{tag} {d['bname']} (f={fi}) [{d['key_label']}] [{d['motion_tag']}]",
            (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA,
        )
        p2_img = draw_overview_panel(d, tw=560, th=185)
        ov_rows.append(np.hstack([p1_img, p2_img]))

    ov_hdr = np.full((34, ov_rows[0].shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(ov_hdr, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 242, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([ov_hdr] + ov_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_path} ({len(items)} beats)", flush=True)


def evenly_spaced(seq, k):
    if len(seq) <= k:
        return list(seq)
    idxs = [int(round(i * (len(seq) - 1) / float(k - 1))) for i in range(k)]
    return [seq[i] for i in idxs]


def run_stage_solve():
    recs = load_recordings()
    rule_grips = B.apply_peerie_willie_style_bias_v3(build_hand_rule_grip_library())
    n_sb = sum(1 for g in rule_grips if g.get("family") == "single_bass")
    grip_to_cid = B.build_lookalike_classes(rule_grips)
    n_classes = len(set(grip_to_cid.values()))
    print(f"Grip library: {len(rule_grips)} grips -> {n_classes} lookalike classes (single_bass={n_sb}, chik_aware_sb=True)", flush=True)

    wilor_box = [None]
    parity_box = [False]

    all_solved_seq = []
    diag_beats = {}
    group_payloads = {}
    bt_by_group = {}
    collisions_mid = []

    for gname, gcfg in GROUPS.items():
        rec = next(r for r in recs if r["id"] == gcfg["rec_id"])
        assert rec["id"] == gcfg["rec_id"], f"Recording mismatch: {rec['id']} != {gcfg['rec_id']}"
        bt = rec["boardTracks"]
        bt_by_group[gname] = bt
        wN, w12 = float(bt["wNut"]), float(bt["w12"])
        guitar_mp3 = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
        violin_mp3 = os.path.join(REPO, rec["audio"]["violin"].split("?")[0])
        key_fn = gcfg["key_fn"]

        merged_beats = {}

        for ci, tag in gcfg["clips"]:
            clip = rec["hdClips"][ci]
            already_sharp = bool(clip.get("mildSharpened"))
            assert already_sharp, f"Expected mildSharpened=True on {tag}"

            src_path = os.path.join(REPO, clip["src"].split("?")[0])
            P_fill = fill_poses(clip["p"])
            n_frames = len(P_fill)
            t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])

            h_real = json.load(open(os.path.join(REPO, f"data/hands/{tag}.json"), "r", encoding="utf-8"))
            raw_masks = h_real["f"]
            assert len(raw_masks) == n_frames, f"{tag}: mask frames {len(raw_masks)} != pose frames {n_frames}"

            all_beats, _ = collect_clip_beats_safe(rec, clip, n_frames)
            aud_old = NA.extract_neural_amt_beats(
                tag, guitar_mp3, all_beats, clip_t0=t0_clip, clip_t1=t1_clip,
            )

            aud_sync = {}
            used_fis = set()
            for b in all_beats:
                fi_old = int(b["fi"])
                t_snap = float(aud_old[fi_old]["t_snap"])
                fi_raw = max(0, min(n_frames - 1, int(round((t_snap + 0.080 + AV_OFFSET_MARGARET - t0_clip) * fps))))
                fi_sync = fi_raw
                if fi_sync in used_fis:
                    for step in range(1, n_frames):
                        cp, cm = fi_raw + step, fi_raw - step
                        if cp < n_frames and cp not in used_fis:
                            fi_sync = cp
                            break
                        if cm >= 0 and cm not in used_fis:
                            fi_sync = cm
                            break
                    msg = f"{tag} {b['bname']} fi_sync collision at {fi_raw} -> {fi_sync}"
                    print(f"[WARN] {msg}", flush=True)
                    if fi_raw not in (0, n_frames - 1):
                        collisions_mid.append(msg)
                used_fis.add(fi_sync)
                b["fi_old"] = fi_old
                b["fi_sync"] = fi_sync
                b["fi"] = fi_sync
                aud_sync[fi_sync] = aud_old[fi_old]
            assert len(aud_sync) == len(all_beats), f"Duplicate fi_sync collision on {tag}: {len(aud_sync)} vs {len(all_beats)}"

            needed_fis = sorted({b["fi_sync"] for b in all_beats})
            need_set = set(needed_fis)
            print(
                f"\n[{tag}] Collected {len(all_beats)} beats "
                f"({all_beats[0]['m']}:{all_beats[0]['bi']}..{all_beats[-1]['m']}:{all_beats[-1]['bi']}) "
                f"| {len(needed_fis)} unique frames | mildSharpened={already_sharp}",
                flush=True,
            )

            valid_idxs = [i for i, polys in enumerate(raw_masks) if polys]
            assert valid_idxs, f"No valid hand masks in data/hands/{tag}.json"

            def get_polys(fi_idx):
                if raw_masks[fi_idx]:
                    return raw_masks[fi_idx]
                nearest = min(valid_idxs, key=lambda idx_v: abs(idx_v - fi_idx))
                return raw_masks[nearest]

            cap_real = cv2.VideoCapture(src_path)
            n_vid = int(cap_real.get(cv2.CAP_PROP_FRAME_COUNT))
            assert n_vid == n_frames, f"{tag}: video frames {n_vid} != pose frames {n_frames}"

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
                key_specs.append(key_fn(b["m"]))

            pair_motion = P.compute_boom_chik_stillness(gray_dict, masks_g, nb_real, beat_frames)
            inter_motion = P.compute_inter_beat_motion(gray_dict, masks_g, nb_real, beat_frames)
            n_hold = sum(1 for v in pair_motion.values() if v[0] >= 0.50)
            n_move = sum(1 for v in pair_motion.values() if v[0] < 0.15)
            n_soft = len(pair_motion) - n_hold - n_move
            print(
                f"[{tag}] Motion gate: {len(pair_motion)} pairs | HOLD={n_hold}, SOFT={n_soft}, MOVE={n_move}",
                flush=True,
            )

            gray_dict.clear()
            masks_g.clear()
            nb_real.clear()
            gc.collect()

            _, skel_fns = FS.get_clip_skeleton_bias_fns(
                gcfg["skel_cache"], rec, violin_mp3,
                key_fn=key_fn, all_beats=all_beats, strength=0.35,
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
            probs_top1 = []
            n_sb_top1 = 0
            n_boom_tot = 0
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
                probs_top1.append(float(rk[0][0]))
                if b["role"] == "boom":
                    n_boom_tot += 1
                    if rk[0][3].get("family") == "single_bass":
                        n_sb_top1 += 1

                merged_beats[bk] = {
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

                # Determine motion status (use chik pair_motion for chik, next chik for paired boom, else inter_motion)
                m_info = pair_motion.get(idx)
                if m_info is None and idx + 1 in pair_motion and b["role"] == "boom":
                    m_info = pair_motion.get(idx + 1)
                if m_info is None:
                    m_info = inter_motion.get(idx)
                if m_info is not None:
                    s_st = float(m_info[0])
                    m_tag = "HOLD" if s_st >= 0.50 else ("SOFT" if s_st >= 0.15 else "MOVE")
                    m_tuple = [round(float(x), 3) for x in m_info]
                else:
                    m_tag = "SOFT"
                    m_tuple = None

                p1 = float(rk[0][0])
                s1 = float(rk[0][3]["tot"])
                s2 = float(rk[1][3]["tot"]) if len(rk) > 1 else s1 - 10.0
                margin = s1 - s2
                kp_i, im_i = key_specs[idx]
                skel_json = {
                    fk: {
                        "px": [round(float(beat_frames[idx][3][fk]["px"][0]), 2), round(float(beat_frames[idx][3][fk]["px"][1]), 2)],
                        "bgr": [int(x) for x in beat_frames[idx][3][fk]["bgr"]],
                    }
                    for fk, _, _ in P.FINGERS
                }
                diag_entry = {
                    "group": gname,
                    "clip": tag,
                    "beatKey": bk,
                    "m": b["m"],
                    "bi": b["bi"],
                    "sub": b["sub"],
                    "role": b["role"],
                    "bname": b["bname"],
                    "fi_sync": fi,
                    "key_label": key_label(kp_i, im_i),
                    "key_short": key_short(kp_i, im_i),
                    "motion_tag": m_tag,
                    "motion_info": m_tuple,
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
                            "family": g.get("family", ""),
                            "pr": round(float(pr), 4),
                            "sv": round(float(sv_j), 3),
                            "sa": round(float(sa_j), 3),
                            "kp": round(float(g.get("kp", 0.0)), 3),
                            "tot": round(float(g["tot"]), 3),
                        }
                        for j, (pr, sv_j, sa_j, g) in enumerate(rk[:4])
                    ],
                }
                diag_key = f"{tag} {bk}"
                diag_beats[diag_key] = diag_entry
                all_solved_seq.append(diag_entry)
                by_measure.setdefault(b["m"], []).append((b["sub"], cands[0]["name"], cands[0]["tab"], int(round(cands[0]["pr"] * 100))))

            mean_p1 = float(np.mean(probs_top1)) if probs_top1 else 0.0
            print(
                f"[{tag}] Summary stats: single_bass={n_sb_top1}/{n_boom_tot} BOOMs "
                f"({(100.0*n_sb_top1/max(1,n_boom_tot)):.1f}%) | mean Top-1 pr={mean_p1*100:.1f}%",
                flush=True,
            )
            print(f"\n=== {tag} PROGRESSION SUMMARY (Solver D v3.2, {len(all_beats)} beats) ===", flush=True)
            for m_num in sorted(by_measure.keys()):
                kp_m, im_m = key_fn(m_num)
                ktag = key_short(kp_m, im_m)
                items = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
                print(f"  M{m_num:2d} [{ktag}]: {items}", flush=True)

        payload = {
            "recId": gcfg["rec_id"],
            "clipTag": gcfg["clipTag"],
            "key": gcfg["key"],
            "keyPc": gcfg["keyPc"],
            "t0": gcfg["t0"],
            "t1": gcfg["t1"],
            "beats": merged_beats,
        }
        group_payloads[gname] = payload
        atomic_json_save(gcfg["staged"], payload, compact=True)
        print(f"\nStaged {gcfg['staged']} ({len(merged_beats)} beats, {os.path.getsize(gcfg['staged'])} bytes)", flush=True)

    wilor_box[0] = None
    gc.collect()

    atomic_json_save(
        DIAG_JSON,
        {"order": [f"{d['clip']} {d['beatKey']}" for d in all_solved_seq], "beats": diag_beats},
        compact=False,
    )
    print(f"Saved {DIAG_JSON} ({len(all_solved_seq)} total beats across 5 clips)", flush=True)
    if collisions_mid:
        print(f"[WARN] Non-edge fi_sync collisions ({len(collisions_mid)}): {collisions_mid}", flush=True)

    # Overview sheets: tj (12), reels (20 = 6 r1a + 6 r1b + 8 r2), jig (12)
    tj_seq = [d for d in all_solved_seq if d["clip"] == "tj"]
    r1a_seq = [d for d in all_solved_seq if d["clip"] == "r1a"]
    r1b_seq = [d for d in all_solved_seq if d["clip"] == "r1b"]
    r2_seq = [d for d in all_solved_seq if d["clip"] == "r2"]
    jig_seq = [d for d in all_solved_seq if d["clip"] == "jig"]

    render_overview_sheet(
        os.path.join(ART, "marg_v32_overview_tj.jpg"),
        "MARGARET SET 2 (tj) v3.2 OVERVIEW (12 beats | A Major | Real + Mild Sharp)",
        evenly_spaced(tj_seq, 12),
        bt_by_group["tj"],
    )
    render_overview_sheet(
        os.path.join(ART, "marg_v32_overview_reels.jpg"),
        "MARGARET REELS (r1a + r1b + r2) v3.2 OVERVIEW (20 beats | D->G->D | Real + Mild Sharp)",
        evenly_spaced(r1a_seq, 6) + evenly_spaced(r1b_seq, 6) + evenly_spaced(r2_seq, 8),
        bt_by_group["reels"],
    )
    render_overview_sheet(
        os.path.join(ART, "marg_v32_overview_jig.jpg"),
        "MARGARET JIGS (jig) v3.2 OVERVIEW (12 beats | D Major | Real + Mild Sharp)",
        evenly_spaced(jig_seq, 12),
        bt_by_group["jigs"],
    )

    # Select up to 64 strictly blind uncertain beats across all 5 clips (p1 < 0.65 or margin < 1.20)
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
    selected_items = [x[3] for x in sorted(amb_pool[:64], key=lambda x: x[2])]

    blind_cands = [
        {
            "key": f"{d['clip']} {d['beatKey']}",
            "group": d["group"],
            "clip": d["clip"],
            "beatKey": d["beatKey"],
            "m": d["m"],
            "bi": d["bi"],
            "role": d["role"],
            "key_label": d["key_label"],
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
            bt = bt_by_group[d["group"]]
            crop = B.draw_clean_neck_crop(fr, bt, H_mat, x_lo=100, x_hi=920, tw=tw, th=img_h)

            hdr = np.full((hdr_h, tw, 3), (24, 28, 36), np.uint8)
            cv2.putText(
                hdr,
                f"{tag} {d['beatKey']} ({d['role'].upper()}, {d['key_short']}, f={fi}) | {d['peaks']}",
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
            f"MARG REMAINING BLIND TOP-3 RERANK P{page_idx+1} ({len(chunk_sel)} tiles | Clean Real+Sharp)",
            (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA,
        )
        out_pg = os.path.join(ART, f"marg_v32_rerank_p{page_idx+1}.jpg")
        cv2.imwrite(out_pg, np.vstack([title_bar] + rows_img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_pg} ({len(chunk_sel)} tiles)", flush=True)


def run_stage_apply_rerank(picks_path):
    recs = load_recordings()
    diag = json.load(open(DIAG_JSON, "r", encoding="utf-8"))
    picks = json.load(open(picks_path, "r", encoding="utf-8"))

    staged_map = {
        gname: json.load(open(gcfg["staged"], "r", encoding="utf-8"))
        for gname, gcfg in GROUPS.items()
    }
    promoted = []
    warnings_missing = []

    for key_str, spec in picks.items():
        if " " not in key_str:
            raise ValueError(f"Expected '<clip> <beatKey>' format for pick key, got {key_str}")
        tag, bk = key_str.split(None, 1)
        gname = CLIP_TO_GROUP[tag]
        b_obj = staged_map[gname]["beats"][bk]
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
            "group": gname,
            "beatKey": bk,
            "choice": idx + 1,
            "old_top": old_top,
            "new_top": picked,
            "reason": reason,
        })

    for gname, gcfg in GROUPS.items():
        atomic_json_save(gcfg["reranked"], staged_map[gname], compact=True)
    print(f"Applied {len(promoted)} blind Top-3/4 promotions across tj/reels/jigs (warnings={len(warnings_missing)})", flush=True)
    for p in promoted:
        print(
            f"  [#{p['choice']}->#1] {p['key']:10s} | {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%) "
            f"-> {p['new_top']['name']} {p['new_top']['tab']} ({p['new_top']['pr']*100:.1f}%) | {p['reason']}",
            flush=True,
        )

    if promoted:
        rows = []
        tw, th = 440, 195
        for p in promoted:
            d = diag["beats"][p["key"]]
            tag, fi = d["clip"], d["fi_sync"]
            fr = cv2.imread(os.path.join(FRAMES_DIR, f"{tag}_f{fi}.png"))
            bt = next(r for r in recs if r["id"] == GROUPS[p["group"]]["rec_id"])["boardTracks"]
            H_mat = np.array(d["H_r"], dtype=np.float64)
            crop = B.draw_clean_neck_crop(fr, bt, H_mat, x_lo=100, x_hi=920, tw=tw, th=th)
            panel = np.full((th, 500, 3), (20, 23, 30), np.uint8)
            cv2.putText(panel, f"{p['key']} ({d['role'].upper()}, {d['key_short']}, f={fi})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 242, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Was #1: {p['old_top']['name']} {p['old_top']['tab']} ({p['old_top']['pr']*100:.1f}%)", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (160, 170, 185), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Now #1: {p['new_top']['name']} {p['new_top']['tab']} (was #{p['choice']}, {p['new_top']['pr']*100:.1f}%)", (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 255, 175), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Audio: {d['peaks']}", (12, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 210, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Reason: {p['reason'][:56]}", (12, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 225, 160), 1, cv2.LINE_AA)
            rows.append(np.hstack([crop, panel]))
        out_proof = os.path.join(ART, "marg_v32_rerank_proof.jpg")
        cv2.imwrite(out_proof, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {out_proof} ({len(promoted)} promoted beats)", flush=True)


def run_stage_publish(use_staged=False):
    os.makedirs(os.path.join(REPO, "data/voicings"), exist_ok=True)
    for gname, gcfg in GROUPS.items():
        src = gcfg["staged"] if (use_staged or not os.path.exists(gcfg["reranked"])) else gcfg["reranked"]
        payload = json.load(open(src, "r", encoding="utf-8"))
        assert payload["recId"] == gcfg["rec_id"]
        assert len(payload["beats"]) > 0
        for bk, b in payload["beats"].items():
            assert len(b.get("cands", [])) >= 1, f"{gname} {bk}: missing cands"
            for c in b["cands"]:
                assert len(c["frets"]) == 6 and all(isinstance(x, int) for x in c["frets"]), f"Invalid frets {gname} {bk}: {c}"
                assert len(c["fg"]) == 6 and all(isinstance(x, str) for x in c["fg"]), f"Invalid fg {gname} {bk}: {c}"
        atomic_json_save(gcfg["live"], payload, compact=True)
        print(
            f"Published {src} -> {gcfg['live']} ({len(payload['beats'])} beats, {os.path.getsize(gcfg['live'])} bytes)",
            flush=True,
        )


    html = open(INDEX_HTML, "r", encoding="utf-8").read()
    for fname in ("tj.json", "reels.json", "jigs.json"):
        html, n_sub = re.subn(rf"data/voicings/{re.escape(fname)}\?v=\d+", f"data/voicings/{fname}?v=2", html)
        assert n_sub == 1, f"Expected 1 {fname} cache-buster replacement in index.html, got {n_sub}"
    open(INDEX_HTML, "w", encoding="utf-8").write(html)
    print("Bumped index.html to tj.json?v=2, reels.json?v=2, jigs.json?v=2", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["solve", "apply-rerank", "publish"], default="solve")
    ap.add_argument("--picks", default=None)
    ap.add_argument("--use-staged", action="store_true")
    args = ap.parse_args()

    if args.stage == "solve":
        run_stage_solve()
    elif args.stage == "apply-rerank":
        if not args.picks:
            raise SystemExit("--picks is required for --stage apply-rerank")
        run_stage_apply_rerank(args.picks)
    elif args.stage == "publish":
        run_stage_publish(use_staged=args.use_staged)


if __name__ == "__main__":
    main()
