"""UT-Austin Visual Guitar Hand & Chord-Shape Golden Evaluation Benchmark.

Uses clips 18..23 (62 unique chord shapes: 7 open + 55 open/movable barre chords
from fret 0 to fret 10) from jacksonlightfoot/guitar-transcription-dataset.

Stage 1 (--build-cache): runs single-process WiLoR on all 62 frames and caches
raw kp2d + homography + GT labels to /tmp/ut_guitar/ut_wilor_cache.json (~2.5 min).
Stage 2 (--eval): runs instant (<2s) quantitative evaluation of:
  (A) Raw WiLoR 3D finger-to-fretboard accuracy & bias (df, dv, is_flat, on_board, pairwise >1-fret)
  (B) Vision-only chord-shape solver accuracy (score_grip_vision_detail, zero audio, zero key prior)
"""
import os

import argparse, json, math, os, sys, time, zipfile
import cv2
import numpy as np
import torch

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
SCRATCH = f"{ART}/scratch"
sys.path.insert(0, SCRATCH)

from poc_grip_solver_sk1 import (
    WILOR_DIR, OPEN_MIDI, STR_V, NOTE_NAMES, FINGERS, FINGER_JOINTS,
    build_playable_grip_dictionary, run_wilor_2d, extract_wilor_skeleton,
    score_grip_vision_detail, solve_frame, _pairwise_rel_fret_score,
)

ZIP_PATH = "/tmp/ut_guitar/dataset.zip"
QUADS_PATH = "/tmp/ut_guitar/ut_eval_quads.json"
CACHE_PATH = "/tmp/ut_guitar/ut_wilor_cache.json"

CLIP_META = {
    18: ("Open Chords", None),
    19: ("E-form Major", ""),
    20: ("A-form Maj7", "maj7"),
    21: ("A-form Minor", "m"),
    22: ("E-form Minor", "m"),
    23: ("A-form Dom7", "7"),
}


def uOf(f):
    return 1.0 - 2.0 ** (-f / 12.0)


def H_from_quad(quad, f_left=20.35, w_nut=43.0 / 648.0, w_12=54.0 / 648.0):
    uL = uOf(f_left)
    wL = w_nut + (w_12 - w_nut) * (uL / 0.5)
    src = np.array([
        [uL, -0.5 * wL],
        [uL,  0.5 * wL],
        [0.0,  0.5 * w_nut],
        [0.0, -0.5 * w_nut],
    ], dtype=np.float64)
    H, _ = cv2.findHomography(src, np.array(quad, dtype=np.float64))
    return H, w_nut, w_12


def detect_hand_bbox_960(fr_960, quad_960):
    """Tight leak-free fretting hand bbox anchored strictly to skin pixels overlapping the fretboard."""
    H_im, W_im = fr_960.shape[:2]
    neck_mask = np.zeros((H_im, W_im), np.uint8)
    cv2.fillPoly(neck_mask, [quad_960.astype(np.int32)], 255)
    x_f15 = int(quad_960[:, 0].min() + 0.22 * (quad_960[:, 0].max() - quad_960[:, 0].min()))
    neck_mask[:, :x_f15] = 0
    neck_band = cv2.dilate(neck_mask, np.ones((19, 11), np.uint8))

    ycrcb = cv2.cvtColor(fr_960, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(fr_960, cv2.COLOR_BGR2HSV)
    Cr, Cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    H_c, S_c, V_c = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    skin = (
        (Cr >= 136) & (Cr <= 168) &
        (Cb >= 85) & (Cb <= 126) &
        ((H_c <= 22) | (H_c >= 170)) &
        (S_c >= 35) & (S_c <= 160) &
        (V_c >= 48) & (V_c <= 225) &
        (neck_band > 0)
    ).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    ys, xs = np.where(skin > 0)
    if len(xs) < 40:
        cx = int(0.75 * quad_960[:, 0].max() + 0.25 * quad_960[:, 0].min())
        cy = int(0.5 * (quad_960[:, 1].min() + quad_960[:, 1].max()))
        return [cx - 55, cy - 35, cx + 55, cy + 75]
    x_med = float(np.median(xs))
    keep = np.abs(xs - x_med) <= 68
    xs, ys = xs[keep], ys[keep]
    x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
    y0 = int(np.percentile(ys, 2))
    cx = 0.5 * (x0 + x1)
    w = max(86.0, (x1 - x0) + 28.0)
    return [
        int(max(0, cx - 0.5 * w)),
        int(max(0, y0 - 12)),
        int(min(W_im - 1, cx + 0.5 * w)),
        int(min(H_im - 1, y0 + 96)),
    ]


def decode_gt_chord(cid, lab):
    """Decode UT-Austin 4x3 finger label into canonical chord metadata (root_pc, quality, name, base_fret, frets)."""
    # lab[i] = [state, fret, string(6=E6..1=e1)] for finger i in [0..3] => ("1".."4")
    # Convert to 6-string fretted map + chord identity
    if cid == 18:
        # 7 open chords in clip 18
        sig = tuple((st, f, s) for st, f, s in lab if st > 0)
        OPEN_MAP = {
            ((1, 2, 4), (1, 2, 3), (1, 2, 2)): (9, "", "A", 2, [-1, 0, 2, 2, 2, 0]),
            ((1, 1, 2), (1, 2, 4), (1, 2, 3)): (9, "m", "Am", 1, [-1, 0, 2, 2, 1, 0]),
            ((1, 2, 3), (1, 2, 1), (1, 3, 2)): (2, "", "D", 2, [-1, -1, 0, 2, 3, 2]),
            ((1, 2, 5), (1, 3, 6), (1, 3, 1)): (7, "", "G", 2, [3, 2, 0, 0, 0, 3]),
            ((1, 2, 4), (1, 2, 2)):            (9, "7", "A7", 2, [-1, 0, 2, 0, 2, 0]),
            ((1, 1, 3), (1, 2, 4), (1, 2, 2)): (9, "maj7", "Amaj7", 1, [-1, 0, 2, 1, 2, 0]),
            ((1, 2, 5), (1, 2, 4)):            (4, "m", "Em", 2, [0, 2, 2, 0, 0, 0]),
        }
        root_pc, qual, name, base_f, frets = OPEN_MAP[sig]
        return {
            "root_pc": root_pc, "quality": qual, "name": name,
            "base_fret": base_f, "is_barre": False, "frets": frets,
        }

    # Clips 19..23: open (r=0) + barre (r=1..10)
    is_barre = (lab[0][0] == 2)
    r = int(lab[0][1]) if is_barre else 0
    if cid == 19:  # E-form Major
        root_pc = (OPEN_MIDI[0] + r) % 12
        qual = ""
        frets = [r, r + 2, r + 2, r + 1, r, r]
    elif cid == 20:  # A-form Maj7
        root_pc = (OPEN_MIDI[1] + r) % 12
        qual = "maj7"
        frets = [-1, r, r + 2, r + 1, r + 2, r]
    elif cid == 21:  # A-form Minor
        root_pc = (OPEN_MIDI[1] + r) % 12
        qual = "m"
        frets = [-1, r, r + 2, r + 2, r + 1, r]
    elif cid == 22:  # E-form Minor
        root_pc = (OPEN_MIDI[0] + r) % 12
        qual = "m"
        frets = [r, r + 2, r + 2, r, r, r]
    elif cid == 23:  # A-form Dom7
        root_pc = (OPEN_MIDI[1] + r) % 12
        qual = "7"
        frets = [-1, r, r + 2, r, r + 2, r]
    else:
        raise ValueError(cid)

    pos_f = [f for f in frets if f > 0]
    return {
        "root_pc": root_pc,
        "quality": qual,
        "name": NOTE_NAMES[root_pc] + qual,
        "base_fret": min(pos_f),
        "barre_fret": r if is_barre else 0,
        "is_barre": is_barre,
        "frets": frets,
    }


def build_cache():
    torch.set_num_threads(2)
    from wilor_mini.models.wilor import WiLor
    items = json.load(open(QUADS_PATH))

    existing = {}
    if os.path.exists(CACHE_PATH):
        for rec in json.load(open(CACHE_PATH)):
            existing[(rec["cid"], rec["fi"])] = rec
        print(f"Resuming from {len(existing)}/{len(items)} cached frames")

    model = None
    if len(existing) < len(items):
        print("Loading WiLoR model + pretrained checkpoint (CPU, 2 threads)...")
        model = WiLor(
            mano_model_path=os.path.join(WILOR_DIR, "MANO_RIGHT_clean.pkl"),
            mano_mean_path=os.path.join(WILOR_DIR, "mano_mean_params.npz"),
            focal_length=5000,
            image_size=256,
        )
        ckpt = torch.load(os.path.join(WILOR_DIR, "wilor_final.ckpt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.eval()

    results = []
    t_start = time.time()
    n_new = 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for idx, it in enumerate(items):
            key = (it["cid"], it["fi"])
            if key in existing:
                results.append(existing[key])
                continue
            im = cv2.imdecode(
                np.frombuffer(z.read(f"tablature_dataset/tablature_dataset/tablature_frames/{it['cid']}_{it['fi']}.png"), np.uint8),
                cv2.IMREAD_COLOR,
            )
            fr = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
            quad_960 = np.array(it["quad"], dtype=np.float64) * 0.5
            bbox = detect_hand_bbox_960(fr, quad_960)
            kp2d = run_wilor_2d(model, fr, bbox)
            gt = decode_gt_chord(it["cid"], it["label"])
            rec = {
                "cid": it["cid"],
                "fi": it["fi"],
                "label": it["label"],
                "gt": gt,
                "quad_960": quad_960.tolist(),
                "bbox": bbox,
                "kp2d": kp2d.tolist(),
            }
            results.append(rec)
            n_new += 1
            if n_new % 10 == 0 or idx == len(items) - 1:
                with open(CACHE_PATH, "w") as f:
                    json.dump(results, f)
                el = time.time() - t_start
                print(f"  [{len(results)}/{len(items)}] c{it['cid']} f{it['fi']} ({gt['name']}) | {el:.1f}s ({el/max(1,n_new):.2f}s/fr)", flush=True)

    with open(CACHE_PATH, "w") as f:
        json.dump(results, f)
    print(f"Cache complete: {len(results)} frames saved to {CACHE_PATH}")
    render_wilor_check(results)


def render_wilor_check(results):
    """Render 12-panel visual check of WiLoR 21-joint skeletons + GT targets on UT-Austin frames."""
    idxs = [0, 3, 6, 7, 17, 18, 28, 29, 39, 40, 50, 61]
    panels = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        for idx in idxs:
            if idx >= len(results):
                continue
            rec = results[idx]
            im = cv2.imdecode(
                np.frombuffer(z.read(f"tablature_dataset/tablature_dataset/tablature_frames/{rec['cid']}_{rec['fi']}.png"), np.uint8),
                cv2.IMREAD_COLOR,
            )
            fr = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
            q = np.array(rec["quad_960"], dtype=np.float64)
            H, wN, w12 = H_from_quad(q)
            kp = np.array(rec["kp2d"], dtype=np.float64)
            vis = fr.copy()
            # Draw fret wires 0..14
            for f in range(0, 15):
                uf = uOf(f); wf = wN + (w12 - wN) * (uf / 0.5)
                p0 = cv2.perspectiveTransform(np.array([[[uf, -0.5 * wf]]]), H)[0, 0]
                p1 = cv2.perspectiveTransform(np.array([[[uf,  0.5 * wf]]]), H)[0, 0]
                cv2.line(vis, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 200, 0) if f in (0, 3, 5, 7, 9, 12) else (0, 120, 160), 1)
            # Draw GT finger circles (white hollow ring)
            for j, (st, f_gt, s_ut) in enumerate(rec["label"]):
                if st == 1:
                    s_idx = 6 - s_ut  # 6->0(E6)..1->5(e1)
                    uf = uOf(f_gt - 0.5)
                    wf = wN + (w12 - wN) * (uf / 0.5)
                    pt = cv2.perspectiveTransform(np.array([[[uf, (STR_V[s_idx] - 0.5) * wf]]]), H)[0, 0]
                    cv2.circle(vis, tuple(pt.astype(int)), 7, (255, 255, 255), 2)
                elif st == 2:
                    uf = uOf(f_gt - 0.5)
                    wf = wN + (w12 - wN) * (uf / 0.5)
                    p0 = cv2.perspectiveTransform(np.array([[[uf, -0.45 * wf]]]), H)[0, 0]
                    p1 = cv2.perspectiveTransform(np.array([[[uf,  0.45 * wf]]]), H)[0, 0]
                    cv2.line(vis, tuple(p0.astype(int)), tuple(p1.astype(int)), (255, 255, 255), 2)
            # Draw WiLoR skeleton bones & fingertips
            for fn, tj, col in FINGERS:
                jm, jp, jt = FINGER_JOINTS[fn]
                for a, b in [(0, jm), (jm, jp), (jp, jt)]:
                    cv2.line(vis, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), col, 1, cv2.LINE_AA)
                cv2.circle(vis, tuple(kp[jt].astype(int)), 4, col, -1)
                cv2.putText(vis, fn, (int(kp[jt, 0]) + 3, int(kp[jt, 1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

            bb = rec["bbox"]
            cx = int(0.5 * (bb[0] + bb[2])); cy = int(0.5 * (bb[1] + bb[3]))
            x0, x1 = max(0, cx - 140), min(960, cx + 140)
            y0, y1 = max(0, cy - 105), min(540, cy + 105)
            crop = cv2.resize(vis[y0:y1, x0:x1], (420, 315))
            cv2.putText(crop, f"c{rec['cid']} f{rec['fi']} GT:{rec['gt']['name']} (r={rec['gt']['base_fret']})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
            panels.append(crop)

    grid = np.vstack([np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)])
    out_p = f"{SCRATCH}/ut_wilor_check.jpg"
    cv2.imwrite(out_p, grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Wrote", out_p)


def evaluate(score_fn=None, label_tag="BASELINE (prod poc_grip_solver_sk1)"):
    results = json.load(open(CACHE_PATH))
    grips = build_playable_grip_dictionary()
    if score_fn is None:
        score_fn = score_grip_vision_detail

    print(f"\n=====================================================================")
    print(f"  UT-AUSTIN VISUAL HAND & CHORD-SHAPE BENCHMARK ({len(results)} unique shapes)")
    print(f"  Scorer: {label_tag}")
    print(f"=====================================================================")

    # --- PART A: Raw WiLoR 3D Finger-to-Fretboard Accuracy ---
    by_f = {fk: {"df": [], "dv": [], "dv_str": []} for fk in ("1", "2", "3", "4")}
    barre_df = []
    barre_flat_tp = 0
    barre_total = 0
    nonbarre_flat_fp = 0
    nonbarre_total = 0
    inactive_onboard_fp = 0
    inactive_total = 0
    active_onboard_tp = 0
    active_total = 0

    pair_gt_ge2 = 0
    pair_vis_same_dir = 0
    pair_vis_ge125 = 0
    pair_gt_0 = 0
    pair_vis_false_ge125 = 0

    # --- PART B: Vision-Only Chord Shape Accuracy ---
    n_tot = len(results)
    top1_chord = top3_chord = top5_chord = 0
    top1_pos = top3_pos = top5_pos = 0
    top1_root = top3_root = 0
    top1_basef = 0
    by_clip = {}
    failures = []

    for rec in results:
        q = np.array(rec["quad_960"], dtype=np.float64)
        H, wN, w12 = H_from_quad(q)
        H_inv = np.linalg.inv(H)
        kp2d = np.array(rec["kp2d"], dtype=np.float64)
        skel, f_win_lo, f_win_hi = extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        lab = rec["label"]
        gt = rec["gt"]

        # Raw fingertip stats
        gt_f_map = {}
        for j, fk in enumerate(("1", "2", "3", "4")):
            st, f_gt, s_ut = lab[j]
            vis = skel[fk]
            if st == 0:
                inactive_total += 1
                if vis["on_board"]:
                    inactive_onboard_fp += 1
            elif st == 1:
                active_total += 1
                if vis["on_board"]:
                    active_onboard_tp += 1
                s_idx = 6 - s_ut
                df = (vis["f_c"] + 0.5) - float(f_gt)
                dv = vis["v"] - float(STR_V[s_idx])
                by_f[fk]["df"].append(df)
                by_f[fk]["dv"].append(dv)
                by_f[fk]["dv_str"].append(dv / 0.168)
                gt_f_map[fk] = float(f_gt)
                if fk == "1":
                    nonbarre_total += 1
                    if vis["is_flat"]:
                        nonbarre_flat_fp += 1
            elif st == 2:
                active_total += 1
                if vis["on_board"]:
                    active_onboard_tp += 1
                barre_total += 1
                if vis["is_flat"]:
                    barre_flat_tp += 1
                df = (vis["f_c"] + 0.5) - float(f_gt)
                barre_df.append(df)
                gt_f_map[fk] = float(f_gt)

        # Pairwise >1-fret stats
        fks = list(gt_f_map.keys())
        for i in range(len(fks)):
            for j in range(i + 1, len(fks)):
                ka, kb = fks[i], fks[j]
                dg = gt_f_map[kb] - gt_f_map[ka]
                dvf = (skel[kb]["f_c"] + 0.5) - (skel[ka]["f_c"] + 0.5)
                if abs(dg) >= 2.0:
                    pair_gt_ge2 += 1
                    if dg * dvf > 0:
                        pair_vis_same_dir += 1
                    if (dg > 0 and dvf >= 1.25) or (dg < 0 and dvf <= -1.25):
                        pair_vis_ge125 += 1
                elif dg == 0.0:
                    pair_gt_0 += 1
                    if abs(dvf) >= 1.25:
                        pair_vis_false_ge125 += 1

        # Vision-only chord solve (ZERO audio, ZERO key prior!)
        cands = []
        for g in grips:
            pos_f = [f for f in g["frets"] if f > 0]
            if not pos_f:
                continue
            if min(pos_f) < f_win_lo - 2 or max(pos_f) > f_win_hi + 2:
                continue
            if f_win_lo >= 4 and (0 in g["frets"]):
                continue
            sv, best_fg = score_fn(g, skel)
            cands.append((sv + g["prior"], sv, g, best_fg))
        cands.sort(key=lambda z: -z[0])

        # Deduplicate ranked chords by (root_pc, quality, base_fret) so Top-3/5 reflect distinct chords
        seen_ch = set()
        ranked_ch = []
        for tot, sv, g, fg in cands:
            pos_f = [f for f in g["frets"] if f > 0]
            bf = min(pos_f)
            ch_key = (g["root_pc"], g["quality"])
            if ch_key not in seen_ch:
                seen_ch.add(ch_key)
                ranked_ch.append((g["root_pc"], g["quality"], bf, g["name"], g["frets"], sv, tot))
            if len(ranked_ch) >= 10:
                break

        gt_ch = (gt["root_pc"], gt["quality"])
        gt_bf = gt["base_fret"]

        # Exact chord (root_pc, quality)
        ch_hits = [i for i, r in enumerate(ranked_ch) if (r[0], r[1]) == gt_ch]
        pos_hits = [i for i, r in enumerate(ranked_ch) if (r[0], r[1]) == gt_ch and abs(r[2] - gt_bf) <= 0]
        root_hits = [i for i, r in enumerate(ranked_ch) if r[0] == gt["root_pc"]]

        if ch_hits and ch_hits[0] == 0: top1_chord += 1
        if ch_hits and ch_hits[0] < 3:  top3_chord += 1
        if ch_hits and ch_hits[0] < 5:  top5_chord += 1
        if pos_hits and pos_hits[0] == 0: top1_pos += 1
        if pos_hits and pos_hits[0] < 3:  top3_pos += 1
        if pos_hits and pos_hits[0] < 5:  top5_pos += 1
        if root_hits and root_hits[0] == 0: top1_root += 1
        if root_hits and root_hits[0] < 3:  top3_root += 1
        if ranked_ch and ranked_ch[0][2] == gt_bf: top1_basef += 1

        cid = rec["cid"]
        st_c = by_clip.setdefault(cid, {"n": 0, "t1": 0, "t3": 0, "t5": 0, "r1": 0, "bf1": 0})
        st_c["n"] += 1
        if ch_hits and ch_hits[0] == 0: st_c["t1"] += 1
        if ch_hits and ch_hits[0] < 3:  st_c["t3"] += 1
        if ch_hits and ch_hits[0] < 5:  st_c["t5"] += 1
        if root_hits and root_hits[0] == 0: st_c["r1"] += 1
        if ranked_ch and ranked_ch[0][2] == gt_bf: st_c["bf1"] += 1

        if not (ch_hits and ch_hits[0] == 0):
            gt_rank = ch_hits[0] + 1 if ch_hits else 99
            top3_str = ", ".join(f"{r[3]}@f{r[2]}({r[5]:.2f})" for r in ranked_ch[:3])
            failures.append((cid, rec["fi"], gt["name"], gt_bf, gt_rank, top3_str, skel["1"]["is_flat"], gt["is_barre"]))

    print("\n--- PART A: Raw WiLoR 3D Finger-to-Fretboard Accuracy ---")
    all_df, all_dv_str = [], []
    for fk in ("1", "2", "3", "4"):
        dfs = np.array(by_f[fk]["df"])
        dvs = np.array(by_f[fk]["dv_str"])
        if len(dfs) == 0:
            continue
        all_df.extend(dfs.tolist()); all_dv_str.extend(dvs.tolist())
        print(
            f"  Finger {fk} (n={len(dfs):2d} pressed): "
            f"mean_df={np.mean(dfs):+.2f}f  MAE={np.mean(np.abs(dfs)):.2f}f  "
            f"|df|<0.5: {100*np.mean(np.abs(dfs)<0.5):4.1f}%  |df|<1.0: {100*np.mean(np.abs(dfs)<1.0):4.1f}%  |  "
            f"mean_dv={np.mean(dvs):+.2f}str  MAE_v={np.mean(np.abs(dvs)):.2f}str  |dv|<1str: {100*np.mean(np.abs(dvs)<1.0):4.1f}%"
        )
    all_df = np.array(all_df); all_dv_str = np.array(all_dv_str)
    print(
        f"  ALL Pressed (n={len(all_df):3d}):     "
        f"mean_df={np.mean(all_df):+.2f}f  MAE={np.mean(np.abs(all_df)):.2f}f  "
        f"|df|<0.5: {100*np.mean(np.abs(all_df)<0.5):4.1f}%  |df|<1.0: {100*np.mean(np.abs(all_df)<1.0):4.1f}%  |  "
        f"mean_dv={np.mean(all_dv_str):+.2f}str  MAE_v={np.mean(np.abs(all_dv_str)):.2f}str  |dv|<1str: {100*np.mean(np.abs(all_dv_str)<1.0):4.1f}%"
    )
    bdf = np.array(barre_df)
    print(
        f"  Index BARRE (n={len(bdf):2d}):      "
        f"mean_df={np.mean(bdf):+.2f}f  MAE={np.mean(np.abs(bdf)):.2f}f  "
        f"|df|<0.5: {100*np.mean(np.abs(bdf)<0.5):4.1f}%  |df|<1.0: {100*np.mean(np.abs(bdf)<1.0):4.1f}%"
    )
    print(f"  is_flat detector:   Barre Recall = {barre_flat_tp}/{barre_total} ({100*barre_flat_tp/max(1,barre_total):.1f}%) | Non-barre FP = {nonbarre_flat_fp}/{nonbarre_total} ({100*nonbarre_flat_fp/max(1,nonbarre_total):.1f}%)")
    print(f"  on_board detector:  Active Recall = {active_onboard_tp}/{active_total} ({100*active_onboard_tp/max(1,active_total):.1f}%) | Unused Finger FP = {inactive_onboard_fp}/{inactive_total} ({100*inactive_onboard_fp/max(1,inactive_total):.1f}%)")
    print(f"  Pairwise >1-fret:   GT |dg|>=2 (n={pair_gt_ge2}): same-dir={100*pair_vis_same_dir/max(1,pair_gt_ge2):.1f}%, |dv_f|>=1.25={100*pair_vis_ge125/max(1,pair_gt_ge2):.1f}% | GT dg=0 (n={pair_gt_0}): false |dv_f|>=1.25={100*pair_vis_false_ge125/max(1,pair_gt_0):.1f}%")

    print("\n--- PART B: Vision-Only Chord Shape Accuracy (ZERO audio, ZERO key prior) ---")
    print(f"  Exact Chord (root+qual):      Top-1 = {top1_chord:2d}/{n_tot} ({100*top1_chord/n_tot:5.1f}%) | Top-3 = {top3_chord:2d}/{n_tot} ({100*top3_chord/n_tot:5.1f}%) | Top-5 = {top5_chord:2d}/{n_tot} ({100*top5_chord/n_tot:5.1f}%)")
    print(f"  Exact Chord + Exact BaseFret: Top-1 = {top1_pos:2d}/{n_tot} ({100*top1_pos/n_tot:5.1f}%) | Top-3 = {top3_pos:2d}/{n_tot} ({100*top3_pos/n_tot:5.1f}%) | Top-5 = {top5_pos:2d}/{n_tot} ({100*top5_pos/n_tot:5.1f}%)")
    print(f"  Exact Root Pitch Class:       Top-1 = {top1_root:2d}/{n_tot} ({100*top1_root/n_tot:5.1f}%) | Top-3 = {top3_root:2d}/{n_tot} ({100*top3_root/n_tot:5.1f}%)")
    print(f"  Exact Base Fret (Top-1):      {top1_basef:2d}/{n_tot} ({100*top1_basef/n_tot:5.1f}%)")

    print("\n  Breakdown by Clip / Shape Family:")
    for cid in sorted(by_clip.keys()):
        s = by_clip[cid]
        nm = CLIP_META[cid][0]
        print(f"    Clip {cid} ({nm:13s}, n={s['n']:2d}): Top-1={s['t1']:2d}/{s['n']} ({100*s['t1']/s['n']:5.1f}%) | Top-3={s['t3']:2d}/{s['n']} ({100*s['t3']/s['n']:5.1f}%) | Top-5={s['t5']:2d}/{s['n']} ({100*s['t5']/s['n']:5.1f}%) | Root1={100*s['r1']/s['n']:5.1f}% | BaseF1={100*s['bf1']/s['n']:5.1f}%")

    print(f"\n  Sample Failures ({len(failures)} total, showing up to 18):")
    for cid, fi, gnm, gbf, grk, t3s, isfl, isbr in failures[:18]:
        print(f"    c{cid} f{fi:2d} GT={gnm:6s}@f{gbf:<2d} (barre={int(isbr)},flat={int(isfl)}) [rk={grk:2d}] -> {t3s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    if args.build_cache or not os.path.exists(CACHE_PATH):
        build_cache()
    if args.eval or not args.build_cache:
        evaluate()
