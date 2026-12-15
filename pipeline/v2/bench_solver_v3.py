#!/usr/bin/env python3
"""Offline strictly held-out ablation benchmark (v3.1) on sk1 + sk2,
evaluated against the locked 40-beat golden_test_set.json.

Tests:
  0.  Old Live Baseline (v2 from git 4fc4c7c)
  A.  Sync -240ms only (Kling + 1,273 dict + old Dm key)
  B.  Key Fix Bb + Rule Grips (real_sharp, v3.0 scoring)
  C.  + Struck-String Audio (real_sharp)
  D.  + Lookalike Collapse & Fixed Prior (real_sharp)
  E1. Full v3.1 (real)
  E2. Full v3.1 (real_sharp)
  E3. Full v3.1 (kling)
  E4. Full v3.1 (kling_gated)
"""
import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
import torch
from wilor_mini.models.wilor import WiLor
from wilor_mini.utils import utils as wilor_utils

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
CACHE_DIR = os.path.join(HERE, "cache_v3")
os.makedirs(CACHE_DIR, exist_ok=True)

sys.path.insert(0, HERE)
import poc_grip_solver_sk1 as P  # noqa: E402
import neural_amt as NA  # noqa: E402
import fiddle_skeleton as FS  # noqa: E402
from hand_rule_grips import build_hand_rule_grip_library  # noqa: E402
from save_golden_test_set import is_lookalike  # noqa: E402
from rebuild_fullneck_ai import gimbal_M, M_3x3  # noqa: E402
from rollout_marg6_gimbal import fill_poses  # noqa: E402
from solve_sk2_and_tom import collect_clip_beats  # noqa: E402

AV_OFFSET_SKINNER = -0.240  # user-confirmed 6-frame VHS offset on 25 Nov 1999 tape


def mild_sharpen_bgr(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l2 = cv2.addWeighted(l, 0.50, clahe.apply(l), 0.50, 0)
    out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(out, 1.55, blur, -0.55, 0)


def load_wilor():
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


def run_wilor_2d_batch(model, frames, bboxes, verify_first_parity=False):
    m = len(frames)
    if m == 0:
        return []
    patches, cxs, cys, bsizes = [], [], [], []
    for fr, bbox in zip(frames, bboxes):
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        bsize = 1.65 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        patch, _ = wilor_utils.generate_image_patch_cv2(
            fr, cx, cy, bsize, bsize, 256, 256, True, 1.0, 0, border_mode=cv2.BORDER_CONSTANT
        )
        patches.append(patch)
        cxs.append(cx)
        cys.append(cy)
        bsizes.append(bsize)

    inp = torch.from_numpy(np.stack(patches, axis=0).astype(np.float32))
    with torch.no_grad():
        wo = {k: v.cpu().float().numpy() for k, v in model(inp).items()}
    pred_cam = wo["pred_cam"].copy()
    pred_cam[:, 1] = -pred_cam[:, 1]
    kp3d = wo["pred_keypoints_3d"].copy()
    kp3d[:, :, 0] = -kp3d[:, :, 0]
    img_sz = np.repeat([[960.0, 540.0]], m, axis=0)
    s_fl = 5000.0 / 256.0 * 960.0
    fl_arr = np.repeat([[s_fl, s_fl]], m, axis=0)
    cc_arr = img_sz / 2.0
    cam_t = wilor_utils.cam_crop_to_full(
        pred_cam,
        np.column_stack([cxs, cys]),
        np.array(bsizes, dtype=np.float64),
        img_sz,
        s_fl,
    )
    kp2d_batch = wilor_utils.perspective_projection(
        kp3d, translation=cam_t, focal_length=fl_arr, camera_center=cc_arr
    )
    if verify_first_parity:
        kp2d_ref = P.run_wilor_2d(model, frames[0], bboxes[0])
        diff = float(np.max(np.abs(kp2d_batch[0] - kp2d_ref)))
        assert diff < 1e-2, f"Batched WiLoR parity mismatch: max_abs_diff={diff}"
        print(f"  [WiLoR batch parity OK] max_abs_diff={diff:.6f} px", flush=True)
    return [kp2d_batch[i] for i in range(m)]


# ---------------------------------------------------------------------------
# 1. Key & Borrowed-Chord Prior
# ---------------------------------------------------------------------------
_MIN_CORE_KP = ("m", "m6", "m7", "m6/9", "m9")


def v3_key_harmonic_prior(g, key_pc=9, is_minor=False):
    if key_pc is None:
        return 0.0
    if g.get("family") == "single_bass":
        rel_r = (g["root_pc"] - key_pc) % 12
        diat = (0, 2, 3, 5, 7, 8, 10) if is_minor else (0, 2, 4, 5, 7, 9, 11)
        return 0.25 if rel_r in diat else 0.05

    q_orig = g.get("quality", "")
    g_tmp = dict(g)
    if q_orig == "m(maj7)":
        g_tmp["quality"] = "m"
    q = g_tmp["quality"]
    raw = P.key_harmonic_prior(g_tmp, key_pc=key_pc, is_minor=is_minor)
    rel_r = (g["root_pc"] - key_pc) % 12

    if is_minor:
        if rel_r == 10 and q in _MIN_CORE_KP:
            raw = max(raw, 0.70)
        elif rel_r in (2, 3, 8) and q in _MIN_CORE_KP:
            raw = max(raw, 0.35)
    else:
        if (rel_r in (3, 8) and q in ("", "6", "6/9")) or (rel_r == 10 and q in _MIN_CORE_KP):
            raw = max(raw, 0.40)

    raw = max(raw, -1.00)
    return 0.50 * raw


def d_safe_key_harmonic_prior(g, key_pc=9, is_minor=False):
    if key_pc is None:
        return 0.0
    if g.get("family") == "single_bass":
        return 0.0
    if g.get("quality") == "m(maj7)":
        g_tmp = dict(g)
        g_tmp["quality"] = "m"
        return P.key_harmonic_prior(g_tmp, key_pc=key_pc, is_minor=is_minor)
    return P.key_harmonic_prior(g, key_pc=key_pc, is_minor=is_minor)


# ---------------------------------------------------------------------------
# 2. Fixed Peerie Willie Personal Prior (v3.1)
# ---------------------------------------------------------------------------
def apply_peerie_willie_style_bias_v3(grips):
    out = []
    for g in grips:
        g2 = dict(g)
        fr = g["frets"]
        fam = g["family"]
        q = g["quality"]
        fgs = g.get("fingerings") or [g["fingers"]]
        if fam == "single_bass":
            g2["prior"] = 0.0
            out.append(g2)
            continue

        n_snd = sum(1 for f in fr if f >= 0)
        is_pw_doc = (
            fam in ("e_shell", "dim_th3", "dim_a", "slash_7_3", "slash_7_3_rl", "slash_7_5", "open_swing")
            or (fam == "dim_th" and fr[1] == -1)
            or (fam == "pompe_alt" and q == "7b5" and fr[0] > 0 and fr[1] == -1)
            or (fam == "e_thumb" and fr[1] == -1 and q in ("13", "6", "7", "maj7", "m7", "m6"))
            or (fam == "open_slash" and tuple(fr) in ((2, -1, 0, 2, 3, 2), (2, -1, 0, 2, 1, 2)))
        )
        has_thumb_e6 = (fr[0] > 0 and fr[5] == -1 and any(fg[0] == "T" for fg in fgs))
        is_subset_gen = fam in ("e_rule_muteD", "e_rule_low4", "e_rule_muteA", "e_rule_low3")

        if is_pw_doc:
            g2["prior"] = float(g["prior"]) + 0.30
        elif has_thumb_e6:
            g2["prior"] = float(g["prior"]) + 0.25 + (0.04 if (n_snd == 5 and not is_subset_gen) else 0.0)
        elif n_snd == 6 and fr[0] > 0 and fr[5] > 0:
            g2["prior"] = float(g["prior"]) - 0.25
        out.append(g2)
    return out


# ---------------------------------------------------------------------------
# 3. Lookalike Equivalence Classes & Representative Selection
# ---------------------------------------------------------------------------
def build_lookalike_classes(grips):
    n = len(grips)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    buckets = {}
    str_sets = [{s for s, f in enumerate(g["frets"]) if f >= 0} for g in grips]
    for i, g in enumerate(grips):
        if g.get("family") == "single_bass":
            continue
        bkey = (g["root_pc"], g["quality"], 0 in g["frets"])
        buckets.setdefault(bkey, []).append(i)

    for idxs in buckets.values():
        m = len(idxs)
        for ii in range(m):
            i = idxs[ii]
            fa, sa = grips[i]["frets"], str_sets[i]
            for jj in range(ii + 1, m):
                j = idxs[jj]
                fb, sb = grips[j]["frets"], str_sets[j]
                if not (sa < sb or sb < sa):
                    continue
                inter = sa & sb
                if len(inter) < 2 or abs(len(sa) - len(sb)) > 2:
                    continue
                if not all(fa[s] == fb[s] for s in inter):
                    continue
                pcs_ok = (grips[i]["pcs"] <= grips[j]["pcs"]) if (sa < sb) else (grips[j]["pcs"] <= grips[i]["pcs"])
                same_pcs_or_bass = (grips[i]["pcs"] == grips[j]["pcs"]) or (grips[i]["bass_midi"] == grips[j]["bass_midi"])
                if pcs_ok and same_pcs_or_bass:
                    union(i, j)

    grip_to_cid = {}
    by_tab = {}
    for i, g in enumerate(grips):
        tkey = tuple(g["frets"])
        cid = find(i)
        grip_to_cid[tkey] = cid
        by_tab["-".join("x" if f < 0 else str(f) for f in tkey)] = cid

    # Sanity assertions
    assert by_tab["5-7-7-6-5-x"] == by_tab["x-7-7-6-5-x"], "A barre vs muted-E6 lookalike mismatch!"
    assert by_tab["5-7-6-6-5-x"] == by_tab["5-x-6-6-x-x"], "Amaj7 5-str vs omitted-5th shell lookalike mismatch!"
    assert by_tab["7-x-6-7-5-x"] != by_tab["x-7-6-7-5-x"], "E7/B and E7 must stay separate!"
    assert by_tab["7-x-6-7-5-x"] != by_tab["7-x-6-7-x-x"], "E7/B and Bdim7 must stay separate!"
    return grip_to_cid


def collapse_lookalike_cands(cands, grip_to_cid, skel=None):
    if not cands:
        return cands
    groups = {}
    for item in cands:
        cid = grip_to_cid[tuple(item[4]["frets"])]
        groups.setdefault(cid, []).append(item)

    hand_away_e6 = False
    if skel is not None:
        hand_away_e6 = (
            skel["T"]["v"] >= 0.35
            and min(skel[fk]["v"] for fk in ("1", "2", "3", "4")) >= 0.30
        )

    collapsed = []
    for members in groups.values():
        if len(members) == 1:
            collapsed.append(members[0])
            continue
        max_tot = max(x[0] for x in members)
        near = [x for x in members if x[0] >= max_tot - 1.20]
        has_e6_anchor = any(x[4]["frets"][0] > 0 for x in near)

        def rep_key(x):
            fr = x[4]["frets"]
            n_snd = sum(1 for f in fr if f >= 0)
            rk = 0.25 * (x[0] - max_tot)
            if n_snd == 6 and fr[0] > 0 and fr[5] > 0:
                rk -= 0.50
            if has_e6_anchor and fr[0] > 0 and not hand_away_e6:
                rk += 0.45
            if fr[0] > 0 and fr[5] == -1:
                rk += 0.15
            rk += 0.08 * min(5, n_snd)
            return rk

        rep = max(near, key=rep_key)
        collapsed.append((float(max_tot), rep[1], rep[2], rep[3], rep[4], rep[5]))

    collapsed.sort(key=lambda x: -x[0])
    return collapsed


# ---------------------------------------------------------------------------
# 4. Struck-String Audio Scoring
# ---------------------------------------------------------------------------
def score_grip_struck_audio(g, amt_item, role):
    Pm = amt_item["P_midi"]
    Pb = amt_item.get("P_bass_midi", Pm)
    PCf = amt_item["P_full_pc"]
    PCb = amt_item.get("P_bass_pc", amt_item["P_full_pc"])

    midi_set = {m for m in g["midi"] if 40 <= m <= 76}
    if not midi_set:
        return -10.0

    p_clip = np.clip(Pm[19:56], 0.06, 0.94)  # MIDI 40..76
    pb_clip = np.clip(Pb[19:56], 0.06, 0.94)
    is_sb = (g.get("family") == "single_bass")
    pcs = g["pcs"]

    def _p_eff(m):
        return max(float(p_clip[m - 40]), 0.45 * float(PCf[m % 12]))

    neg_ll = 0.0
    for idx_m in range(37):
        m = 40 + idx_m
        if m not in midi_set:
            p = float(p_clip[idx_m])
            if (m % 12) in pcs:
                neg_ll += 0.10 * math.log(1.0 - p)
            else:
                neg_ll += 1.00 * math.log(1.0 - p)

    if role == "boom":
        bm = g["bass_midi"]
        if 40 <= bm <= 76:
            p_fund = float(p_clip[bm - 40])
            p_oct = 0.82 * float(p_clip[bm + 12 - 40]) if (bm <= 52 and bm + 12 <= 76) else 0.0
            p_bm_g = max(p_fund, p_oct, 0.45 * float(PCf[bm % 12]))
        else:
            p_bm_g = 0.06

        n_act = int(np.sum(Pm[19:56] >= 0.24))
        if n_act <= 1 or is_sb or len(midi_set) == 1:
            pos_ll = 2.6 * math.log(p_bm_g)
        else:
            up_logs = sorted([math.log(_p_eff(m)) for m in midi_set if m != bm], reverse=True)
            k_up = min(len(up_logs), n_act - 1)
            w_mean = (1.5 * math.log(p_bm_g) + sum(up_logs[:k_up])) / (1.5 + k_up)
            pos_ll = 3.0 * w_mean

        low_cands = [m for m in range(40, 65) if float(Pb[m - 21]) >= 0.28]
        bass_sc = 0.0
        if low_cands:
            bm_det = low_cands[0]
            p_det = float(Pb[bm_det - 21])
            if g["bass_midi"] == bm_det:
                bass_sc = 2.2 * p_det
            elif (bm_det - g["bass_midi"]) == 12:
                bass_sc = 1.95 * p_det
            elif (g["bass_midi"] % 12) == (bm_det % 12):
                bass_sc = 1.3 * p_det
            elif (bm_det % 12) in pcs:
                bass_sc = 0.10 * p_det
            else:
                bass_sc = -2.0 * p_det

        strong_up = [m for m in range(40, 77) if float(Pm[m - 21]) >= 0.24 and (not low_cands or m != low_cands[0])]
        up_bonus = 0.0
        if strong_up:
            hits = sum(1 for m in strong_up if (m % 12) in pcs)
            up_bonus = 1.0 * (hits / len(strong_up))

        sb_solo_bonus = 0.0
        if is_sb:
            other_strong_pcs = {
                m % 12 for m in range(40, 77)
                if float(Pm[m - 21]) >= 0.26 and (m % 12) != (bm % 12)
            }
            if len(other_strong_pcs) == 0 and p_bm_g >= 0.35:
                sb_solo_bonus = 1.15 * p_bm_g

        return float(0.55 * (pos_ll + neg_ll) + bass_sc + up_bonus + sb_solo_bonus)

    if role == "chik":
        if is_sb:
            return -20.0
        ms = sorted(midi_set)
        if len(ms) >= 4 and g["frets"][0] >= 0:
            pos_ll = 3.2 * float(np.mean([math.log(_p_eff(m)) for m in ms[1:]]))
        elif len(ms) == 3 and g["frets"][0] >= 0:
            pos_ll = 3.2 * (
                0.25 * math.log(_p_eff(ms[0])) + math.log(_p_eff(ms[1])) + math.log(_p_eff(ms[2]))
            ) / 2.25
        elif len(ms) >= 4:
            pos_ll = 3.2 * (
                0.45 * math.log(_p_eff(ms[0])) + sum(math.log(_p_eff(m)) for m in ms[1:])
            ) / (0.45 + len(ms) - 1)
        else:
            pos_ll = 3.2 * float(np.mean([math.log(_p_eff(m)) for m in ms]))

        low_cands = [m for m in range(40, 65) if float(Pm[m - 21]) >= 0.28]
        bass_sc = 0.0
        if low_cands:
            bm_det = low_cands[0]
            p_det = float(Pm[bm_det - 21])
            if bm_det <= 50:
                if g["bass_midi"] == bm_det:
                    bass_sc = 0.9 * p_det
                elif (g["bass_midi"] % 12) == (bm_det % 12):
                    bass_sc = 0.5 * p_det
                elif (bm_det % 12) in pcs:
                    bass_sc = 0.35 * p_det
                else:
                    bass_sc = -1.2 * p_det
            else:
                bass_sc = (0.7 * p_det) if ((bm_det % 12) in pcs) else (-1.2 * p_det)

        strong_pcs = {m % 12 for m in range(40, 77) if float(Pm[m - 21]) >= 0.24}
        pc_f1 = (2.0 * len(strong_pcs & pcs) / (len(strong_pcs) + len(pcs))) if strong_pcs else 0.0

        tenth_pen = 0.0
        if g.get("family") == "tenth":
            lo_m, hi_m = ms[0], ms[-1]
            p_lo = max(float(Pb[lo_m - 21]), float(Pm[lo_m - 21]))
            p_hi = float(Pm[hi_m - 21])
            extra_pcs = strong_pcs - pcs
            if p_lo < 0.30 or p_hi < 0.30:
                tenth_pen -= 1.80
            if extra_pcs:
                tenth_pen -= 0.90 * len(extra_pcs)

        return float(0.55 * (pos_ll + neg_ll) + bass_sc + 0.85 * pc_f1 + tenth_pen)

    # role == "fused" (still BOOM + CHIK pair)
    ms = sorted(midi_set)
    bm = g["bass_midi"]
    if 40 <= bm <= 76:
        p_fund_b = float(pb_clip[bm - 40])
        p_oct_b = 0.82 * float(pb_clip[bm + 12 - 40]) if (bm <= 52 and bm + 12 <= 76) else 0.0
        p_bm_b = max(p_fund_b, p_oct_b, 0.45 * float(PCb[bm % 12]))
    else:
        p_bm_b = 0.06
    pos_bass = 2.2 * math.log(p_bm_b)
    up_ms = ms[1:] if len(ms) >= 2 else ms
    pos_up = 3.0 * float(np.mean([math.log(_p_eff(m)) for m in up_ms]))
    pos_ll = pos_bass + pos_up

    low_cands = [m for m in range(40, 65) if float(Pb[m - 21]) >= 0.28]
    if not low_cands:
        low_cands = [m for m in range(40, 65) if float(Pm[m - 21]) >= 0.28]
        p_src_b = Pm
    else:
        p_src_b = Pb
    bass_sc = 0.0
    if low_cands:
        bm_det = low_cands[0]
        p_det = float(p_src_b[bm_det - 21])
        if g["bass_midi"] == bm_det:
            bass_sc = 2.2 * p_det
        elif (bm_det - g["bass_midi"]) == 12:
            bass_sc = 1.95 * p_det
        elif (g["bass_midi"] % 12) == (bm_det % 12):
            bass_sc = 1.43 * p_det
        elif (bm_det % 12) in pcs:
            bass_sc = -0.22 * p_det
        else:
            bass_sc = -1.98 * p_det

    strong_pcs = {m % 12 for m in range(40, 77) if float(Pm[m - 21]) >= 0.24}
    pc_f1 = (2.0 * len(strong_pcs & pcs) / (len(strong_pcs) + len(pcs))) if strong_pcs else 0.0

    tenth_pen = 0.0
    if g.get("family") == "tenth":
        lo_m, hi_m = ms[0], ms[-1]
        p_lo = max(float(Pb[lo_m - 21]), float(Pm[lo_m - 21]))
        p_hi = float(Pm[hi_m - 21])
        extra_pcs = strong_pcs - pcs
        if p_lo < 0.30 or p_hi < 0.30:
            tenth_pen -= 1.80
        if extra_pcs:
            tenth_pen -= 0.90 * len(extra_pcs)

    return float(0.55 * (pos_ll + neg_ll) + bass_sc + 0.85 * pc_f1 + tenth_pen)


# ---------------------------------------------------------------------------
# 5. Vision Scoring (Detail + Coarse Neck Position + Highlight Damping)
# ---------------------------------------------------------------------------
def score_single_fingering_v3(frets, fg, skel, is_single_bass=False):
    if not is_single_bass:
        return P._score_single_fingering(frets, fg, skel, use_pairwise=True)

    active = [(s, frets[s], fg[s]) for s in range(6) if frets[s] >= 0]
    if len(active) != 1:
        return -50.0
    s, f, fk = active[0]
    if f == 0:
        sv_s = float(P.STR_V[s])
        pen = -0.95
        for fkc in ("1", "2", "3", "4"):
            vis = skel[fkc]
            if vis["on_board"] and abs(vis["v"] - sv_s) < 0.14 and vis["f_c"] >= 0.8:
                pen -= 0.45
        if s == 0 and skel["T"]["v"] < 0.10 and skel["T"]["f_c"] >= 0.8:
            pen -= 0.35
        return float(max(-2.10, pen))

    if fk == "T":
        vis_t = skel["T"]
        if vis_t["v"] >= 0.25:
            return -4.0
        df_t = f - (vis_t["f_c"] + 0.85)
        t_bonus = 0.28 if (-0.65 <= vis_t["v"] <= 0.15) else 0.12
        sc = P._df_pen(df_t, sig=0.90, cap_c=1.20) + t_bonus
        for fkc in ("1", "2", "3", "4"):
            if skel[fkc]["on_board"]:
                sc -= 0.35
        return float(sc)

    vis = skel[fk]
    df = f - (vis["f_c"] + P.F_OFF_VIS)
    sc = P._df_pen(df) + P._dv_pen_finger(float(P.STR_V[s]), fk, vis) + 0.35
    for fkc in ("1", "2", "3", "4"):
        if fkc != fk and skel[fkc]["on_board"]:
            sc -= 0.35
    return float(sc)


def score_grip_vision_v3(g, skel):
    if g.get("family") != "single_bass":
        return P.score_grip_vision_detail(g, skel)
    frets = g["frets"]
    fgs = g.get("fingerings") or [g["fingers"]]
    best_sc = -9999.0
    best_fg = fgs[0]
    for fg in fgs:
        sc = score_single_fingering_v3(frets, fg, skel, is_single_bass=True)
        if sc > best_sc:
            best_sc = sc
            best_fg = fg
    return float(best_sc), best_fg


def score_coarse_position(g, meta, skel):
    w_med = float(np.median([skel[k]["f_c"] for k in ("1", "2", "3", "4")]))
    w_clip = float(np.clip(1.0 - 1.15 * max(0.0, meta["clip_frac"] - 0.30), 0.22, 1.0))
    alpha_w = 0.50 * w_clip
    f_pos = (1.0 - alpha_w) * (meta["r_med"] + 0.75) + alpha_w * (w_med + 0.40)

    if g.get("family") == "single_bass":
        f = next(x for x in g["frets"] if x >= 0)
        if f == 0:
            return float(-1.5 * math.log1p((max(0.0, f_pos - 2.2) / 1.1) ** 2))
        return float(-1.2 * math.log1p(((f - f_pos) / 1.45) ** 2))

    pos_f = [f for f in g["frets"] if f > 0]
    g_mean = float(np.mean(pos_f))
    sv_pos = -1.20 * math.log1p(((g_mean - f_pos) / 1.60) ** 2)
    if max(pos_f) < meta["r_lo"] - 1.5 or min(pos_f) > meta["r_hi"] + 2.5:
        sv_pos -= 0.9
    if (0 in g["frets"]) and f_pos >= 4.2:
        sv_pos -= 1.8
    return float(sv_pos)


def score_single_bass_audio_v30(g, amt_item, role):
    if role != "boom":
        return -20.0
    return float(NA.score_grip_neural_amt(g, amt_item, "boom"))


# ---------------------------------------------------------------------------
# 6. Configurable Sequence Solver
# ---------------------------------------------------------------------------
def solve_sequence_custom(
    grips, beat_frames, aud, key_specs, pair_motion, inter_motion, skeleton_bias_fns,
    meta_map=None, is_kling_flags=None, grip_to_cid=None,
    v3_key_mode=False, use_struck_audio=False, use_lookalike=False, use_coarse_pos=False,
    chik_aware_sb=None, aud_weight=1.40, vis_weight=1.0,
):
    if chik_aware_sb is None:
        chik_aware_sb = bool(use_struck_audio)
    temp = 1.2
    raw_all = []
    for i_bf, (bname, fi, role, skel, fw_lo, fw_hi) in enumerate(beat_frames):
        aud_item = aud[fi]
        kp_i, im_i = key_specs[i_bf]
        min_v = min(skel[k]["v"] for k in ("1", "2", "3", "4"))
        vis_w = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_v))
        sfn = skeleton_bias_fns[i_bf] if skeleton_bias_fns is not None else None
        meta = meta_map[fi] if meta_map is not None else None
        is_k = bool(is_kling_flags[i_bf]) if is_kling_flags is not None else False

        cands = []
        for g in grips:
            is_sb = (g.get("family") == "single_bass")
            if is_sb:
                f_val = next(f for f in g["frets"] if f >= 0)
                if f_val > 0 and (f_val < fw_lo - 3 or f_val > fw_hi + 3):
                    continue
            else:
                pos_f = [f for f in g["frets"] if f > 0]
                if not pos_f:
                    continue
                if min(pos_f) < fw_lo - 3 or max(pos_f) > fw_hi + 3:
                    continue
                if fw_lo >= 5 and (0 in g["frets"]):
                    continue

            sv_detail, best_fg = score_grip_vision_v3(g, skel)
            if use_coarse_pos and meta is not None:
                sv_pos = score_coarse_position(g, meta, skel)
                if is_sb:
                    sv_d_eff = sv_detail
                else:
                    sv_d_eff = sv_detail if sv_detail >= 0.0 else -4.5 * math.tanh(-sv_detail / 4.5)
                w_clip = 0.85 if is_k else float(np.clip(1.0 - 1.15 * max(0.0, meta["clip_frac"] - 0.30), 0.22, 1.0))
                sv = 0.50 * sv_pos + vis_weight * vis_w * w_clip * sv_d_eff
            else:
                sv = vis_weight * vis_w * sv_detail

            kp = v3_key_harmonic_prior(g, kp_i, is_minor=im_i) if v3_key_mode else d_safe_key_harmonic_prior(g, kp_i, is_minor=im_i)
            if use_struck_audio:
                sa = score_grip_struck_audio(g, aud_item, role)
            else:
                sa = score_single_bass_audio_v30(g, aud_item, role) if is_sb else NA.score_grip_neural_amt(g, aud_item, role)
            sb = sfn(g) if sfn is not None else 0.0
            tot = sv + (kp + sb) + aud_weight * sa + g["prior"]
            cands.append((tot, sv, sa, kp + sb, g, best_fg))
        raw_all.append(cands)

    # Stage 1: Intra-beat BOOM <-> CHIK
    chain_nodes = []
    idx = 0
    while idx < len(beat_frames):
        is_pair = (
            idx + 1 < len(beat_frames)
            and beat_frames[idx][2] == "boom"
            and beat_frames[idx + 1][2] == "chik"
            and P._measure_beat_base(beat_frames[idx][0]) == P._measure_beat_base(beat_frames[idx + 1][0])
        )
        if is_pair:
            s_still, _, _, med_df = pair_motion[idx + 1] if (pair_motion and (idx + 1) in pair_motion) else (0.35, 18.0, 0.5, 0.25)
            cands_b = sorted(raw_all[idx], key=lambda x: x[0], reverse=True)
            cands_c = sorted(raw_all[idx + 1], key=lambda x: x[0], reverse=True)
            if s_still >= 0.50:
                map_b = {tuple(x[4]["frets"]): x for x in cands_b}
                map_c = {tuple(x[4]["frets"]): x for x in cands_c}
                common = {fk for fk in (set(map_b.keys()) & set(map_c.keys())) if map_b[fk][4].get("family") != "single_bass"}
                if common:
                    aud_b = aud[beat_frames[idx][1]]
                    aud_c = aud[beat_frames[idx + 1][1]]
                    aud_fused = NA.fuse_boom_chik_amt(aud_b, aud_c)
                    joint_b, joint_c = [], []
                    for fk in common:
                        _, svb, _, kpb, gb, fgb = map_b[fk]
                        _, svc, _, kpc, gc, fgc = map_c[fk]
                        if use_struck_audio:
                            sa_f = score_grip_struck_audio(gb, aud_fused, "fused")
                        else:
                            sa_f = NA.score_grip_neural_amt(gb, aud_fused, "fused")
                        # svb and svc already include vis_weight * vis_w (+ w_clip in coarse mode)
                        sv_avg = 0.5 * (svb + svc)
                        j_tot = 1.20 * sv_avg + 1.45 * aud_weight * sa_f + kpb + gb["prior"]
                        joint_b.append((j_tot, svb, sa_f, kpb, gb, fgb))
                        joint_c.append((j_tot, svc, sa_f, kpc, gc, fgc))
                    if use_lookalike and grip_to_cid is not None:
                        joint_b = collapse_lookalike_cands(joint_b, grip_to_cid, skel=beat_frames[idx][3])
                    chain_nodes.append({
                        "shared": True,
                        "beats": [idx, idx + 1],
                        "cands": joint_b,
                        "cands_pair_c": {tuple(x[4]["frets"]): x for x in joint_c},
                        "start_idx": idx,
                        "end_idx": idx + 1,
                    })
                    idx += 2
                    continue

            if use_lookalike and grip_to_cid is not None:
                cands_b = collapse_lookalike_cands(cands_b, grip_to_cid, skel=beat_frames[idx][3])
                cands_c = collapse_lookalike_cands(cands_c, grip_to_cid, skel=beat_frames[idx + 1][3])

            if chik_aware_sb and cands_c:
                top_c_prob = cands_c[:15]
                mc = top_c_prob[0][0]
                w_cs = [math.exp((nt[0] - mc) / temp) for nt in top_c_prob]
                w_tot = sum(w_cs) + 1e-12
                chik_pc_prob = {}
                chik_root_prob = {}
                for w_v, nt in zip(w_cs, top_c_prob):
                    p_w = w_v / w_tot
                    r_pc = int(nt[4]["root_pc"])
                    b_pc = int(nt[4]["bass_midi"]) % 12
                    chik_root_prob[r_pc] = chik_root_prob.get(r_pc, 0.0) + p_w
                    if b_pc != r_pc:
                        chik_root_prob[b_pc] = chik_root_prob.get(b_pc, 0.0) + 0.7 * p_w
                    for pc in nt[4]["pcs"]:
                        chik_pc_prob[pc] = chik_pc_prob.get(pc, 0.0) + p_w

                Pm_b = aud[beat_frames[idx][1]]["P_midi"]
                skel_b = beat_frames[idx][3]
                n_on_b = sum(1 for k in ("1", "2", "3", "4") if skel_b[k]["on_board"])
                pen_match, pen_mis, pen_jmp = -2.0, -0.35, -0.50
                adj_b = []
                for tot, sv, sa, kp, g, best_fg in cands_b:
                    if g.get("family") == "single_bass":
                        bpc = int(g["bass_midi"]) % 12
                        not_in_chik = 1.0 - min(1.0, chik_pc_prob.get(bpc, 0.0))
                        not_root_chik = 1.0 - min(1.0, chik_root_prob.get(bpc, 0.0))
                        max_up = max((float(Pm_b[m - 21]) for m in range(40, 77) if (m % 12) != bpc), default=0.0)
                        is_solo = (max_up < 0.28)
                        ev_mis = not_in_chik
                        jump_s = (
                            float(np.clip((med_df - 0.60) / 0.45, 0.0, 1.0))
                            * float(np.clip((0.25 - s_still) / 0.15, 0.0, 1.0))
                        )
                        ev_jmp = jump_s * (1.0 if (is_solo or (n_on_b <= 1 and max_up < 0.50)) else 0.0) * (0.45 + 0.55 * not_root_chik)
                        sb_pen = pen_match
                        if ev_mis > 0.0:
                            sb_pen = max(sb_pen, pen_match * (1.0 - ev_mis) + pen_mis * ev_mis)
                        if ev_jmp > 0.0:
                            sb_pen = max(sb_pen, pen_match * (1.0 - ev_jmp) + pen_jmp * ev_jmp)
                        tot = tot + sb_pen
                    adj_b.append((tot, sv, sa, kp, g, best_fg))
                cands_b = sorted(adj_b, key=lambda x: x[0], reverse=True)

            rb_same = 2.40 * s_still if s_still >= 0.15 else 0.0
            rb_chord = 1.20 * s_still if s_still >= 0.15 else 0.0
            if s_still < 0.05 and med_df >= 1.5:
                rb_same = -1.20
            top_b, top_c = cands_b[:30], cands_c[:30]
            if abs(rb_same) > 1e-4 or abs(rb_chord) > 1e-4:
                def msg_pass(src_cands, nbr_top):
                    m_nbr = nbr_top[0][0]
                    nbr_info = [
                        (
                            math.exp((nt[0] - m_nbr) / temp),
                            tuple(nt[4]["frets"]),
                            (grip_to_cid[tuple(nt[4]["frets"])] if (use_lookalike and grip_to_cid is not None) else None),
                            (nt[4]["root_pc"], nt[4]["quality"]),
                        )
                        for nt in nbr_top
                    ]
                    out_cands = []
                    for tot, sv, sa, kp, g, best_fg in src_cands:
                        fk = tuple(g["frets"])
                        cid = grip_to_cid[fk] if (use_lookalike and grip_to_cid is not None) else None
                        rq = (g["root_pc"], g["quality"])
                        acc = 0.0
                        for w_n, fk_n, cid_n, rq_n in nbr_info:
                            same_g = (fk_n == fk) or (cid is not None and cid_n == cid)
                            rb = rb_same if same_g else (rb_chord if rq_n == rq else 0.0)
                            acc += w_n * math.exp(rb / temp)
                        out_cands.append((tot + temp * math.log(max(1e-12, acc)), sv, sa, kp, g, best_fg))
                    return out_cands
                marg_b, marg_c = msg_pass(cands_b, top_c), msg_pass(cands_c, top_b)
            else:
                marg_b, marg_c = cands_b, cands_c

            chain_nodes.append({"shared": False, "beats": [idx], "cands": marg_b, "start_idx": idx, "end_idx": idx})
            chain_nodes.append({"shared": False, "beats": [idx + 1], "cands": marg_c, "start_idx": idx + 1, "end_idx": idx + 1})
            idx += 2
        else:
            cs = raw_all[idx]
            if use_lookalike and grip_to_cid is not None:
                cs = collapse_lookalike_cands(cs, grip_to_cid, skel=beat_frames[idx][3])
            if chik_aware_sb and beat_frames[idx][2] == "boom":
                cs = sorted(
                    [
                        (tot - 2.0, sv, sa, kp, g, best_fg) if g.get("family") == "single_bass"
                        else (tot, sv, sa, kp, g, best_fg)
                        for tot, sv, sa, kp, g, best_fg in cs
                    ],
                    key=lambda x: x[0],
                    reverse=True,
                )
            chain_nodes.append({"shared": False, "beats": [idx], "cands": cs, "start_idx": idx, "end_idx": idx})
            idx += 1

    # Stage 2: Forward-Backward Flow
    node_cands = [nd["cands"] for nd in chain_nodes]
    edge_motions = [None] * len(chain_nodes)
    for t in range(1, len(chain_nodes)):
        b_prev = chain_nodes[t - 1]["end_idx"]
        b_cur = chain_nodes[t]["start_idx"]
        if inter_motion is not None and b_cur in inter_motion and b_cur == b_prev + 1:
            edge_motions[t] = inter_motion[b_cur]
        else:
            s0, s1 = beat_frames[b_prev][3], beat_frames[b_cur][3]
            dfs = [abs(s1[fk]["f_c"] - s0[fk]["f_c"]) for fk in ("1", "2", "3", "4")]
            max_df, med_df = float(max(dfs)), float(np.median(dfs))
            s_mx = float(np.clip((0.90 - max_df) / (0.90 - 0.30), 0.0, 1.0))
            s_md = float(np.clip((0.60 - med_df) / (0.60 - 0.15), 0.0, 1.0))
            edge_motions[t] = (float(s_md * (0.35 + 0.65 * s_mx)), 0.0, max_df, med_df)

    added_mm7 = "m(maj7)" not in P._MIN_QUALS
    if added_mm7:
        P._MIN_QUALS.add("m(maj7)")
    try:
        node_cands = P._forward_backward_flow(node_cands, edge_motions, temp=temp, top_k=24, trans_scale=0.85)
    finally:
        if added_mm7:
            P._MIN_QUALS.discard("m(maj7)")

    results = [None] * len(beat_frames)
    for nd, smoothed in zip(chain_nodes, node_cands):
        if nd["shared"]:
            ib, ic = nd["beats"]
            results[ib] = P._finalize_candidates(smoothed, temp=temp)
            map_c = nd["cands_pair_c"]
            smoothed_c = []
            for tot, svb, saf, kpb, gb, fgb in smoothed:
                fk = tuple(gb["frets"])
                if fk in map_c:
                    _, svc, _, kpc, gc, fgc = map_c[fk]
                    smoothed_c.append((tot, svc, saf, kpc, gc, fgc))
                else:
                    smoothed_c.append((tot, svb, saf, kpb, gb, fgb))
            results[ic] = P._finalize_candidates(smoothed_c, temp=temp)
        else:
            results[nd["beats"][0]] = P._finalize_candidates(smoothed, temp=temp)
    return results


def mem_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 4.0


# ---------------------------------------------------------------------------
# 7. Data Preparation (with metadata & kling_gated)
# ---------------------------------------------------------------------------
def prepare_clip_data(rec, ci, tag, gt_beats, wilor_model_box, parity_done_box, full=False, batch_size=4):
    clip = rec["hdClips"][ci]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
    t_eff = float(clip.get("aiT0") or t0_clip)

    P_fill = fill_poses(clip["p"])
    n_frames = len(P_fill)
    has_kling = bool(
        clip.get("aiSrc")
        and clip.get("aiCanonPose")
        and os.path.exists(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
        and os.path.exists(os.path.join(REPO, f"data/hands/{tag}_ai.json"))
    )
    H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12) if has_kling else None
    neck_core_canon = P.poly_fill_mask(H_canon, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0 if has_kling else None
    neck_band_canon = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0 if has_kling else None

    all_beats, _ = collect_clip_beats(rec, clip, n_frames, t_start_eff=t_eff)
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
        fi_sync = max(0, min(n_frames - 1, int(round((t_snap + 0.080 + AV_OFFSET_SKINNER - t0_clip) * fps))))
        b["fi_old"] = fi_old
        b["fi_sync"] = fi_sync
        b["fi"] = fi_sync
        aud_sync[fi_sync] = aud_old[fi_old]
    assert len(aud_sync) == len(all_beats), f"{tag}: duplicate fi_sync!"

    gt_clip_bks = {b["beatKey"] for b in gt_beats if b["clip"] == tag}
    if full:
        keep_idxs = list(range(len(all_beats)))
    else:
        keep_set = set()
        for i, b in enumerate(all_beats):
            bk = f"{b['m']}:{b['bi']}"
            if bk in gt_clip_bks:
                keep_set.add(i)
                partner_bi = b["bi"] + 1 if b["bi"] % 2 == 0 else b["bi"] - 1
                for j, b2 in enumerate(all_beats):
                    if b2["m"] == b["m"] and b2["bi"] == partner_bi:
                        keep_set.add(j)
                if i - 1 >= 0:
                    keep_set.add(i - 1)
                if i + 1 < len(all_beats):
                    keep_set.add(i + 1)
        keep_idxs = sorted(keep_set)

    kept_beats = [all_beats[i] for i in keep_idxs]
    runs = []
    cur_start = 0
    for k in range(1, len(keep_idxs)):
        if keep_idxs[k] != keep_idxs[k - 1] + 1:
            runs.append((cur_start, k))
            cur_start = k
    runs.append((cur_start, len(keep_idxs)))
    print(f"[{tag}] Beats: {len(all_beats)} total -> {len(kept_beats)} kept across {len(runs)} contiguous runs", flush=True)

    needed_fis = sorted({b["fi_sync"] for b in kept_beats})
    need_set = set(needed_fis)
    gt_fis = {b["fi_sync"] for b in kept_beats if f"{b['m']}:{b['bi']}" in gt_clip_bks}

    key_specs = [(9, False) if (tag == "sk1" or b["m"] <= 66) else (10, False) for b in kept_beats]
    key_specs_old = [(9, False) if (tag == "sk1" or b["m"] <= 66) else (2, True) for b in kept_beats]
    _, skel_fns = FS.get_clip_skeleton_bias_fns(
        os.path.join(HERE, "fiddle_skel_skinner.json"),
        rec,
        os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
        key_fn=lambda mn: (10, False) if mn >= 67 else (9, False),
        all_beats=kept_beats,
        strength=0.35,
    )

    h_ai = json.load(open(os.path.join(REPO, f"data/hands/{tag}_ai.json"), "r", encoding="utf-8")) if has_kling else None
    h_real = json.load(open(os.path.join(REPO, f"data/hands/{tag}.json"), "r", encoding="utf-8"))

    cap_ai = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0])) if has_kling else None
    cap_real = cv2.VideoCapture(os.path.join(REPO, clip["src"].split("?")[0]))
    already_sharp = bool(clip.get("mildSharpened"))
    ai_frames, real_frames_g, sharp_frames_g = {}, {}, {}
    real_masks_g, ai_masks, H_real_map, neck_band_real = {}, {}, {}, {}
    meta_real = {}
    sheet_imgs_sharp = {}

    max_fi = max(need_set)
    first_valid_fi = 40 if tag == "sk2" else 0
    for fi in range(max(max_fi, first_valid_fi) + 1):
        ok_a, fa = cap_ai.read() if cap_ai is not None else (True, None)
        ok_r, fr = cap_real.read()
        if not ok_a or not ok_r:
            break
        if fi in need_set:
            if has_kling:
                ai_frames[fi] = fa
                hm_a = P.decode_mask(h_ai["f"][fi])
                if hm_a.sum() < 100 and tag == "sk2":
                    hm_a = P.decode_mask(h_ai["f"][first_valid_fi])
                ai_masks[fi] = hm_a

            M_r = gimbal_M(P_fill[fi], 960, 540)
            H_r = M_3x3(M_r) @ P.H_from_row(P_fill[fi], wN, w12)
            fr_g = cv2.warpAffine(fr, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hm_raw_polys = h_real["f"][fi] if h_real["f"][fi] else h_real["f"][first_valid_fi]
            hm_raw = P.decode_mask(hm_raw_polys).astype(np.uint8) * 255
            hm_g = cv2.warpAffine(hm_raw, M_r, (960, 540), flags=cv2.INTER_NEAREST) > 0
            sh_g = fr_g if already_sharp else mild_sharpen_bgr(fr_g)
            nb_r = P.poly_fill_mask(H_r, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0

            hm_on_neck = hm_g & nb_r
            if hm_on_neck.sum() > 20:
                clip_frac = float(np.mean(np.max(fr_g[hm_on_neck], axis=1) >= 242))
                ys, xs = np.where(hm_on_neck)
                pts = np.stack([xs[::4], ys[::4]], axis=1).astype(np.float64).reshape(-1, 1, 2)
                uv = cv2.perspectiveTransform(pts, np.linalg.inv(H_r))[:, 0, :]
                fs = np.array([P.u_to_fret(float(u)) for u in uv[:, 0]])
                r_lo = float(np.percentile(fs, 10))
                r_med = float(np.percentile(fs, 50))
                r_hi = float(np.percentile(fs, 90))
            else:
                clip_frac, r_lo, r_med, r_hi = 0.0, 1.0, 3.0, 6.0

            meta_real[fi] = {"clip_frac": clip_frac, "r_lo": r_lo, "r_med": r_med, "r_hi": r_hi}
            real_frames_g[fi] = fr_g
            sharp_frames_g[fi] = sh_g
            real_masks_g[fi] = hm_g
            H_real_map[fi] = H_r
            neck_band_real[fi] = nb_r
            if fi in gt_fis:
                sheet_imgs_sharp[fi] = sh_g.copy()
    if cap_ai is not None:
        cap_ai.release()
    cap_real.release()

    def ensure_wilor(mode_name, cache_file, img_dict, mask_dict, is_kling):
        cache = {}
        if is_kling:
            seed_p = os.path.join(HERE, "sk1_full_wilor_cache.json" if tag == "sk1" else "sk2_wilor_cache.json")
            if os.path.exists(seed_p):
                cache.update(json.load(open(seed_p, "r", encoding="utf-8")))
        if os.path.exists(cache_file):
            cache.update(json.load(open(cache_file, "r", encoding="utf-8")))

        to_run = [fi for fi in needed_fis if str(fi) not in cache]
        print(f"[{tag}:{mode_name}] WiLoR hits={len(needed_fis)-len(to_run)} | to_run={len(to_run)}", flush=True)
        if to_run:
            if wilor_model_box[0] is None:
                wilor_model_box[0] = load_wilor()
            model = wilor_model_box[0]
            bs = 2 if mem_avail_gb() < 1.8 else batch_size
            idx_done = 0
            while idx_done < len(to_run):
                chunk_fis = to_run[idx_done:idx_done + bs]
                chunk_imgs = [img_dict[fi] for fi in chunk_fis]
                chunk_bbs = []
                for fi in chunk_fis:
                    nc = neck_core_canon if is_kling else (
                        P.poly_fill_mask(H_real_map[fi], None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0
                    )
                    chunk_bbs.append(P.hand_bbox_from_frame(mask_dict[fi], nc))

                do_parity = not parity_done_box[0]
                kp_list = run_wilor_2d_batch(model, chunk_imgs, chunk_bbs, verify_first_parity=do_parity)
                if do_parity:
                    parity_done_box[0] = True
                for fi, kp2d in zip(chunk_fis, kp_list):
                    assert np.isfinite(kp2d).all(), f"NaN WiLoR kp2d for {tag}:{mode_name} fi={fi}"
                    cache[str(fi)] = kp2d.tolist()
                idx_done += len(chunk_fis)
                if idx_done % 12 < len(chunk_fis) or idx_done == len(to_run):
                    print(f"  [{tag}:{mode_name}] {idx_done}/{len(to_run)} (f={chunk_fis[-1]})", flush=True)
                    tmp = cache_file + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as cf:
                        json.dump(cache, cf)
                    os.replace(tmp, cache_file)
        elif not os.path.exists(cache_file):
            with open(cache_file, "w", encoding="utf-8") as cf:
                json.dump({str(fi): cache[str(fi)] for fi in needed_fis}, cf)
        return cache

    kp_real = ensure_wilor("real", os.path.join(CACHE_DIR, f"{tag}_real_sync240_wilor.json"), real_frames_g, real_masks_g, False)
    kp_sharp = ensure_wilor("real_sharp", os.path.join(CACHE_DIR, f"{tag}_real_sharp_sync240_wilor.json"), sharp_frames_g, real_masks_g, False)

    H_inv_canon = np.linalg.inv(H_canon) if has_kling else None

    def build_mode_bundle(kp_cache, img_dict, mask_dict, neck_band_obj, is_kling):
        beat_frames = []
        gray_dict = {fi: cv2.cvtColor(img_dict[fi], cv2.COLOR_BGR2GRAY) for fi in needed_fis}
        for b in kept_beats:
            fi = b["fi_sync"]
            kp2d = np.array(kp_cache[str(fi)], dtype=np.float64)
            H_inv = H_inv_canon if is_kling else np.linalg.inv(H_real_map[fi])
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
            beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))

        run_bundles = []
        for r_lo, r_hi in runs:
            rbf = beat_frames[r_lo:r_hi]
            pm = P.compute_boom_chik_stillness(gray_dict, mask_dict, neck_band_obj, rbf)
            im = P.compute_inter_beat_motion(gray_dict, mask_dict, neck_band_obj, rbf)
            run_bundles.append((r_lo, r_hi, rbf, pm, im))
        gray_dict.clear()

        return {
            "beat_frames": beat_frames,
            "run_bundles": run_bundles,
            "is_kling_flags": [is_kling] * len(beat_frames),
        }

    mb_real = build_mode_bundle(kp_real, real_frames_g, real_masks_g, neck_band_real, False)
    mb_sharp = build_mode_bundle(kp_sharp, sharp_frames_g, real_masks_g, neck_band_real, False)

    modes = {
        "real": mb_real,
        "real_sharp": mb_sharp,
    }
    if has_kling:
        kp_kling = ensure_wilor("kling", os.path.join(CACHE_DIR, f"{tag}_kling_sync240_wilor.json"), ai_frames, ai_masks, True)
        mb_kling = build_mode_bundle(kp_kling, ai_frames, ai_masks, neck_band_canon, True)
        bf_gated = []
        gated_flags = []
        n_accept = n_fallback = n_gt_accept = n_gt_fallback = 0
        for i, b in enumerate(kept_beats):
            fi = b["fi_sync"]
            skel_k = mb_kling["beat_frames"][i][3]
            skel_s = mb_sharp["beat_frames"][i][3]
            meta = meta_real[fi]
            w_k_med = float(np.median([skel_k[fk]["f_c"] for fk in ("1", "2", "3", "4")]))
            w_r_med = float(np.median([skel_s[fk]["f_c"] for fk in ("1", "2", "3", "4")]))
            f_pos_r = meta["r_med"] + 0.75
            accept_k = (
                abs(w_k_med - w_r_med) <= 0.85
                and abs((w_k_med + 0.40) - f_pos_r) <= 1.30
                and (meta["r_lo"] - 1.0 <= w_k_med <= meta["r_hi"] + 2.0)
            )
            is_gt = f"{b['m']}:{b['bi']}" in gt_clip_bks
            if accept_k:
                bf_gated.append(mb_kling["beat_frames"][i])
                gated_flags.append(True)
                n_accept += 1
                if is_gt:
                    n_gt_accept += 1
            else:
                bf_gated.append(mb_sharp["beat_frames"][i])
                gated_flags.append(False)
                n_fallback += 1
                if is_gt:
                    n_gt_fallback += 1

        runs_gated = []
        for r_lo, r_hi, _, pm, im in mb_sharp["run_bundles"]:
            runs_gated.append((r_lo, r_hi, bf_gated[r_lo:r_hi], pm, im))
        mb_gated = {
            "beat_frames": bf_gated,
            "run_bundles": runs_gated,
            "is_kling_flags": gated_flags,
            "stats": {
                "accept": n_accept, "fallback": n_fallback,
                "gt_accept": n_gt_accept, "gt_fallback": n_gt_fallback,
            },
        }
        print(f"[{tag}:kling_gated] All kept: accept={n_accept}, fallback={n_fallback} | Golden: accept={n_gt_accept}, fallback={n_gt_fallback}", flush=True)
        modes["kling"] = mb_kling
        modes["kling_gated"] = mb_gated

    ai_frames.clear()
    real_frames_g.clear()
    sharp_frames_g.clear()
    ai_masks.clear()
    real_masks_g.clear()
    if isinstance(neck_band_real, dict):
        neck_band_real.clear()

    return {
        "tag": tag,
        "bt": bt,
        "all_beats": kept_beats,
        "aud": aud_sync,
        "meta_real": meta_real,
        "sheet_imgs_sharp": sheet_imgs_sharp,
        "H_real_map": H_real_map,
        "key_specs": key_specs,
        "key_specs_old": key_specs_old,
        "skel_fns": skel_fns,
        "modes": modes,
    }


# ---------------------------------------------------------------------------
# 8. Evaluation, Runner, and Blind Rerank Contact Sheet
# ---------------------------------------------------------------------------
def eval_predictions(gt_beats, pred_map):
    ex = near = top3_ex = top3_nr = sk1_ex = sk2_ex = boom_ex = boom_tot = chik_ex = chik_tot = sb_ex = sb_tot = 0
    for b in gt_beats:
        key = (b["clip"], b["beatKey"])
        cands = pred_map[key]
        t_true = b["tab"]
        t1 = cands[0]
        is_ex = (t1 == t_true)
        is_nr = is_lookalike(t1, t_true)
        is_t3_ex = (t_true in cands[:3])
        is_t3_nr = any(is_lookalike(c, t_true) for c in cands[:3])
        if is_ex:
            ex += 1
            if b["clip"] == "sk1":
                sk1_ex += 1
            else:
                sk2_ex += 1
        if is_nr:
            near += 1
        if is_t3_ex:
            top3_ex += 1
        if is_t3_nr:
            top3_nr += 1
        if b["role"] == "BOOM":
            boom_tot += 1
            if is_ex:
                boom_ex += 1
        else:
            chik_tot += 1
            if is_ex:
                chik_ex += 1
        if b["is_single_bass"]:
            sb_tot += 1
            if is_ex:
                sb_ex += 1
    return {
        "ex": ex, "near": near, "top3_ex": top3_ex, "top3_nr": top3_nr,
        "sk1_ex": sk1_ex, "sk2_ex": sk2_ex,
        "boom_ex": boom_ex, "boom_tot": boom_tot,
        "chik_ex": chik_ex, "chik_tot": chik_tot,
        "sb_ex": sb_ex, "sb_tot": sb_tot,
    }


def run_ablation(
    clips_data, mode_key, grips, grip_to_cid=None, use_old_key=False,
    v3_key_mode=False, use_struck_audio=False, use_lookalike=False, use_coarse_pos=False,
    aud_weight=1.40, vis_weight=1.0, filter_sb_skel=False,
):
    pred_map = {}
    full_info = {}
    for cd in clips_data:
        tag = cd["tag"]
        mb = cd["modes"][mode_key]
        kspecs = cd["key_specs_old"] if use_old_key else cd["key_specs"]
        sfns = cd["skel_fns"]
        if filter_sb_skel:
            sfns = [(lambda g, _f=fn: 0.0 if g.get("family") == "single_bass" else _f(g)) for fn in sfns]
        kflags = mb["is_kling_flags"]
        for r_lo, r_hi, rbf, pm, im in mb["run_bundles"]:
            res = solve_sequence_custom(
                grips, rbf, cd["aud"], kspecs[r_lo:r_hi],
                pm, im, sfns[r_lo:r_hi],
                meta_map=cd["meta_real"],
                is_kling_flags=kflags[r_lo:r_hi],
                grip_to_cid=grip_to_cid,
                v3_key_mode=v3_key_mode,
                use_struck_audio=use_struck_audio,
                use_lookalike=use_lookalike,
                use_coarse_pos=use_coarse_pos,
                aud_weight=aud_weight,
                vis_weight=vis_weight,
            )
            for local_i, b in enumerate(cd["all_beats"][r_lo:r_hi]):
                rk, _, _ = res[local_i]
                bk = f"{b['m']}:{b['bi']}"
                tabs = ["-".join("x" if x < 0 else str(x) for x in g["frets"]) for _, _, _, g in rk[:5]]
                pred_map[(tag, bk)] = tabs
                full_info[(tag, bk)] = (b, rk)
    return pred_map, full_info


def draw_clean_neck_crop(fr_sharp, bt, H_mat, x_lo=100, x_hi=920, tw=480, th=210):
    vis = fr_sharp.copy()
    wN, w12 = bt["wNut"], bt["w12"]
    for s in range(6):
        pa = P.apply_H_pts(H_mat, np.float32([P.pl(0.0, P.STR_V[s], wN, w12)]))[0]
        pb = P.apply_H_pts(H_mat, np.float32([P.pl(float(P.uOf(16)), P.STR_V[s], wN, w12)]))[0]
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), (255, 220, 140), 1, cv2.LINE_AA)
    # Fretwire reference ticks & labels outside fingers (along top border)
    for fnum in (1, 3, 5, 7, 9, 10, 12):
        u_f = float(P.uOf(fnum))
        pa = P.apply_H_pts(H_mat, np.float32([P.pl(u_f, 0.0, wN, w12)]))[0]
        pb = P.apply_H_pts(H_mat, np.float32([P.pl(u_f, 1.0, wN, w12)]))[0]
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), (140, 210, 255), 1, cv2.LINE_AA)
        u_mid = 0.5 * (float(P.uOf(fnum - 1)) + u_f)
        plbl = P.apply_H_pts(H_mat, np.float32([P.pl(u_mid, -0.14, wN, w12)]))[0]
        lx, ly = int(plbl[0]) - 6, int(plbl[1]) + 4
        if x_lo + 10 < lx < x_hi - 20 and 120 < ly < 430:
            cv2.putText(vis, str(fnum), (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 240, 120), 1, cv2.LINE_AA)
    return cv2.resize(vis[110:440, x_lo:x_hi], (tw, th), interpolation=cv2.INTER_AREA)


def render_blind_rerank_sheet(clips_data, gt_beats, info_map, model_label):
    cd_by_tag = {cd["tag"]: cd for cd in clips_data}
    ambiguous = []
    for idx_b, gb in enumerate(gt_beats):
        key = (gb["clip"], gb["beatKey"])
        _, rk = info_map[key]
        p1 = float(rk[0][0])
        s1 = float(rk[0][3]["tot"])
        s2 = float(rk[1][3]["tot"]) if len(rk) > 1 else s1 - 10.0
        margin = s1 - s2
        if p1 < 0.70 or margin < 1.5:
            ambiguous.append((margin, idx_b, gb, rk))

    ambiguous.sort(key=lambda x: (x[0], x[1]))
    selected = sorted(ambiguous[:16], key=lambda x: x[1])
    sheet_ids = [gb["id"] for _, _, gb, _ in selected]

    tw, img_h = 480, 210
    hdr_h, ftr_h = 28, 66
    tiles = []
    for _, _, gb, rk in selected:
        tag = gb["clip"]
        cd = cd_by_tag[tag]
        b_meta, _ = info_map[(tag, gb["beatKey"])]
        fi = b_meta["fi_sync"]
        fr = cd["sheet_imgs_sharp"][fi]
        H_mat = cd["H_real_map"][fi]
        crop = draw_clean_neck_crop(fr, cd["bt"], H_mat, x_lo=100, x_hi=920, tw=tw, th=img_h)

        hdr = np.full((hdr_h, tw, 3), (24, 28, 36), np.uint8)
        peaks_s = cd["aud"][fi]["peaks_str"]
        cv2.putText(hdr, f"{gb['id']} ({gb['role']}) | {peaks_s}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 240, 255), 1, cv2.LINE_AA)

        ftr = np.full((ftr_h, tw, 3), (20, 23, 30), np.uint8)
        for j in range(min(3, len(rk))):
            pr, sv_j, sa_j, g_j = rk[j]
            tab_j = "-".join("x" if x < 0 else str(x) for x in g_j["frets"])
            line = f"[{j+1}] {g_j['name']:10s} {tab_j:14s} ({pr*100:4.1f}%)"
            cv2.putText(ftr, line, (10, 18 + j * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 242, 250), 1, cv2.LINE_AA)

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
        f"BLIND TOP-3 RE-RANK ({model_label} | {len(sheet_ids)} uncertain beats | Clean Real+Sharp)",
        (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA,
    )
    out_path = os.path.join(ART, "v32_blind_rerank_sheet.jpg")
    cv2.imwrite(out_path, np.vstack([title_bar] + rows_img), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"Saved blind re-rank sheet: {out_path} ({len(sheet_ids)} beats)", flush=True)
    return sheet_ids


def _format_top3_list(rk):
    out = []
    for pr, sv, sa, g in rk[:3]:
        out.append({
            "name": g["name"],
            "tab": "-".join("x" if x < 0 else str(x) for x in g["frets"]),
            "prob": round(float(pr), 4),
            "tot": round(float(g["tot"]), 4),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    gt = json.load(open(os.path.join(HERE, "golden_test_set.json"), "r", encoding="utf-8"))
    gt_beats = gt["beats"]
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]

    wilor_box = [None]
    parity_box = [False]
    print(f"=== Preparing synced (-240ms) v3.2 bundles (full={args.full}, bs={args.batch_size}) ===", flush=True)
    sk1_data = prepare_clip_data(rec, 0, "sk1", gt_beats, wilor_box, parity_box, full=args.full, batch_size=args.batch_size)
    sk2_data = prepare_clip_data(rec, 1, "sk2", gt_beats, wilor_box, parity_box, full=args.full, batch_size=args.batch_size)
    clips_data = [sk1_data, sk2_data]
    wilor_box[0] = None

    base_grips_old = P.apply_peerie_willie_style_bias(P.build_playable_grip_dictionary())
    rule_grips_v30 = P.apply_peerie_willie_style_bias(build_hand_rule_grip_library())
    rule_grips_v31 = apply_peerie_willie_style_bias_v3(build_hand_rule_grip_library())
    grip_to_cid = build_lookalike_classes(rule_grips_v31)
    n_classes = len(set(grip_to_cid.values()))
    print(f"\nGrip libs: base={len(base_grips_old)}, rule={len(rule_grips_v31)} -> {n_classes} lookalike classes", flush=True)

    old_raw = json.loads(subprocess.check_output(["git", "show", "4fc4c7c:data/voicings/sk1.json"], cwd=REPO).decode("utf-8"))
    old_pred_map = {}
    for b in gt_beats:
        bk = b["beatKey"]
        old_pred_map[(b["clip"], bk)] = [c["tab"] for c in old_raw["beats"][bk]["cands"]]

    ablation_specs = [
        ("0.  Old Live Baseline (v2)", old_pred_map, None),
    ]

    has_kling = ("kling" in sk1_data["modes"]) and ("kling" in sk2_data["modes"])
    if has_kling:
        pA, _ = run_ablation(
            clips_data, "kling", base_grips_old, use_old_key=True,
            v3_key_mode=False, use_struck_audio=False, use_lookalike=False, use_coarse_pos=False,
            aud_weight=1.40, vis_weight=1.0, filter_sb_skel=False,
        )
        ablation_specs.append(("A.  Sync -240ms only (Kling + base + old Dm)", pA, None))

    pB, _ = run_ablation(
        clips_data, "real_sharp", rule_grips_v30, use_old_key=False,
        v3_key_mode=True, use_struck_audio=False, use_lookalike=False, use_coarse_pos=False,
        aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
    )
    ablation_specs.append(("B.  Key Fix Bb + Rule Grips (real_sharp, v3.0)", pB, None))

    pC, _ = run_ablation(
        clips_data, "real_sharp", rule_grips_v30, use_old_key=False,
        v3_key_mode=True, use_struck_audio=True, use_lookalike=False, use_coarse_pos=False,
        aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
    )
    ablation_specs.append(("C.  + Struck-String Audio v3.2 (real_sharp)", pC, None))

    pD, _ = run_ablation(
        clips_data, "real_sharp", rule_grips_v31, grip_to_cid=grip_to_cid, use_old_key=False,
        v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=False,
        aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
    )
    ablation_specs.append(("D.  + Lookalike Collapse & Fixed Prior", pD, None))

    pE1, _ = run_ablation(
        clips_data, "real", rule_grips_v31, grip_to_cid=grip_to_cid, use_old_key=False,
        v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=True,
        aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
    )
    ablation_specs.append(("E1. Full v3.2 (real)", pE1, None))

    pE2, info_E2 = run_ablation(
        clips_data, "real_sharp", rule_grips_v31, grip_to_cid=grip_to_cid, use_old_key=False,
        v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=True,
        aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
    )
    ablation_specs.append(("E2. Full v3.2 (real_sharp)", pE2, info_E2))

    info_E4 = None
    if has_kling:
        pE3, _ = run_ablation(
            clips_data, "kling", rule_grips_v31, grip_to_cid=grip_to_cid, use_old_key=False,
            v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=True,
            aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
        )
        ablation_specs.append(("E3. Full v3.2 (kling)", pE3, None))

        pE4, info_E4 = run_ablation(
            clips_data, "kling_gated", rule_grips_v31, grip_to_cid=grip_to_cid, use_old_key=False,
            v3_key_mode=True, use_struck_audio=True, use_lookalike=True, use_coarse_pos=True,
            aud_weight=1.90, vis_weight=0.85, filter_sb_skel=True,
        )
        ablation_specs.append(("E4. Full v3.2 (kling_gated)", pE4, info_E4))

    rows = [(lbl, eval_predictions(gt_beats, pm)) for lbl, pm, _ in ablation_specs]

    print("\n" + "=" * 134)
    print(f"{'Ablation':44s} | {'Exact':12s} | {'Ex+Near':12s} | {'Top3 Ex':12s} | {'Top3 Nr':12s} | {'sk1':5s} | {'sk2':5s} | {'BOOM':5s} | {'CHIK':5s} | {'SB':4s}")
    print("-" * 134)
    for label, ev in rows:
        print(
            f"{label:44s} | "
            f"{ev['ex']:2d}/40 ({ev['ex']*100/40:4.1f}%) | "
            f"{ev['near']:2d}/40 ({ev['near']*100/40:4.1f}%) | "
            f"{ev['top3_ex']:2d}/40 ({ev['top3_ex']*100/40:4.1f}%) | "
            f"{ev['top3_nr']:2d}/40 ({ev['top3_nr']*100/40:4.1f}%) | "
            f"{ev['sk1_ex']:2d}/20 | "
            f"{ev['sk2_ex']:2d}/20 | "
            f"{ev['boom_ex']:2d}/{ev['boom_tot']:2d} | "
            f"{ev['chik_ex']:2d}/{ev['chik_tot']:2d} | "
            f"{ev['sb_ex']:2d}/{ev['sb_tot']:2d}"
        )
    print("=" * 134)

    gated_stats = {}
    if has_kling:
        gated_stats = {
            "sk1": sk1_data["modes"]["kling_gated"]["stats"],
            "sk2": sk2_data["modes"]["kling_gated"]["stats"],
        }
        print(f"\nkling_gated stats: {json.dumps(gated_stats)}", flush=True)

    ev_E2 = dict(rows)["E2. Full v3.2 (real_sharp)"]
    if has_kling:
        ev_E4 = dict(rows)["E4. Full v3.2 (kling_gated)"]
        use_e4 = (ev_E4["ex"], ev_E4["near"], ev_E4["top3_ex"]) >= (ev_E2["ex"], ev_E2["near"], ev_E2["top3_ex"])
    else:
        use_e4 = False
    best_lbl = "E4. Full v3.2 (kling_gated)" if use_e4 else "E2. Full v3.2 (real_sharp)"
    best_info = info_E4 if use_e4 else info_E2

    sheet_ids = render_blind_rerank_sheet(clips_data, gt_beats, best_info, best_lbl)
    print(f"Blind re-rank beat IDs ({len(sheet_ids)}): {sheet_ids}", flush=True)

    cd_by_tag = {cd["tag"]: cd for cd in clips_data}
    out_beats = []
    for gb in gt_beats:
        key = (gb["clip"], gb["beatKey"])
        b_meta, rk2 = info_E2[key]
        fi = b_meta["fi_sync"]
        m2 = float(rk2[0][3]["tot"]) - (float(rk2[1][3]["tot"]) if len(rk2) > 1 else -999.0)
        item = {
            "id": gb["id"],
            "clip": gb["clip"],
            "beatKey": gb["beatKey"],
            "role": gb["role"],
            "fi_sync": fi,
            "peaks_str": cd_by_tag[gb["clip"]]["aud"][fi]["peaks_str"],
            "true_tab": gb["tab"],
            "true_is_single_bass": gb["is_single_bass"],
            "E2_top3": _format_top3_list(rk2),
            "E2_margin": round(m2, 4),
        }
        if info_E4 is not None:
            _, rk4 = info_E4[key]
            m4 = float(rk4[0][3]["tot"]) - (float(rk4[1][3]["tot"]) if len(rk4) > 1 else -999.0)
            item["E4_top3"] = _format_top3_list(rk4)
            item["E4_margin"] = round(m4, 4)
        out_beats.append(item)

    out_json_path = os.path.join(CACHE_DIR, "v32_results.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ablation_table": [{"label": lbl, **ev} for lbl, ev in rows],
                "kling_gated_stats": gated_stats,
                "blind_sheet_model": best_lbl,
                "blind_sheet_ids": sheet_ids,
                "beats": out_beats,
            },
            f,
            indent=2,
        )
    print(f"Saved results JSON: {out_json_path}", flush=True)


if __name__ == "__main__":
    main()
