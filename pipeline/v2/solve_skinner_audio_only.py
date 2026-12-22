#!/usr/bin/env python3
"""Solve the 55 non-closeup (audio-only) bars of Margaret & Willie's Skinner MSR
using the verified Z6 audio-only solver (Peerie Willie style rules + high-E muting +
neck<=10 habit + movable shapes from other 4 tunes & 40 hand-checked Skinner beats +
smooth neck flow & boom-chik pairing), preserving all 216 camera+audio beats untouched.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import bench_solver_v3 as B  # noqa: E402
import fiddle_skeleton as FS  # noqa: E402
import neural_amt as NA  # noqa: E402
from hand_rule_grips import build_hand_rule_grip_library  # noqa: E402


def frets_from_tab(tab):
    return [-1 if x == "x" else int(x) for x in tab.split("-")]


def tab_from_frets(frets):
    return "-".join("x" if x < 0 else str(x) for x in frets)


def shape_sig(frets):
    snd = [(s, f) for s, f in enumerate(frets) if f >= 0]
    if len(snd) == 1:
        s, f = snd[0]
        return ("open_sb", s) if f == 0 else ("sb", s)
    if any(f == 0 for _, f in snd):
        return ("open", tuple(frets))
    fmin = min(f for _, f in snd)
    return ("mov", tuple(-1 if f < 0 else (f - fmin) for f in frets))


def grip_neck_center(g):
    pos = [f for f in g["frets"] if f > 0]
    return float(np.mean(pos)) if pos else 1.0


def lowest_sf(frets):
    for s, f in enumerate(frets):
        if f >= 0:
            return (s, f)
    return (-1, -1)


def neck_zone_pen_hard10(frets):
    pos = [f for f in frets if f > 0]
    if not pos:
        return 0.0
    mx = max(pos)
    mn = min(pos)
    pen = 0.0
    if mx > 11:
        pen += 3.00 + 0.80 * (mx - 11)
    if mx > 9:
        pen += 0.20 * (mx - 9)
    if mn > 7:
        pen += 0.15 * (mn - 7)
    return pen


def is_bc_pair(b0, b1):
    return (
        b0["m"] == b1["m"]
        and (b0["bi"] % 2 == 0)
        and b1["bi"] == b0["bi"] + 1
    )


def build_pw_shape_bonus_fn(gt_beats, extra_overrides=None):
    """Build Peerie Willie movable-shape bonus from the other 4 video-verified tunes
    plus all hand-checked Skinner beats (40 close-up beats + user-confirmed overrides, 3x weight).
    """
    counts = Counter()
    for fn in ("tj.json", "reels.json", "jigs.json", "tom.json"):
        d = json.load(open(os.path.join(REPO, "data/voicings", fn), "r", encoding="utf-8"))
        for v in d["beats"].values():
            if v.get("cands"):
                counts[shape_sig(frets_from_tab(v["cands"][0]["tab"]))] += 1
    for b in gt_beats:
        counts[shape_sig(frets_from_tab(b["tab"]))] += 3
    if extra_overrides:
        for ed in extra_overrides.values():
            if ed and ed.get("tab"):
                counts[shape_sig(frets_from_tab(ed["tab"]))] += 3

    boost_scale = 0.55
    unseen_pen = 0.30

    def bonus_fn(sig):
        c = counts.get(sig, 0)
        if c > 0:
            return boost_scale * (0.75 + 0.38 * math.log(c))
        return -unseen_pen

    return bonus_fn, counts


def collapse_lookalike_audio_only(cands, grip_to_cid, shape_counts=None):
    """Consistent canonical representative per lookalike class for audio-only mode.
    Audio alone cannot reliably distinguish a muted inner string (e.g. 5-x-7-6-5-x vs 5-7-7-6-5-x),
    so pick one consistent canonical Peerie Willie shape per class across beats.
    """
    if not cands:
        return cands
    groups = {}
    for item in cands:
        cid = grip_to_cid[tuple(item[4]["frets"])]
        groups.setdefault(cid, []).append(item)

    collapsed = []
    for members in groups.values():
        if len(members) == 1:
            collapsed.append(members[0])
            continue
        max_tot = max(x[0] for x in members)
        near = [x for x in members if x[0] >= max_tot - 2.60]
        has_e6_anchor = any(x[4]["frets"][0] > 0 for x in near)

        def rep_key(x):
            g = x[4]
            fr = g["frets"]
            n_snd = sum(1 for f in fr if f >= 0)
            rk = 0.08 * (x[0] - max_tot)
            if shape_counts is not None:
                c = shape_counts.get(shape_sig(fr), 0)
                if c > 0:
                    rk += 0.35 + 0.18 * math.log(c)
            if n_snd == 6 and fr[0] > 0 and fr[5] > 0:
                rk -= 0.80
            if fr[5] >= 0 and fr[0] > 0:
                rk -= 0.40
            if has_e6_anchor and fr[0] > 0:
                rk += 0.55
            if fr[0] > 0 and fr[5] == -1:
                rk += 0.25
            rk += 0.16 * min(5, n_snd)
            return rk

        rep = max(near, key=rep_key)
        collapsed.append((float(max_tot), rep[1], rep[2], rep[3], rep[4], rep[5]))

    collapsed.sort(key=lambda x: -x[0])
    return collapsed


def audio_only_forward_backward(
    node_cands, is_pair_edge, grip_to_cid, temp=1.2, top_k=28,
    same_pair_bonus=1.80, inter_same_bonus=0.65,
    same_chord_switch_pen_pair=4.50, same_chord_switch_pen_inter=3.50,
    pos_sigma=2.8, pos_weight=0.45,
):
    T = len(node_cands)
    if T <= 1:
        return node_cands

    pruned = [sorted(cs, key=lambda x: -x[0])[:top_k] for cs in node_cands]
    centers = [[grip_neck_center(c[4]) for c in cs] for cs in pruned]
    keys_f = [[tuple(c[4]["frets"]) for c in cs] for cs in pruned]
    keys_cid = [[grip_to_cid[tuple(c[4]["frets"])] for c in cs] for cs in pruned]
    keys_rq = [[(c[4]["root_pc"], c[4]["quality"]) for c in cs] for cs in pruned]
    is_sb = [[(c[4].get("family") == "single_bass") for c in cs] for cs in pruned]
    is_osb = [[(c[4].get("family") == "single_bass" and any(f == 0 for f in c[4]["frets"])) for c in cs] for cs in pruned]
    bass_pcs = [[int(c[4]["bass_midi"]) % 12 for c in cs] for cs in pruned]
    low_sf = [[lowest_sf(c[4]["frets"]) for c in cs] for cs in pruned]
    pcs_list = [[c[4]["pcs"] for c in cs] for cs in pruned]

    def trans_score(t_prev, i, t_cur, j):
        # Open low E (0-x-x-x-x-x) requires zero left-hand fret movement; open A only when adjacent chord is low
        o_prev = is_osb[t_prev][i] and (low_sf[t_prev][i] == (0, 0) or centers[t_cur][j] <= 3.5)
        o_cur = is_osb[t_cur][j] and (low_sf[t_cur][j] == (0, 0) or centers[t_prev][i] <= 3.5)
        if o_prev or o_cur:
            dc = 0.0
        else:
            dc = abs(centers[t_cur][j] - centers[t_prev][i])
        sc = -pos_weight * math.log1p((dc / pos_sigma) ** 2)
        within_pair = is_pair_edge[t_cur]
        if is_sb[t_prev][i]:
            if within_pair and not is_sb[t_cur][j]:
                bpc = bass_pcs[t_prev][i]
                if low_sf[t_prev][i] == low_sf[t_cur][j]:
                    # Single-bass boom plucking the exact bass fret of the paired chik grip
                    sc += 2.20
                elif low_sf[t_prev][i] == (0, 0) and (bpc in pcs_list[t_cur][j]):
                    sc += 1.45
                elif is_osb[t_prev][i] and (bpc in pcs_list[t_cur][j]):
                    sc += 0.90
                elif bpc in pcs_list[t_cur][j]:
                    sc += 0.80
                else:
                    sc += 0.30
            return sc
        if is_sb[t_cur][j]:
            # Alternating open low E bass or staying on the same bass fret into the next boom
            if low_sf[t_cur][j] == (0, 0) and (bass_pcs[t_cur][j] in pcs_list[t_prev][i]):
                sc += 0.55
            elif low_sf[t_prev][i] == low_sf[t_cur][j]:
                sc += 0.45
            return sc
        same_g = (keys_f[t_prev][i] == keys_f[t_cur][j]) or (keys_cid[t_prev][i] == keys_cid[t_cur][j])
        same_rq = (keys_rq[t_prev][i] == keys_rq[t_cur][j])
        same_bass = (bass_pcs[t_prev][i] == bass_pcs[t_cur][j])
        if same_g:
            sc += same_pair_bonus if within_pair else inter_same_bonus
        elif same_rq and same_bass:
            # Never switch fingerings on adjacent beats of the exact same chord + bass note
            sc -= same_chord_switch_pen_pair if within_pair else same_chord_switch_pen_inter
        elif same_rq and not same_bass:
            # Genuine bass walk / inversion on the same harmony (e.g. A -> A/C#) stays natural
            sc += 0.15 if not within_pair else 0.0
        return sc

    alpha = [[c[0] / temp for c in pruned[0]]]
    for t in range(1, T):
        prev_a = alpha[t - 1]
        cur_a = []
        for j, cj in enumerate(pruned[t]):
            vals = [prev_a[i] + trans_score(t - 1, i, t, j) / temp for i in range(len(pruned[t - 1]))]
            mv = max(vals)
            lse = mv + math.log(sum(math.exp(v - mv) for v in vals))
            cur_a.append(cj[0] / temp + lse)
        ma = max(cur_a)
        alpha.append([v - ma for v in cur_a])

    beta = [None] * T
    beta[T - 1] = [0.0] * len(pruned[T - 1])
    for t in range(T - 2, -1, -1):
        nxt_b = beta[t + 1]
        cur_b = []
        for i in range(len(pruned[t])):
            vals = [
                (pruned[t + 1][j][0] + trans_score(t, i, t + 1, j)) / temp + nxt_b[j]
                for j in range(len(pruned[t + 1]))
            ]
            mv = max(vals)
            lse = mv + math.log(sum(math.exp(v - mv) for v in vals))
            cur_b.append(lse)
        mb = max(cur_b)
        beta[t] = [v - mb for v in cur_b]

    out = []
    for t in range(T):
        c_new = []
        for i, item in enumerate(pruned[t]):
            tot_m = temp * (alpha[t][i] + beta[t][i])
            c_new.append((tot_m, item[1], item[2], item[3], item[4], item[5]))
        c_new.sort(key=lambda x: -x[0])
        out.append(c_new)
    return out


def solve_segment(
    seg_tag, seg_beats, guitar_mp3, violin_mp3, rec, skel_json,
    grips, grip_to_cid, tab_to_grip, shape_bonus_fn, shape_counts=None,
    left_anchor_tab=None, left_anchor_beat=None,
    right_anchor_tab=None, right_anchor_beat=None,
):
    temp = 1.2
    aud_weight = 1.90
    mute_high_e_pen = 0.75

    t0_seg = min(b["t"] for b in seg_beats)
    t1_seg = max(b["end"] for b in seg_beats)
    aud_map = NA.extract_neural_amt_beats(
        seg_tag, guitar_mp3, seg_beats, clip_t0=t0_seg, clip_t1=t1_seg
    )

    skinner_key_fn = lambda mn: (10, False) if mn >= 67 else (9, False)
    _, skel_fns = FS.get_clip_skeleton_bias_fns(
        skel_json, rec, violin_mp3, key_fn=skinner_key_fn, all_beats=seg_beats, strength=0.35
    )

    z_cache = [neck_zone_pen_hard10(g["frets"]) for g in grips]
    sh_cache = [shape_bonus_fn(shape_sig(g["frets"])) for g in grips]

    raw_all = []
    for idx, b in enumerate(seg_beats):
        fi = b["fi"]
        mn = int(b["m"])
        role = b["role"]
        # Tune-aware MSR style: March (1..33) = Boom-Chik, Strathspey (34..66) = All-Chiks driving chords, Reel (67..84) = Balanced
        is_strathspey = (34 <= mn <= 66)
        is_reel = (mn >= 67)
        aud_item = aud_map[fi]
        kp_i, im_i = skinner_key_fn(mn)
        sfn = skel_fns[idx]
        Pm_b = aud_item["P_midi"]

        cands = []
        for gi, g in enumerate(grips):
            is_sb = (g.get("family") == "single_bass")
            if is_sb and (role != "boom" or is_strathspey):
                # Strathspey (Bars 34-66) is all-chiks driving chords, not boom-chik single bass
                continue
            kp = B.v3_key_harmonic_prior(g, kp_i, is_minor=im_i)
            # In the Strathspey (all-chiks), score every grip as a full chord strum
            role_eff = "chik" if is_strathspey else role
            sa = B.score_grip_struck_audio(g, aud_item, role_eff)
            sb = 0.0 if is_sb else sfn(g)
            he_pen = (-mute_high_e_pen) if ((not is_sb) and g["frets"][5] >= 0) else 0.0
            tot = (kp + sb) + aud_weight * sa + float(g["prior"]) + he_pen + sh_cache[gi] - z_cache[gi]
            if is_sb:
                ls, lf = lowest_sf(g["frets"])
                if ls >= 2:
                    # Peerie Willie plays single bass booms on E6/A5, not the D4 string
                    tot -= 2.20
                elif ls == 0 and lf == 0:
                    # Prefer low open E (0-x-x-x-x-x) over high A-string E (x-7-x-x-x-x)
                    tot += 0.60
                elif ls == 1 and lf == 0:
                    # Avoid open A overriding fretted 5-x-x-x-x-x when hand sits at fret 5
                    tot -= 0.40
                elif ls == 1 and lf == 7:
                    tot -= 0.40
                bpc = int(g["bass_midi"]) % 12
                up_vals = sorted([float(Pm_b[m - 21]) for m in range(52, 77) if (m % 12) != bpc], reverse=True)
                max_up = up_vals[0] if up_vals else 0.0
                if is_reel:
                    # Bb Reel mixes walking single-bass booms (~45-55%) with full chord hits
                    tot += (-0.45 if max_up >= 0.55 else 1.30)
                else:
                    # March is classic Boom-Chik (~80% single bass on booms)
                    tot += (0.00 if max_up >= 0.68 else 3.00)
            cands.append((tot, 0.0, sa, kp + sb, g, g["fingers"]))
        cands = collapse_lookalike_audio_only(cands, grip_to_cid, shape_counts=shape_counts)
        raw_all.append(cands)

    # Optionally wrap with boundary camera-beat anchors so transitions across seams stay smooth
    chain_beats = list(seg_beats)
    chain_nodes = list(raw_all)
    offset = 0
    if left_anchor_tab and left_anchor_tab in tab_to_grip and left_anchor_beat is not None:
        ga = tab_to_grip[left_anchor_tab]
        chain_beats.insert(0, left_anchor_beat)
        chain_nodes.insert(0, [(10.0, 0.0, 0.0, 0.0, ga, ga["fingers"])])
        offset = 1
    if right_anchor_tab and right_anchor_tab in tab_to_grip and right_anchor_beat is not None:
        ga = tab_to_grip[right_anchor_tab]
        chain_beats.append(right_anchor_beat)
        chain_nodes.append([(10.0, 0.0, 0.0, 0.0, ga, ga["fingers"])])

    is_pair_edge = [False] * len(chain_beats)
    for idx in range(1, len(chain_beats)):
        if is_bc_pair(chain_beats[idx - 1], chain_beats[idx]):
            is_pair_edge[idx] = True

    solved_chain = audio_only_forward_backward(chain_nodes, is_pair_edge, grip_to_cid, temp=temp)
    solved = solved_chain[offset:offset + len(seg_beats)]

    entries = {}
    for idx, b in enumerate(seg_beats):
        bk = f"{b['m']}:{b['bi']}"
        c_list = solved[idx][:6]
        m_sc = c_list[0][0]
        ws = [math.exp((c[0] - m_sc) / temp) for c in c_list]
        w_sum = sum(ws) + 1e-12
        cands_out = []
        for wv, c in zip(ws[:4], c_list[:4]):
            g = c[4]
            cands_out.append({
                "name": g["name"],
                "frets": [int(x) for x in g["frets"]],
                "fg": [f if f is not None else "" for f in g["fingers"]],
                "tab": tab_from_frets(g["frets"]),
                "pr": round(float(wv / w_sum), 3),
            })
        entries[bk] = {
            "m": int(b["m"]),
            "bi": int(b["bi"]),
            "sub": b["sub"],
            "role": b["role"],
            "t": round(float(b["t"]), 3),
            "end": round(float(b["end"]), 3),
            "audioOnly": True,
            "peaks": aud_map[b["fi"]].get("peaks_str", ""),
            "cands": cands_out,
        }
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write merged 660-beat payload to data/voicings/sk1.json")
    args = ap.parse_args()

    t0 = time.time()
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = next(r for r in recs if r["id"] == "margaret_robertson_set1")

    live_path = os.path.join(REPO, "data/voicings/sk1.json")
    live_sk1 = json.load(open(live_path, "r", encoding="utf-8"))
    # Keep ONLY original non-audioOnly camera beats intact so reruns are idempotent!
    cam_beats = {k: v for k, v in live_sk1["beats"].items() if not v.get("audioOnly")}
    assert len(cam_beats) == 216, f"Expected 216 camera beats, got {len(cam_beats)}"
    n_chk = sum(1 for v in cam_beats.values() if v.get("checked"))
    assert n_chk == 40, f"Expected 40 checked beats, got {n_chk}"

    gt_beats = json.load(open(os.path.join(HERE, "golden_test_set.json"), "r", encoding="utf-8"))["beats"]
    ov_path = os.path.join(HERE, "user_voicing_overrides.json")
    ov_rec = (json.load(open(ov_path, "r", encoding="utf-8")).get(rec["id"]) or {}) if os.path.exists(ov_path) else {}
    v3_grips = B.apply_peerie_willie_style_bias_v3(build_hand_rule_grip_library())
    grip_to_cid = B.build_lookalike_classes(v3_grips)
    tab_to_grip = {tab_from_frets(g["frets"]): g for g in v3_grips}
    shape_bonus_fn, shape_counts = build_pw_shape_bonus_fn(gt_beats, extra_overrides=ov_rec)

    # Flatten all 660 beats in chronological order and partition missing beats into contiguous segments
    all_chron = []
    fid = 1
    for m in rec["measures"]:
        mn = int(m["num"])
        for bi, b in enumerate(m["beats"]):
            bk = f"{mn}:{bi}"
            all_chron.append({
                "fi": fid,
                "m": mn,
                "bi": bi,
                "sub": b["sub"],
                "role": str(b["role"]).lower(),
                "t": float(b["t"]),
                "end": float(b["end"]),
                "bk": bk,
            })
            fid += 1

    segments = []
    cur = []
    for idx, b in enumerate(all_chron):
        if b["bk"] not in cam_beats:
            if not cur:
                left_idx = idx - 1 if idx > 0 else None
                cur_meta = {"left_idx": left_idx, "beats": []}
            cur.append(b)
        else:
            if cur:
                cur_meta["beats"] = cur
                cur_meta["right_idx"] = idx
                segments.append(cur_meta)
                cur = []
    if cur:
        cur_meta["beats"] = cur
        cur_meta["right_idx"] = None
        segments.append(cur_meta)

    print(f"Found {len(segments)} audio-only segments covering {sum(len(s['beats']) for s in segments)} missing beats:", flush=True)
    for si, seg in enumerate(segments):
        bs = seg["beats"]
        print(f"  Seg {si+1}: {bs[0]['bk']}..{bs[-1]['bk']} ({len(bs)} beats, {bs[0]['t']:.1f}s..{bs[-1]['end']:.1f}s)", flush=True)

    guitar_mp3 = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
    violin_mp3 = os.path.join(REPO, rec["audio"]["violin"].split("?")[0])
    skel_json = os.path.join(HERE, "fiddle_skel_skinner.json")

    merged_beats = dict(cam_beats)
    for si, seg in enumerate(segments):
        bs = seg["beats"]
        l_beat = all_chron[seg["left_idx"]] if seg["left_idx"] is not None else None
        r_beat = all_chron[seg["right_idx"]] if seg["right_idx"] is not None else None
        l_tab = cam_beats[l_beat["bk"]]["cands"][0]["tab"] if (l_beat and l_beat["bk"] in cam_beats) else None
        r_tab = cam_beats[r_beat["bk"]]["cands"][0]["tab"] if (r_beat and r_beat["bk"] in cam_beats) else None

        entries = solve_segment(
            f"sk_ao{si+1}", bs, guitar_mp3, violin_mp3, rec, skel_json,
            v3_grips, grip_to_cid, tab_to_grip, shape_bonus_fn, shape_counts=shape_counts,
            left_anchor_tab=l_tab, left_anchor_beat=l_beat,
            right_anchor_tab=r_tab, right_anchor_beat=r_beat,
        )
        merged_beats.update(entries)
        print(f"[{time.time()-t0:.1f}s] Solved Seg {si+1} ({len(entries)} beats)", flush=True)

    assert len(merged_beats) == len(all_chron), f"Expected {len(all_chron)} beats, got {len(merged_beats)}"

    # Order merged_beats chronologically
    ordered_beats = {b["bk"]: merged_beats[b["bk"]] for b in all_chron}

    # Ensure consecutive audio-only beats in the exact same lookalike class use one consistent canonical grip
    chron_keys = [b["bk"] for b in all_chron]
    i = 0
    while i < len(chron_keys):
        bi = ordered_beats[chron_keys[i]]
        if not bi.get("audioOnly"):
            i += 1
            continue
        f0 = tuple(bi["cands"][0]["frets"])
        cid0 = grip_to_cid.get(f0)
        j = i + 1
        while j < len(chron_keys):
            bj = ordered_beats[chron_keys[j]]
            if not bj.get("audioOnly"):
                break
            fj = tuple(bj["cands"][0]["frets"])
            if grip_to_cid.get(fj) != cid0:
                break
            j += 1
        if j - i >= 2:
            tabs = [ordered_beats[chron_keys[k]]["cands"][0]["tab"] for k in range(i, j)]
            if len(set(tabs)) > 1:
                # Pick the most common (tie-break: more sounded strings, e.g. 5-7-7-6-5-x over 5-x-7-6-5-x)
                cnt = Counter(tabs)
                best_tab = max(
                    set(tabs),
                    key=lambda tb: (cnt[tb], sum(1 for x in frets_from_tab(tb) if x >= 0)),
                )
                best_cand = next(
                    ordered_beats[chron_keys[k]]["cands"][0]
                    for k in range(i, j)
                    if ordered_beats[chron_keys[k]]["cands"][0]["tab"] == best_tab
                )
                for k in range(i, j):
                    c0 = ordered_beats[chron_keys[k]]["cands"][0]
                    if c0["tab"] != best_tab:
                        ordered_beats[chron_keys[k]]["cands"][0] = {
                            "name": best_cand["name"],
                            "frets": list(best_cand["frets"]),
                            "fg": list(best_cand["fg"]),
                            "tab": best_cand["tab"],
                            "pr": c0["pr"],
                        }
        i = j

    # Apply persistent user-submitted voicing edits (locks them as checked=True)
    ov_path = os.path.join(HERE, "user_voicing_overrides.json")
    if os.path.exists(ov_path):
        ov_all = json.load(open(ov_path, "r", encoding="utf-8"))
        for bk, ed in (ov_all.get(rec["id"]) or {}).items():
            if bk not in ordered_beats:
                continue
            b_ent = ordered_beats[bk]
            new_c0 = {
                "name": ed["name"],
                "frets": [int(x) for x in ed["frets"]],
                "fg": [str(x or "") for x in ed.get("fg", [""] * 6)],
                "tab": ed["tab"],
                "pr": 1.0,
            }
            rest = [dict(c, pr=0.0) for c in b_ent.get("cands", []) if c["tab"] != new_c0["tab"]][:3]
            b_ent["cands"] = [new_c0] + rest
            b_ent["checked"] = True

    # Print clean bar-by-bar summary of audio-only bars
    print("\n=== AUDIO-ONLY BARS SUMMARY (Skinner MSR) ===", flush=True)
    for m in rec["measures"]:
        mn = int(m["num"])
        m_bs = [ordered_beats[f"{mn}:{bi}"] for bi in range(len(m["beats"]))]
        if all(not x.get("audioOnly") for x in m_bs):
            continue
        ktag = "A" if mn <= 66 else "Bb"
        # Compact chord changes per measure
        seq = []
        for x in m_bs:
            c0 = x["cands"][0]
            tag_ao = "" if x.get("audioOnly") else "[CAM]"
            lbl = f"{c0['name']}({c0['tab']}){tag_ao}"
            if not seq or seq[-1][1] != lbl:
                seq.append([x["sub"], lbl])
        items = " | ".join(f"{sub}:{lbl}" for sub, lbl in seq)
        print(f"  M{mn:2d} [{ktag:2s}]: {items}")

    n_ao = sum(1 for v in ordered_beats.values() if v.get("audioOnly"))
    n_cam = sum(1 for v in ordered_beats.values() if not v.get("audioOnly"))
    n_sb_ao = sum(1 for v in ordered_beats.values() if v.get("audioOnly") and "(bass)" in v["cands"][0]["name"])
    print(f"\nTotals: {len(ordered_beats)} beats | Camera+Audio: {n_cam} (checked={n_chk}) | Audio-only: {n_ao} (single-bass={n_sb_ao})", flush=True)

    out_payload = dict(live_sk1)
    out_payload["clipTag"] = "sk1+sk2+ao"
    out_payload["t0"] = round(float(all_chron[0]["t"]), 3)
    out_payload["t1"] = round(float(all_chron[-1]["end"]), 3)
    out_payload["beats"] = ordered_beats

    staged_p = "/tmp/skinner_v32_audit/sk1_full84_staged.json"
    os.makedirs(os.path.dirname(staged_p), exist_ok=True)
    with open(staged_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, separators=(",", ":"))
    os.replace(staged_p + ".tmp", staged_p)
    print(f"Staged {staged_p} ({os.path.getsize(staged_p)} bytes)", flush=True)

    if args.write:
        with open(live_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(out_payload, f, separators=(",", ":"))
        os.replace(live_path + ".tmp", live_path)
        print(f"Published {live_path} ({os.path.getsize(live_path)} bytes)", flush=True)


if __name__ == "__main__":
    main()
