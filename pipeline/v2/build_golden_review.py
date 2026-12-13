#!/usr/bin/env python3
"""Build data/golden_review.json and pipeline/v2/golden_review_key.json for the
blind 72-beat Golden Grip Review across all 4 clips (sk1, sk2, tom1, tom2).
"""
import json
import os
import pickle
import random
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import poc_grip_solver_sk1 as P  # noqa: E402
from build_ab_widget_data import draw_neck_crop_b64  # noqa: E402
from build_gh_ab_v2 import render_bar_spec_b64  # noqa: E402
from grip_library_experiments import ABSTAIN  # noqa: E402
from rebuild_fullneck_ai import M_3x3, gimbal_M  # noqa: E402
from rollout_marg6_gimbal import fill_poses  # noqa: E402

SEED = 20261213
PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

CLIP_CONFIGS = [
    ("sk1", "Skinner 1", "skinner", 1, 0, "sk1", 0, True, (5, 4, 11)),
    ("sk2", "Skinner 2", "skinner", 1, 1, "sk1", 1, True, (6, 4, 10)),
    ("tom1", "Tom 1", "tom", 0, 0, "tom", 2, False, (5, 3, 10)),
    ("tom2", "Tom 2", "tom", 0, 1, "tom", 3, False, (4, 2, 8)),
]

AV_OFFSET = {
    "sk1": -0.250,   # original 1999 VHS recording has video ~250ms ahead of audio
    "sk2": -0.270,   # same recording, ~270ms ahead in the reel section
    "tom1": 0.0,
    "tom2": 0.0,
}
EXTRA_FRAME_OFFSETS = [-3, -2, -1, 1, 2]  # 0 is embedded in golden_review.json


def midi_str(m):
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def extract_detected_audio(p_midi):
    bass = None
    for m in range(40, 65):
        p = float(p_midi[m - 21])
        if p >= 0.28:
            bass = {"note": midi_str(m), "midi": int(m), "pct": int(round(p * 100))}
            break
    hits = [
        (float(p_midi[m - 21]), m)
        for m in range(40, 77)
        if float(p_midi[m - 21]) >= 0.18
    ]
    hits.sort(key=lambda x: (-x[0], x[1]))
    top8 = sorted(hits[:8], key=lambda x: x[1])
    notes = [{"note": midi_str(m), "midi": int(m), "pct": int(round(p * 100))} for p, m in top8]
    return bass, notes


def render_frame_pair(f_idx, cap_ai, cap_real, P_fill, is_canon, H_canon, wN, w12, target_w=560, target_h=182, ai_cache=None, real_cache=None):
    n_frames = len(P_fill)
    fi = max(0, min(n_frames - 1, int(f_idx)))

    if ai_cache is not None and fi in ai_cache:
        fr_ai = ai_cache[fi]
    else:
        cap_ai.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok_a, fr_ai = cap_ai.read()
        assert ok_a, f"Failed reading ai frame {fi}"
        if ai_cache is not None:
            ai_cache[fi] = fr_ai
    if is_canon:
        fr_ai_crop_src = fr_ai
        H_ai = H_canon
    else:
        M_a = gimbal_M(P_fill[fi], 960, 540)
        H_ai = M_3x3(M_a) @ P.H_from_row(P_fill[fi], wN, w12)
        fr_ai_crop_src = cv2.warpAffine(
            fr_ai, M_a, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    img_ai = draw_neck_crop_b64(fr_ai_crop_src, H_ai, wN, w12, target_w=target_w, target_h=target_h)

    if real_cache is not None and fi in real_cache:
        fr_real = real_cache[fi]
    else:
        cap_real.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok_r, fr_real = cap_real.read()
        assert ok_r, f"Failed reading real frame {fi}"
        if real_cache is not None:
            real_cache[fi] = fr_real
    M_r = gimbal_M(P_fill[fi], 960, 540)
    H_r = M_3x3(M_r) @ P.H_from_row(P_fill[fi], wN, w12)
    fr_real_g = cv2.warpAffine(
        fr_real, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    img_real = draw_neck_crop_b64(fr_real_g, H_r, wN, w12, target_w=target_w, target_h=target_h)
    return img_real, img_ai


def clip_of(fk, m):
    if fk == "tom":
        return "tom1" if m <= 13 else "tom2"
    return "sk1" if m <= 36 else "sk2"


def load_pre_audit(fk):
    raw = subprocess.check_output(
        ["git", "show", f"4fc4c7c:data/voicings/{fk}.json"],
        cwd=REPO,
    )
    return json.loads(raw.decode("utf-8"))


def main():
    rng = random.Random(SEED)

    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    cur_vo = {
        fk: json.load(open(os.path.join(REPO, f"data/voicings/{fk}.json"), "r", encoding="utf-8"))
        for fk in ("sk1", "tom")
    }
    pre_vo = {fk: load_pre_audit(fk) for fk in ("sk1", "tom")}
    ov = json.load(open(os.path.join(HERE, "visual_audit_overrides.json"), "r", encoding="utf-8"))
    caps = pickle.load(open(os.path.join(HERE, "solver_inputs_cache.pkl"), "rb"))

    audio_bank = {}
    items = []
    key_items = []
    counts_by_clip = {}
    counts_by_stratum = {"fix": 0, "low_margin": 0, "kept": 0}

    def ensure_bar_audio(rec_key, rec, m_obj):
        akey = f"{rec_key}_M{m_obj['num']}"
        if akey in audio_bank:
            return akey
        beats_m = m_obj["beats"]
        m_t0 = max(0.0, float(beats_m[0]["t"]) - 0.12)
        m_t1 = float(beats_m[-1]["end"]) + 0.18
        dur = min(3.2, max(1.4, m_t1 - m_t0))
        prefix = "media/margaret1" if rec_key == "skinner" else "media/tom"
        g100_fs = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
        audio_bank[akey] = {
            "t0": round(m_t0, 3),
            "dur": round(dur, 3),
            "g100": f"{prefix}_guitar.mp3?v=2",
            "g50": f"{prefix}_guitar_50.mp3?v=2",
            "m100": f"{prefix}_mix.mp3?v=2",
            "m50": f"{prefix}_mix_50.mp3?v=2",
            "spec": render_bar_spec_b64(g100_fs, m_t0, dur),
        }
        return akey

    for tag, clip_label, rec_key, rec_idx, clip_idx, fk, cap_idx, is_canon, quotas in CLIP_CONFIGS:
        rec = recs[rec_idx]
        clip = rec["hdClips"][clip_idx]
        bt = rec["boardTracks"]
        wN, w12 = bt["wNut"], bt["w12"]
        m_map = {int(m["num"]): m for m in rec["measures"]}
        cap = caps[cap_idx]
        aud = cap["aud"]

        # Map (m, sub) -> (key_pc, is_minor)
        key_lookup = {}
        if cap.get("key_specs") is not None:
            for bf, ks in zip(cap["beat_frames"], cap["key_specs"]):
                parts = bf[0].split()
                key_lookup[(int(parts[0][1:]), parts[1])] = (int(ks[0]), bool(ks[1]))

        # Partition non-abstain beats of this clip into 3 strata
        strata = {"fix": [], "low_margin": [], "kept": []}
        cur_beats = cur_vo[fk]["beats"]
        pre_beats = pre_vo[fk]["beats"]
        abstain_set = ABSTAIN[fk]
        ov_keys = ov[fk]

        clip_keys = [
            k for k, b in cur_beats.items()
            if clip_of(fk, int(b["m"])) == tag and k not in abstain_set
        ]
        clip_keys.sort(key=lambda k: (int(cur_beats[k]["m"]), int(cur_beats[k]["bi"])))

        for k in clip_keys:
            pc = pre_beats[k]["cands"]
            margin = float(pc[0]["pr"]) - (float(pc[1]["pr"]) if len(pc) > 1 else 0.0)
            if k in ov_keys:
                strata["fix"].append((k, margin))
            elif margin < 0.08:
                strata["low_margin"].append((k, margin))
            else:
                strata["kept"].append((k, margin))

        # Draw quotas, preferring unused half-bars (m, bi // 2) first
        used_half_bars = set()
        selected = []  # list of (k, stratum, margin)
        for s_name, q in zip(("fix", "low_margin", "kept"), quotas):
            pool = list(strata[s_name])
            rng.shuffle(pool)
            picked = []
            leftovers = []
            for k, margin in pool:
                b = cur_beats[k]
                hb = (int(b["m"]), int(b["bi"]) // 2)
                if hb not in used_half_bars and len(picked) < q:
                    picked.append((k, s_name, margin))
                    used_half_bars.add(hb)
                else:
                    leftovers.append((k, margin))
            for k, margin in leftovers:
                if len(picked) >= q:
                    break
                b = cur_beats[k]
                hb = (int(b["m"]), int(b["bi"]) // 2)
                picked.append((k, s_name, margin))
                used_half_bars.add(hb)
            assert len(picked) == q, f"{tag} {s_name}: needed {q}, got {len(picked)}"
            selected.extend(picked)

        # Sort selected beats cleanly by (m, bi)
        selected.sort(key=lambda x: (int(cur_beats[x[0]]["m"]), int(cur_beats[x[0]]["bi"])))

        cap_ai = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
        cap_real = cv2.VideoCapture(os.path.join(REPO, clip["src"].split("?")[0]))
        P_fill = fill_poses(clip["p"])
        H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12) if is_canon else None
        t0_clip = float(clip["t0"])
        fps = float(clip["fps"])
        n_frames = len(P_fill)
        ai_cache, real_cache = {}, {}
        clip_frames = {}

        counts_by_clip[tag] = len(selected)
        for k, s_name, margin in selected:
            counts_by_stratum[s_name] += 1
            b = cur_beats[k]
            pb = pre_beats[k]
            m_num = int(b["m"])
            bi_num = int(b["bi"])
            old_fi = int(b["fi"])
            sub = b["sub"]
            role = str(b.get("role", "boom")).upper()

            # Blind union of pre-audit top-4, audited top-1, and (for sk1/sk2 CHIK) prev-boom top-1
            pre4 = pb["cands"][:4]
            cur0 = b["cands"][0]
            raw_cands = list(pre4) + [cur0]
            if tag in ("sk1", "sk2") and role == "CHIK" and bi_num > 0:
                prev_k = f"{m_num}:{bi_num - 1}"
                if prev_k in pre_beats and pre_beats[prev_k]["cands"]:
                    raw_cands.append(pre_beats[prev_k]["cands"][0])
                if prev_k in cur_beats and cur_beats[prev_k]["cands"]:
                    raw_cands.append(cur_beats[prev_k]["cands"][0])

            seen_tabs = set()
            opts = []
            for c in raw_cands:
                t = c["tab"]
                if t in seen_tabs:
                    continue
                seen_tabs.add(t)
                opts.append({
                    "name": c["name"],
                    "tab": t,
                    "frets": [int(x) for x in c["frets"]],
                })
            rng.shuffle(opts)

            akey = ensure_bar_audio(rec_key, rec, m_map[m_num])
            a_bank = audio_bank[akey]
            a_t0 = a_bank["t0"]
            a_item = aud[old_fi]
            beat_start_rel = round(max(0.0, float(a_item["t_snap"]) - a_t0), 3)
            beat_end_rel = round(max(beat_start_rel + 0.08, float(a_item["t_stop"]) - a_t0), 3)
            assert 0.0 <= beat_start_rel < beat_end_rel <= a_bank["dur"] + 0.05, (
                f"{tag} {k}: bounds ({beat_start_rel}, {beat_end_rel}) vs dur {a_bank['dur']}"
            )

            # Compute synced video frame: 80ms after pick onset + per-clip VHS A/V offset
            t_sync = float(a_item["t_snap"]) + 0.080 + AV_OFFSET[tag]
            fi_sync = max(0, min(n_frames - 1, int(round((t_sync - t0_clip) * fps))))

            item_id = f"{tag}_{m_num}_{bi_num}"
            img_real, img_ai = render_frame_pair(
                fi_sync, cap_ai, cap_real, P_fill, is_canon, H_canon, wN, w12,
                target_w=560, target_h=182, ai_cache=ai_cache, real_cache=real_cache,
            )
            clip_frames[item_id] = {}
            for df in EXTRA_FRAME_OFFSETS:
                ex_real, ex_ai = render_frame_pair(
                    fi_sync + df, cap_ai, cap_real, P_fill, is_canon, H_canon, wN, w12,
                    target_w=500, target_h=162, ai_cache=ai_cache, real_cache=real_cache,
                )
                clip_frames[item_id][str(df)] = {"real": ex_real, "ai": ex_ai}

            pc, is_minor = key_lookup.get((m_num, sub), (int(cap["key_pc"]), bool(cap["is_minor"])))
            key_str = f"Key of {PC_NAMES[pc]}{'m' if is_minor else ''}"

            bass, notes = extract_detected_audio(a_item["P_midi"])
            boom_bass = None
            if role == "CHIK" and bi_num > 0:
                prev_k = f"{m_num}:{bi_num - 1}"
                if prev_k in cur_beats:
                    prev_fi = int(cur_beats[prev_k]["fi"])
                    if prev_fi in aud:
                        boom_bass, _ = extract_detected_audio(aud[prev_fi]["P_midi"])

            items.append({
                "id": item_id,
                "clip": tag,
                "clipLabel": clip_label,
                "beatKey": k,
                "m": m_num,
                "bi": bi_num,
                "sub": sub,
                "role": role,
                "key": key_str,
                "fps": int(round(fps)),
                "frameOffsets": [-3, -2, -1, 0, 1, 2],
                "audioKey": akey,
                "beatStart": beat_start_rel,
                "beatEnd": beat_end_rel,
                "peaks": a_item["peaks_str"],
                "bass": bass,
                "boomBass": boom_bass,
                "notes": notes,
                "imgReal": img_real,
                "imgAi": img_ai,
                "options": opts,
            })

            key_items.append({
                "id": item_id,
                "clip": tag,
                "fk": fk,
                "beatKey": k,
                "m": m_num,
                "bi": bi_num,
                "sub": sub,
                "stratum": s_name,
                "fi_sync": fi_sync,
                "fi_old": old_fi,
                "av_offset_s": AV_OFFSET[tag],
                "pre_top1_tab": pre4[0]["tab"],
                "pre_top1_name": pre4[0]["name"],
                "pre_margin": round(margin, 4),
                "audit_top1_tab": cur0["tab"],
                "audit_top1_name": cur0["name"],
                "shuffled_tabs": [o["tab"] for o in opts],
            })

        cap_ai.release()
        cap_real.release()
        ai_cache.clear()
        real_cache.clear()

        frames_path = os.path.join(REPO, f"data/golden_frames_{tag}.json")
        with open(frames_path, "w", encoding="utf-8") as f:
            json.dump(clip_frames, f, separators=(",", ":"))
        print(f"Saved {frames_path} ({os.path.getsize(frames_path)/1024.0:.1f} KB, {len(clip_frames)} beats)")

    out_public = os.path.join(REPO, "data/golden_review.json")
    with open(out_public, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "audio": audio_bank, "items": items}, f, separators=(",", ":"))

    out_key = os.path.join(HERE, "golden_review_key.json")
    with open(out_key, "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED,
            "counts": {
                "total": len(items),
                "by_clip": counts_by_clip,
                "by_stratum": counts_by_stratum,
            },
            "items": key_items,
        }, f, indent=2)

    size_kb = os.path.getsize(out_public) / 1024.0
    print(f"Saved {out_public} ({size_kb:.1f} KB), {len(items)} items")
    print(f"Saved {out_key}")
    print(f"By clip: {counts_by_clip} | By stratum: {counts_by_stratum}")


if __name__ == "__main__":
    main()
