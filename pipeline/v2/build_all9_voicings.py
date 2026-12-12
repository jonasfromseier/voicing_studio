"""Generate beat-locked (boom-chik 8th + active 16th) Bayesian Audio-Visual Fret-Probability
+ Anatomical Finger JSONs for ALL 9 HD clips (tom1, tom2, sk1, sk2, tj, r1a, r1b, r2, jig)!
Outputs:
  - /home/antigravity/voicing-studio/data/voicings/<tag>.json (9 compact JSON files)
  - <ART>/all9_voicing_dots_audit.jpg (visual verification across ALL 9 clips!)
"""
import os

import json, math, os, sys
import cv2
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, pl, H_from_row, apply_H_pts
from proto_voicing_v2 import (
    OPEN_MIDI, STR_NAMES, STR_V, NOTE_NAMES, identify_chord, decode_hand_mask,
    get_frame_H, make_rectifier, build_clean_rect_bg, analyze_audio_beats,
    draw_players_eye_pov,
)

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
OUT_DIR = REPO + "data/voicings/"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_visual_scores_v4(fr, hm, bg_rect, M_rect, geom, is_bw=False):
    """Hardened visual cell scores with strict above-rail thumb strip v in [-0.48..-0.18]."""
    W_r, H_r, u_lo, u_hi, v_lo, v_hi = geom
    r_fr = cv2.warpPerspective(fr, M_rect, (W_r, H_r), flags=cv2.INTER_LINEAR)
    r_hm = cv2.warpPerspective(hm, M_rect, (W_r, H_r), flags=cv2.INTER_NEAREST) > 127

    diff = np.linalg.norm(r_fr.astype(np.float32) - bg_rect.astype(np.float32), axis=2)
    if is_bw:
        gray = cv2.cvtColor(r_fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bright_skin = np.clip((gray - 85.0) / 70.0, 0.0, 1.0)
        hand_p = np.clip(0.55 * np.clip((diff - 20.0) / 42.0, 0.0, 1.0) + 0.45 * bright_skin, 0.0, 1.0)
        hand_p *= r_hm.astype(np.float32)
    else:
        b = r_fr[..., 0].astype(np.float32)
        r = r_fr[..., 2].astype(np.float32)
        skin = np.clip(((r - b) - 14.0) / 28.0, 0.0, 1.0) * np.clip((r - 65.0) / 55.0, 0.0, 1.0)
        d_cue = np.clip((diff - 22.0) / 42.0, 0.0, 1.0)
        hand_p = np.clip(skin * (0.45 + 0.55 * d_cue), 0.0, 1.0) * r_hm.astype(np.float32)

    hand_p = cv2.GaussianBlur(hand_p, (5, 5), 1.0)

    def u2x(u):
        return int(round(np.clip((u - u_lo) / (u_hi - u_lo) * (W_r - 1), 0, W_r - 1)))

    def v2y(v):
        return int(round(np.clip((v - v_lo) / (v_hi - v_lo) * (H_r - 1), 0, H_r - 1)))

    occ = np.zeros((6, 18), dtype=np.float64)
    tip = np.zeros((6, 18), dtype=np.float64)
    thumb_f = np.zeros(18, dtype=np.float64)

    # STRICT above-rail thumb strip: v in [-0.48 .. -0.18] (only genuine thumb-over clears this cleanly!)
    yt0, yt1 = v2y(-0.48), v2y(-0.18)
    for f in range(1, 17):
        xa = u2x(float(uOf(max(0.05, f - 0.82))))
        xb = u2x(float(uOf(f - 0.08)))
        if xb <= xa + 1:
            xb = xa + 2
        # Thumb-over only physically happens up to fret 9!
        thumb_f[f] = float(np.percentile(hand_p[yt0:yt1, xa:xb], 75)) if f <= 9 else 0.0

        for s in range(6):
            vc = STR_V[s]
            ya, yb = v2y(vc - 0.075), v2y(vc + 0.075)
            occ_val = float(np.mean(hand_p[ya:yb, xa:xb]))
            occ[s, f] = occ_val

            y_ab0, y_ab1 = v2y(vc - 0.20), v2y(vc - 0.07)
            above_occ = float(np.mean(hand_p[y_ab0:y_ab1, xa:xb]))
            top_bonus = max(0.0, occ_val - 0.80 * above_occ)

            if s == 0 and thumb_f[f] > 0.40:
                tip[s, f] = min(1.0, max(occ_val, 0.85 * thumb_f[f] + 0.20 * occ_val))
            else:
                tip[s, f] = min(1.0, 0.78 * occ_val + 0.28 * top_bonus)

    for s in range(6):
        max_blk = float(np.max(occ[s, 1:]))
        occ[s, 0] = max(0.0, 1.0 - 1.45 * max_blk)
        tip[s, 0] = occ[s, 0]

    return occ, tip, thumb_f, hand_p


def solve_posterior_v4(occ, tip, thumb_f, sal, role, prev_post=None, hand_still=0.0):
    role_w = np.array([1.00, 1.00, 0.88, 0.48, 0.35, 0.28]) if role == "boom" else np.array([0.60, 0.88, 1.00, 1.00, 1.00, 0.96])

    fret_mass = occ[:, 1:17].sum(axis=0) + 0.75 * thumb_f[1:17]
    best_w, best_m = 1, -1.0
    for w_lo in range(1, 13):
        m = float(fret_mass[w_lo - 1:w_lo + 4].sum())
        if m > best_m:
            best_m = m
            best_w = w_lo
    w_hi = best_w + 4

    raw_p = np.zeros((6, 18), dtype=np.float64)
    for s in range(6):
        for f in range(18):
            midi = OPEN_MIDI[s] + f
            aud = float(sal[midi - 36]) if 36 <= midi <= 84 else 0.0
            if f == 0:
                if occ[s, 0] >= 0.45 and aud >= 0.32:
                    raw_p[s, 0] = min(0.95, occ[s, 0] * (aud ** 0.85) * (1.05 if (role == "boom" and s <= 2) else 0.80) * role_w[s])
            else:
                if f < best_w or f > w_hi:
                    continue
                vis = tip[s, f]
                if occ[s, f] < 0.24 and not (s == 0 and thumb_f[f] >= 0.40):
                    continue
                p = (0.26 * vis + 0.74 * (vis ** 0.62) * (aud ** 0.58)) * (0.62 + 0.38 * role_w[s])
                if s == 0 and thumb_f[f] >= 0.42 and aud >= 0.30:
                    p = min(0.98, p + 0.24 * thumb_f[f] * aud)
                raw_p[s, f] = min(0.98, max(0.0, p))

    if prev_post is not None and hand_still > 0.35:
        alpha_t = 0.36 * hand_still
        present = (occ >= 0.24)
        present[:, 0] = (occ[:, 0] >= 0.45)
        raw_p = np.where(present, np.clip((1.0 - alpha_t) * raw_p + alpha_t * prev_post, 0.0, 0.98), raw_p)

    # Return primary + optional secondary uncertainty dots per string
    out = np.zeros((6, 18), dtype=np.float64)
    primary = {}
    for s in range(6):
        order = np.argsort(raw_p[s])[::-1]
        f0, p0 = int(order[0]), float(raw_p[s, order[0]])
        if p0 >= 0.22:
            out[s, f0] = p0
            primary[(s, f0)] = True
            f1, p1 = int(order[1]), float(raw_p[s, order[1]])
            if p1 >= 0.34 and p1 >= 0.72 * p0 and abs(f1 - f0) == 1:
                out[s, f1] = p1 * 0.62
                primary[(s, f1)] = False
    return out, primary


def assign_fingers_v4(fretted_list, primary, thumb_f):
    """Assign T/1/2/3/4/O ONLY to primary per-string winners (secondary uncertainty dots stay unlabeled!),
    and enforce anatomical thumb-over rule (at most ONE 'T' on E6 when f <= 9 & f <= f_min + 2)."""
    labels = {}
    prim_fretted = [(s, f, p) for (s, f, p) in fretted_list if primary.get((s, f), False)]
    f_all = [f for _, f, _ in prim_fretted if f > 0]
    f_min_all = min(f_all) if f_all else 1

    rem = []
    thumb_used = False
    for s, f, p in prim_fretted:
        if f == 0:
            labels[(s, f)] = "O"
        elif s == 0 and not thumb_used and f <= 9 and f <= f_min_all + 2 and thumb_f[f] >= 0.40:
            labels[(s, f)] = "T"
            thumb_used = True
        else:
            rem.append((s, f, p))

    if not rem:
        return labels
    f_min = min(f for _, f, _ in rem)
    at_min = [x for x in rem if x[1] == f_min]
    others = sorted([x for x in rem if x[1] > f_min], key=lambda x: (x[1], x[0]))
    if len(at_min) >= 2 and len(others) <= 3:
        for s, f, _ in at_min:
            labels[(s, f)] = "1"
        f_pool = ["2", "3", "4"]
        for i, (s, f, _) in enumerate(others):
            labels[(s, f)] = f_pool[min(i, len(f_pool) - 1)]
    else:
        rem_sorted = sorted(rem, key=lambda x: (x[1], x[0]))
        f_pool = ["1", "2", "3", "4"]
        used = set()
        for i, (s, f, _) in enumerate(rem_sorted):
            df = f - f_min
            cand = min(3, df)
            while cand in used and cand < 3:
                cand += 1
            if cand in used:
                cand = min(3, i)
            used.add(cand)
            labels[(s, f)] = f_pool[cand]
    return labels


def process_clip(tag, ri, ci, recs):
    rec = recs[ri]
    clip = rec["hdClips"][ci]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    is_bw = rec["id"].startswith("tom_")
    t0_eff = clip.get("aiT0") or clip["t0"]

    beats = []
    for meas in rec["measures"]:
        for b in meas["beats"]:
            if b["t"] >= t0_eff + 0.08 and b["t"] <= clip["t1"] - 0.08:
                beats.append({**b, "meas": meas["num"]})

    print(f"\n[{tag}] processing {len(beats)} beats in [{t0_eff:.2f}..{clip['t1']:.2f}s]...", flush=True)
    tuning, events = analyze_audio_beats(REPO + rec["audio"]["guitar"], t0_eff, clip["t1"], beats)
    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hand_tag = clip.get("aiHand") or clip["hand"]
    hdata = json.load(open(REPO + f"data/hands/{hand_tag}.json"))
    bg_rect, geom = build_clean_rect_bg(cap, clip, hdata["f"], wN, w12)

    prev_post, prev_hp = None, None
    out_events = []
    audit_sample = None

    for ei, ev in enumerate(events):
        t_eval = min(ev["end"] - 0.015, ev["t"] + 0.055)
        fi = int(round((t_eval - clip["t0"]) * clip["fps"]))
        fi = max(0, min(len(hdata["f"]) - 1, fi))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        H_f = get_frame_H(clip, fi, wN, w12)
        M_rect, _ = make_rectifier(H_f, wN, w12)
        hm = decode_hand_mask(hdata["f"][fi])
        occ, tip, thumb_f, hp = extract_visual_scores_v4(fr, hm, bg_rect, M_rect, geom, is_bw=is_bw)
        still = float(np.clip(1.0 - np.mean(np.abs(hp - prev_hp)) * 7.5, 0.0, 1.0)) if prev_hp is not None else 0.0
        post, primary = solve_posterior_v4(occ, tip, thumb_f, ev["sal"], ev["role"], prev_post, still)
        fretted = [(s, f, float(post[s, f])) for s in range(6) for f in range(18) if post[s, f] >= 0.22]
        labels = assign_fingers_v4(fretted, primary, thumb_f)
        notes_p = [(OPEN_MIDI[s] + f, p, s <= 1) for s, f, p in fretted if p >= 0.28 and primary.get((s, f), False)]
        chord = identify_chord(notes_p)

        dots_json = [
            [int(s), int(f), round(float(p), 2), labels.get((s, f), ""), 1 if primary.get((s, f), False) else 0]
            for (s, f, p) in sorted(fretted, key=lambda z: (z[0], -z[2]))
        ]
        out_events.append({
            "t": round(float(ev["t"]), 3),
            "e": round(float(ev["end"]), 3),
            "m": int(ev["meas"]),
            "s": ev["sub"],
            "r": "b" if ev["role"] == "boom" else "c",
            "g": ev["grid"],
            "ch": chord,
            "d": dots_json,
        })

        # Save a great representative chik frame around 45% through clip for visual audit sheet!
        if audit_sample is None and ei >= int(0.42 * len(events)) and ev["role"] == "chik" and len(fretted) >= 3:
            audit_sample = (ev, fi, fr, H_f, post, labels, chord, fretted)

        prev_post, prev_hp = post, hp
    cap.release()

    out_path = OUT_DIR + f"{tag}.json"
    payload = {
        "tag": tag,
        "tuningCents": round(tuning * 100.0, 1),
        "events": out_events,
    }
    json.dump(payload, open(out_path, "w"), separators=(",", ":"))
    n_ok = sum(1 for x in out_events if len(x["d"]) > 0)
    n_16 = sum(1 for x in out_events if x["g"] != "8")
    print(f"  [{tag}] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | {len(out_events)} events ({n_16//2} 16th-splits) | recall {n_ok}/{len(out_events)} ({100*n_ok/max(1,len(out_events)):.1f}%)", flush=True)

    # Render audit row
    if audit_sample is None:
        return None
    ev, fi, fr, H_f, post, labels, chord, fretted = audit_sample
    vis = fr.copy()
    role = ev["role"]
    col = (60, 195, 255) if role == "boom" else (110, 255, 175)
    for s, f, p in fretted:
        u_dot = 0.0 if f == 0 else (0.5 * float(uOf(1)) if f == 1 else float(uOf(f - 0.35)))
        pt = apply_H_pts(H_f, np.float32([pl(u_dot, STR_V[s], wN, w12)]))[0]
        px, py = int(round(pt[0])), int(round(pt[1]))
        rad = int(round(5 + 9 * p))
        ov = vis.copy()
        cv2.circle(ov, (px, py), rad + 6, col, -1, cv2.LINE_AA)
        vis = cv2.addWeighted(ov, 0.30 * p, vis, 1.0 - 0.30 * p, 0)
        ov2 = vis.copy()
        if f == 0:
            cv2.circle(ov2, (px, py), rad, col, 2, cv2.LINE_AA)
        else:
            cv2.circle(ov2, (px, py), rad, col, -1, cv2.LINE_AA)
        vis = cv2.addWeighted(ov2, min(0.95, 0.22 + 0.78 * p), vis, max(0.05, 0.78 - 0.78 * p), 0)
        lbl = labels.get((s, f), "")
        if lbl and p >= 0.40:
            cv2.putText(vis, lbl, (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 12, 16), 2, cv2.LINE_AA)

    cL = cv2.resize(vis[110:440, 120:920], (480, 197), interpolation=cv2.INTER_AREA)
    note_str = " ".join(f"{STR_NAMES[s]}:f{f}({int(p*100)}%)" for s, f, p in sorted(fretted, key=lambda z: -z[2])[:4])
    cv2.putText(cL, f"{tag} M{ev['meas']} {ev['sub']} ({role.upper()}) [{chord}] {note_str}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(cL, f"{tag} M{ev['meas']} {ev['sub']} ({role.upper()}) [{chord}] {note_str}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cR = draw_players_eye_pov(post, labels, chord, role, W=320, H=197)
    return np.hstack([cL, cR])


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])

    all_clips = [
        ("tom1", 0, 0),
        ("tom2", 0, 1),
        ("sk1",  1, 0),
        ("sk2",  1, 1),
        ("tj",   2, 0),
        ("r1a",  3, 0),
        ("r1b",  3, 1),
        ("r2",   3, 2),
        ("jig",  4, 0),
    ]
    rows = []
    for tag, ri, ci in all_clips:
        row = process_clip(tag, ri, ci, recs)
        if row is not None:
            rows.append(row)
    out_img = f"{ART}/all9_voicing_dots_audit.jpg"
    cv2.imwrite(out_img, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("\nSaved", out_img, flush=True)


if __name__ == "__main__":
    main()
