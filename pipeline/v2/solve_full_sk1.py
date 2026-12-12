"""Run Option 1 voicing solver across the full 28s sk1 clip (all 83 beats, M24 3 - M34 4),
save <REPO>/data/voicings/sk1.json, and render a 12-beat sampling overview proof sheet.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from wilor_mini.models.wilor import WiLor

SCRATCH = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

sys.path.insert(0, SCRATCH)
import poc_grip_solver_sk1 as P


def format_sal_peaks(aud_item):
    if "peaks_str" in aud_item:
        return aud_item["peaks_str"]
    sal = aud_item["sal"]
    midi_nm = lambda m_idx: f"{P.NOTE_NAMES[(36 + m_idx) % 12]}{(36 + m_idx) // 12 - 1}"

    bass_bins = sorted([(float(sal[m]), m) for m in range(4, 21) if sal[m] > 0.8], reverse=True)
    if not bass_bins:
        best_bm = int(np.argmax(sal[4:21])) + 4
        if sal[best_bm] > 0.1:
            bass_bins = [(float(sal[best_bm]), best_bm)]

    treb_bins = sorted([(float(sal[m]), m) for m in range(21, 41) if sal[m] > 0.8], reverse=True)
    if not treb_bins:
        used_b = {m for _, m in bass_bins[:2]}
        treb_bins = sorted([(float(sal[m]), m) for m in range(4, 41) if sal[m] > 0.8 and m not in used_b], reverse=True)

    bass_str = " ".join(f"{midi_nm(m)}({v:.1f})" for v, m in bass_bins[:2]) or "none"
    treb_str = " ".join(f"{midi_nm(m)}({v:.1f})" for v, m in treb_bins[:2]) or "none"
    return f"Bass: {bass_str} | Full: {treb_str}"


def draw_dual_scoreboard(bname, fi, role, rk_vk, rk_full, aud_item, tw=470, th=180):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    cv2.putText(im, f"{bname} (f={fi}, {role.upper()}) VIS+KEY vs FULL", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 240, 250), 1, cv2.LINE_AA)

    cv2.putText(im, "Vis+Key (Key of A) Top 3:", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 195, 235), 1, cv2.LINE_AA)
    y = 52
    for ri, (pr, sv, _, g) in enumerate(rk_vk[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (240, 210, 110) if ri == 0 else (155, 165, 180)
        cv2.putText(im, f"v#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f}]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        y += 17

    cv2.putText(im, "Full (Key+ResAud+Seq) Top 3:", (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (125, 240, 175), 1, cv2.LINE_AA)
    y = 124
    for ri, (pr, sv, sa, g) in enumerate(rk_full[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (110, 255, 175) if ri == 0 else (155, 165, 180)
        cv2.putText(im, f"f#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f} a{sa:+.1f}]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        y += 17

    cv2.putText(im, format_sal_peaks(aud_item), (10, th - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def main():
    grips = P.apply_peerie_willie_style_bias(P.build_playable_grip_dictionary())
    print(f"Loaded grip dictionary: {len(grips)} grips (gentle Peerie Willie bias)", flush=True)

    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]
    clip = rec["hdClips"][0]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H_canon)
    neck_core = P.poly_fill_mask(H_canon, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0

    hdata = json.load(open(os.path.join(REPO, "data/hands/sk1_ai.json"), "r", encoding="utf-8"))
    n_frames = len(hdata["f"])
    t0_clip, t1_clip, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])

    all_beats = []
    seen_fis = {}
    for m in rec["measures"]:
        for bi, b in enumerate(m["beats"]):
            b_dur = min(0.32, max(0.08, float(b["end"]) - float(b["t"])))
            mid = float(b["t"]) + 0.5 * b_dur
            if t0_clip <= mid <= t1_clip:
                fi = max(0, min(n_frames - 1, int(round((mid - t0_clip) * fps))))
                role = (b.get("role") or ("chik" if bi % 2 else "boom")).lower()
                bname = f"M{m['num']} {b['sub']} {role.upper()}"
                all_beats.append({
                    "m": int(m["num"]),
                    "bi": int(bi),
                    "sub": b["sub"],
                    "role": role,
                    "bname": bname,
                    "t": float(b["t"]),
                    "end": float(b["end"]),
                    "fi": fi,
                })
                seen_fis[fi] = bname

    print(f"Collected {len(all_beats)} beats across sk1 [{t0_clip}..{t1_clip}s] ({len(seen_fis)} unique frames)", flush=True)

    full_cache_p = os.path.join(SCRATCH, "sk1_full_wilor_cache.json")
    seed_cache_p = os.path.join(SCRATCH, "sk1_m26_m28_wilor_cache.json")
    wilor_cache = {}
    if os.path.exists(seed_cache_p):
        wilor_cache.update(json.load(open(seed_cache_p, "r", encoding="utf-8")))
    if os.path.exists(full_cache_p):
        wilor_cache.update(json.load(open(full_cache_p, "r", encoding="utf-8")))

    needed_fis = sorted([fi for fi in seen_fis.keys() if str(fi) not in wilor_cache])
    print(f"WiLoR cache hits: {len(seen_fis) - len(needed_fis)} | uncached to run: {len(needed_fis)}", flush=True)

    cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
    if needed_fis:
        torch.set_num_threads(2)
        model = WiLor(
            mano_model_path=P.WILOR_DIR + "MANO_RIGHT_clean.pkl",
            mano_mean_path=P.WILOR_DIR + "mano_mean_params.npz",
            focal_length=5000, image_size=256,
        )
        model.load_state_dict(
            torch.load(P.WILOR_DIR + "wilor_final.ckpt", map_location="cpu", weights_only=False)["state_dict"],
            strict=False,
        )
        model.eval()
        for idx_n, fi in enumerate(needed_fis, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok, f"Could not read frame {fi}"
            hm = P.decode_mask(hdata["f"][fi])
            bb = P.hand_bbox_from_frame(hm, neck_core)
            kp2d = P.run_wilor_2d(model, fr, bb)
            wilor_cache[str(fi)] = kp2d.tolist()
            if idx_n % 10 == 0 or idx_n == len(needed_fis):
                print(f"  WiLoR progress: {idx_n}/{len(needed_fis)} (f={fi})", flush=True)
            if idx_n % 15 == 0 or idx_n == len(needed_fis):
                with open(full_cache_p, "w", encoding="utf-8") as cf:
                    json.dump(wilor_cache, cf)
    else:
        with open(full_cache_p, "w", encoding="utf-8") as cf:
            json.dump(wilor_cache, cf)

    import neural_amt as NA
    aud = NA.extract_neural_amt_beats("sk1", os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]), all_beats, clip_t0=t0_clip, clip_t1=t1_clip)

    beat_frames = []
    for b in all_beats:
        kp2d = np.array(wilor_cache[str(b["fi"])], dtype=np.float64)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        beat_frames.append((b["bname"], b["fi"], b["role"], skel, fw_lo, fw_hi))

    # Measure fretboard hand stillness between every BOOM -> CHIK pair in the canonical AI video
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames_gray = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    neck_band = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
    pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], neck_band, beat_frames)
    inter_motion = P.compute_inter_beat_motion(frames_gray, hdata["f"], neck_band, beat_frames)
    n_hold = sum(1 for v in pair_motion.values() if v[0] >= 0.50)
    n_move = sum(1 for v in pair_motion.values() if v[0] < 0.15)
    print(f"BOOM->CHIK visual motion gate: {len(pair_motion)} pairs | HOLD={n_hold}, SOFT={len(pair_motion)-n_hold-n_move}, MOVE={n_move}", flush=True)

    import fiddle_skeleton as FS
    _, skel_fns = FS.get_clip_skeleton_bias_fns(
        os.path.join(SCRATCH, "fiddle_skel_skinner.json"),
        rec,
        os.path.join(REPO, rec["audio"]["violin"].split("?")[0]),
        key_fn=lambda mn: (2, True) if mn >= 67 else (9, False),
        all_beats=all_beats,
        strength=0.45,
    )

    res_vk = P.solve_sequence(grips, beat_frames, aud=None, key_pc=9, aud_weight=0.0)
    res_fl = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=9, aud_weight=1.40, pair_motion=pair_motion, inter_motion=inter_motion, skeleton_bias_fns=skel_fns)

    out_beats = {}
    by_measure = {}
    for idx, b in enumerate(all_beats):
        rk_vk, _, _ = res_vk[idx]
        rk_fl, mg_fl, pm_fl = res_fl[idx]
        peaks = aud[b["fi"]].get("peaks_str") or format_sal_peaks(aud[b["fi"]])
        cands = []
        for pr, sv, sa, g in rk_fl[:4]:
            cands.append({
                "name": g["name"],
                "frets": [int(x) for x in g["frets"]],
                "fg": [f if f is not None else "" for f in g["fingers"]],
                "tab": "-".join("x" if x < 0 else str(x) for x in g["frets"]),
                "pr": round(float(pr), 3),
            })
        key_id = f"{b['m']}:{b['bi']}"
        out_beats[key_id] = {
            "m": b["m"],
            "bi": b["bi"],
            "sub": b["sub"],
            "role": b["role"],
            "fi": b["fi"],
            "t": round(b["t"], 3),
            "end": round(b["end"], 3),
            "peaks": peaks,
            "cands": cands,
        }
        by_measure.setdefault(b["m"], []).append((b["sub"], cands[0]["name"], cands[0]["tab"], int(round(cands[0]["pr"] * 100))))

    os.makedirs(os.path.join(REPO, "data/voicings"), exist_ok=True)
    out_json_p = os.path.join(REPO, "data/voicings/sk1.json")
    payload = {
        "recId": rec["id"],
        "clipTag": "sk1",
        "key": "A Major",
        "keyPc": 9,
        "t0": t0_clip,
        "t1": t1_clip,
        "beats": out_beats,
    }
    with open(out_json_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"\nSaved {out_json_p} ({len(out_beats)} beats, {os.path.getsize(out_json_p)} bytes)", flush=True)

    print("\n=== FULL sk1 PROGRESSION SUMMARY (M24 - M36) ===")
    for m_num in sorted(by_measure.keys()):
        items = " | ".join(f"{sub}:{nm}({tab})" for sub, nm, tab, _ in by_measure[m_num])
        print(f"  M{m_num:2d}: {items}")

    # Render 12-beat sampling proof sheet across repaired bars M25..M36
    sample_targets = [
        (25, "1"), (26, "1"),
        (26, "3"), (27, "1"),
        (28, "1"), (29, "1"),
        (29, "3"), (29, "4"),
        (30, "1"), (31, "1"),
        (35, "1"), (36, "1"),
    ]
    rows = []
    for sm, ssub in sample_targets:
        match_idx = next((i for i, b in enumerate(all_beats) if b["m"] == sm and b["sub"] == ssub), None)
        if match_idx is None:
            continue
        b = all_beats[match_idx]
        fi = b["fi"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok
        _, _, _, skel, _, _ = beat_frames[match_idx]
        rk_vk, _, _ = res_vk[match_idx]
        rk_fl, mg_fl, pm_fl = res_fl[match_idx]
        p1 = P.draw_panel1_skeleton(fr, skel, bt, H_canon)
        p2 = P.draw_panel2_prob_tab(rk_fl, mg_fl, pm_fl, b["role"])
        p3 = draw_dual_scoreboard(b["bname"], fi, b["role"], rk_vk, rk_fl, aud[fi])
        cv2.rectangle(p1, (0, 0), (p1.shape[1], 22), (18, 20, 25), -1)
        cv2.putText(p1, f"{b['bname']} (f={fi}) WiLoR Z=0", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([p1, p2, p3]))
    cap.release()

    out_jpg = os.path.join(ART, "sk1_full83_overview.jpg")
    cv2.imwrite(out_jpg, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_jpg}", flush=True)


if __name__ == "__main__":
    main()
