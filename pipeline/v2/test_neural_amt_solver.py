"""A/B test: Current Resonance-Cancelled CQT vs Neural Guitar-to-MIDI Trio (guitar-gaps + guitar-fl + Basic Pitch ONNX)
integrated into the WiLoR 3D + >1-fret pairwise + Motion-Gate voicing solver on sk1 (all 99 beats) and tom1 (all 67 beats).
Caches raw neural probabilities to scratch/amt_cache_*.npz so tuning weights takes <2 seconds!
"""
import json
import os
import sys
import time
import cv2
import numpy as np

SCRATCH = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

sys.path.insert(0, SCRATCH)
import poc_grip_solver_sk1 as P
from bench_guitar_amt import run_basic_pitch_onnx, run_kong_guitar, midi_str
from rebuild_fullneck_ai import gimbal_M, M_3x3
from rollout_marg6_gimbal import fill_poses
from solve_sk2_and_tom import collect_clip_beats


def get_or_run_amt_ensemble(tag, audio_path, t0_clip, t1_clip):
    cache_p = os.path.join(SCRATCH, f"amt_cache_{tag}.npz")
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        return {
            "bp": (d["bp_t"], d["bp_f"], d["bp_o"]),
            "gaps": (d["gaps_t"], d["gaps_f"], d["gaps_o"]),
            "fl": (d["fl_t"], d["fl_f"], d["fl_o"]),
        }
    print(f"[{tag}] Running Neural Guitar-to-MIDI Trio on [{t0_clip:.1f}..{t1_clip:.1f}s]...", flush=True)
    t0 = time.time()
    bp = run_basic_pitch_onnx(audio_path, t0_clip, t1_clip, speed=1.0)
    gaps = run_kong_guitar("/tmp/guitar_amt/guitar-gaps.pth", audio_path, t0_clip, t1_clip, speed=1.0)
    fl = run_kong_guitar("/tmp/guitar_amt/guitar-fl.pth", audio_path, t0_clip, t1_clip, speed=1.0)
    print(f"[{tag}] Neural trio finished in {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(
        cache_p,
        bp_t=bp[0], bp_f=bp[1], bp_o=bp[2],
        gaps_t=gaps[0], gaps_f=gaps[1], gaps_o=gaps[2],
        fl_t=fl[0], fl_f=fl[1], fl_o=fl[2],
    )
    return {"bp": bp, "gaps": gaps, "fl": fl}


def extract_neural_amt_features(amt_dict, beats):
    """Aggregate neural guitar-to-MIDI frame + onset probabilities per beat.
    Returns dict fi -> {P_midi[88], P_onset[88], P_bass_pc[12], P_full_pc[12], top_notes_str}.
    MIDI index k = midi - 21 (so guitar E2=40 is k=19, E5=76 is k=55).
    """
    weights = [("gaps", 0.45), ("fl", 0.30), ("bp", 0.25)]
    out = {}
    for b in beats:
        t0, t1 = b["t"], min(b["end"], b["t"] + 0.24)
        p_midi = np.zeros(88, dtype=np.float64)
        p_onset = np.zeros(88, dtype=np.float64)
        for mk, w in weights:
            ts, fp, op = amt_dict[mk]
            idx = np.where((ts >= t0 - 0.015) & (ts <= t1))[0]
            if len(idx) == 0:
                idx = [int(np.argmin(np.abs(ts - 0.5 * (t0 + t1))))]
            f85 = np.percentile(fp[idx], 85, axis=0)
            o_mx = np.max(op[idx], axis=0)
            p_midi += w * (0.62 * f85 + 0.38 * o_mx)
            p_onset += w * o_mx

        p_bass_pc = np.zeros(12, dtype=np.float64)
        for m in range(40, 57):
            p_bass_pc[m % 12] = max(p_bass_pc[m % 12], p_midi[m - 21])
        p_full_pc = np.zeros(12, dtype=np.float64)
        for m in range(40, 77):
            p_full_pc[m % 12] = max(p_full_pc[m % 12], p_midi[m - 21])

        hits = sorted([(float(p_midi[m - 21]), m) for m in range(40, 77) if p_midi[m - 21] >= 0.16], reverse=True)
        top_str = " ".join(f"{midi_str(m)}({v:.2f})" for v, m in hits[:5]) or "none"
        out[b["fi"]] = {
            "P_midi": p_midi,
            "P_onset": p_onset,
            "P_bass_pc": p_bass_pc,
            "P_full_pc": p_full_pc,
            "top_str": top_str,
        }
    return out


def score_grip_neural_amt(g, amt_item, role):
    Pm = amt_item["P_midi"]       # indexed by midi - 21
    PCb = amt_item["P_bass_pc"]
    PCf = amt_item["P_full_pc"]

    midi_notes = [m for m in g["midi"] if 40 <= m <= 76]
    if not midi_notes:
        return -5.0

    # 1) Exact bass-note match + strong-bass contradiction check (MIDI 40..56)
    bm = g["bass_midi"]
    bass_exact = float(Pm[bm - 21]) if 40 <= bm <= 56 else 0.0
    bass_pc = float(PCb[bm % 12])
    low_hit = max([float(Pm[m - 21]) for m in midi_notes if 40 <= m <= 56] or [0.0])
    bass_sc = 0.70 * max(bass_exact, 0.75 * bass_pc) + 0.30 * low_hit

    # Strong detected bass note in MIDI 40..55
    low_slice = Pm[19:35]  # MIDI 40..55
    best_bm_idx = int(np.argmax(low_slice))
    best_bm_p = float(low_slice[best_bm_idx])
    best_bm_pc = (40 + best_bm_idx) % 12
    bass_pen = 0.0
    if best_bm_p >= 0.38:
        if bm % 12 == best_bm_pc:
            bass_sc += 0.45 * best_bm_p
        elif best_bm_pc in g["pcs"]:
            bass_pen -= 0.30 * best_bm_p if role == "boom" else 0.0
        else:
            bass_pen -= (1.15 if role == "boom" else 0.55) * best_bm_p

    # 2) Exact chord-tone evidence (both exact MIDI pitch and octave-invariant PC)
    tone_ev = sorted(
        [max(float(Pm[m - 21]), 0.60 * float(PCf[m % 12])) for m in midi_notes],
        reverse=True,
    )
    top2_ev = float(np.mean(tone_ev[:min(2, len(tone_ev))]))
    mean_ev = float(np.mean(tone_ev))

    # 3) Precision / explanation of ALL confident neural notes (MIDI 40..76)
    strong_b = [m for m in range(40, 57) if Pm[m - 21] >= 0.20]
    exp_b = (
        sum(float(Pm[m - 21]) for m in strong_b if (m % 12) in g["pcs"]) / sum(float(Pm[m - 21]) for m in strong_b)
        if strong_b else 0.0
    )
    strong_f = [m for m in range(40, 77) if Pm[m - 21] >= 0.18]
    if strong_f:
        tot_sf = sum(float(Pm[m - 21]) for m in strong_f)
        exp_f = sum(float(Pm[m - 21]) for m in strong_f if (m % 12) in g["pcs"]) / tot_sf
        unexp = sum(float(Pm[m - 21]) for m in strong_f if (m % 12) not in g["pcs"])
    else:
        exp_f = 0.0
        unexp = 0.0

    w_bass = 2.00 if role == "boom" else 1.15
    return float(
        w_bass * bass_sc
        + bass_pen
        + 1.35 * top2_ev
        + 0.70 * mean_ev
        + 0.90 * exp_b
        + 1.50 * exp_f
        - 0.45 * min(2.5, unexp)
    )


def eval_clip(tag, rec, clip_idx, grips, key_pc, is_minor, is_canon=True):
    clip = rec["hdClips"][clip_idx]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    t0_clip, t1_clip = float(clip["t0"]), float(clip["t1"])
    h_tag = clip.get("aiHand") or clip.get("hand")
    hdata = json.load(open(os.path.join(REPO, f"data/hands/{h_tag}.json"), "r", encoding="utf-8"))
    all_beats, seen_fis = collect_clip_beats(rec, clip, len(hdata["f"]))

    wilor_cache_name = "sk1_full_wilor_cache.json" if tag == "sk1" else f"{tag}_wilor_cache.json"
    wilor_cache = json.load(open(os.path.join(SCRATCH, wilor_cache_name), "r", encoding="utf-8"))

    cap = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
    frames_gray = {}
    masks = {}
    neck_band = {}
    beat_frames = []

    if is_canon:
        H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
        H_inv = np.linalg.inv(H_canon)
        for fi in sorted(seen_fis.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok
            frames_gray[fi] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        nb = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
        for b in all_beats:
            kp2d = np.array(wilor_cache[str(b["fi"])], dtype=np.float64)
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
            beat_frames.append((b["bname"], b["fi"], b["role"], skel, fw_lo, fw_hi))
        pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], nb, beat_frames)
    else:
        P_fill = fill_poses(clip["p"])
        H_g_map = {}
        for fi in sorted(seen_fis.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            assert ok
            M = gimbal_M(P_fill[fi], 960, 540)
            H_g = M_3x3(M) @ P.H_from_row(P_fill[fi], wN, w12)
            fr_g = cv2.warpAffine(fr, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hm_raw = P.decode_mask(hdata["f"][fi]).astype(np.uint8) * 255
            hm_g = cv2.warpAffine(hm_raw, M, (960, 540), flags=cv2.INTER_NEAREST) > 0
            frames_gray[fi] = cv2.cvtColor(fr_g, cv2.COLOR_BGR2GRAY)
            masks[fi] = hm_g
            neck_band[fi] = P.poly_fill_mask(H_g, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
            H_g_map[fi] = H_g
        for b in all_beats:
            kp2d = np.array(wilor_cache[str(b["fi"])], dtype=np.float64)
            skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, np.linalg.inv(H_g_map[b["fi"]]), wN, w12)
            beat_frames.append((b["bname"], b["fi"], b["role"], skel, fw_lo, fw_hi))
        pair_motion = P.compute_boom_chik_stillness(frames_gray, masks, neck_band, beat_frames)
    cap.release()

    audio_path = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
    beats_for_aud = [(b["bname"], b["fi"], b["role"], b["t"], min(b["end"], b["t"] + 0.35)) for b in all_beats]
    aud_cqt = P.extract_resonance_cancelled_cqt(audio_path, beats_for_aud, clip_t0=t0_clip, clip_t1=t1_clip)

    amt_raw = get_or_run_amt_ensemble(tag, audio_path, t0_clip, t1_clip)
    aud_amt = extract_neural_amt_features(amt_raw, all_beats)

    # 1) Baseline CQT
    orig_scorer = P.score_grip_audio
    res_cqt = P.solve_sequence(grips, beat_frames, aud=aud_cqt, key_pc=key_pc, is_minor=is_minor, aud_weight=1.05, pair_motion=pair_motion)

    # 2) Neural Guitar-to-MIDI Trio (swapping audio scorer cleanly)
    P.score_grip_audio = score_grip_neural_amt
    res_amt_105 = P.solve_sequence(grips, beat_frames, aud=aud_amt, key_pc=key_pc, is_minor=is_minor, aud_weight=1.05, pair_motion=pair_motion)
    res_amt_135 = P.solve_sequence(grips, beat_frames, aud=aud_amt, key_pc=key_pc, is_minor=is_minor, aud_weight=1.35, pair_motion=pair_motion)
    P.score_grip_audio = orig_scorer

    pr_cqt = np.mean([r[0][0][0] for r in res_cqt]) * 100
    pr_a105 = np.mean([r[0][0][0] for r in res_amt_105]) * 100
    pr_a135 = np.mean([r[0][0][0] for r in res_amt_135]) * 100
    print(f"\n================ {tag.upper()} COMPARISON ================")
    print(f"Mean top-1 confidence: CQT={pr_cqt:.1f}% | NeuralAMT(w=1.05)={pr_a105:.1f}% | NeuralAMT(w=1.35)={pr_a135:.1f}%")

    by_m = {}
    for idx, b in enumerate(all_beats):
        c0 = res_cqt[idx][0][0][3]
        n0 = res_amt_135[idx][0][0][3]
        ct = "-".join("x" if x < 0 else str(x) for x in c0["frets"])
        nt = "-".join("x" if x < 0 else str(x) for x in n0["frets"])
        by_m.setdefault(b["m"], []).append((b["sub"], c0["name"], ct, n0["name"], nt, aud_amt[b["fi"]]["top_str"]))

    for m_num in sorted(by_m.keys()):
        cqt_line = " | ".join(f"{sub}:{cn}({ct})" for sub, cn, ct, _, _, _ in by_m[m_num])
        amt_line = " | ".join(f"{sub}:{nn}({nt})" for sub, _, _, nn, nt, _ in by_m[m_num])
        print(f"  M{m_num:2d} CQT : {cqt_line}")
        print(f"  M{m_num:2d} AMT : {amt_line}")


def main():
    grips = P.build_playable_grip_dictionary()
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    eval_clip("sk1", recs[1], 0, grips, key_pc=9, is_minor=False, is_canon=True)
    eval_clip("tom1", recs[0], 0, grips, key_pc=2, is_minor=False, is_canon=False)


if __name__ == "__main__":
    main()
