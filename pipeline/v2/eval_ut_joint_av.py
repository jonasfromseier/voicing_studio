"""UT-Austin Joint Audio + Vision Golden Evaluation Benchmark (Clips 18..23, 62 chords).

Uses:
  - Cached WiLoR 3D hand keypoints + exact trapezoid homographies (/tmp/ut_guitar/ut_wilor_cache.json)
  - Synced 44.1kHz WAV audio (18.wav..23.wav) + timestamps.csv from /tmp/ut_guitar/dataset.zip
  - Neural Guitar-to-MIDI Trio (GAPS + FL + BasicPitch via neural_amt.py)

Evaluates Vision-only, Audio-only, Current (A), Audio-Boosted / Fair-Vision (B),
and a systematic ablation sweep across all 62 chords (and 51 clean-label chords excl. Clip 19).
"""
import csv
import io
import json
import math
import os
import sys
import zipfile

import librosa
import numpy as np

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
SCRATCH = f"{ART}/scratch"
sys.path.insert(0, SCRATCH)

import poc_grip_solver_sk1 as P
import neural_amt as NA
from eval_ut_vision_goldens import H_from_quad, CACHE_PATH, ZIP_PATH, CLIP_META
from build_ab_widget_data import fair_vision_score

AUDIO_DIR = "/tmp/ut_guitar/audio_tuned"


def extract_ut_audio_and_timestamps():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    ts_map = {}
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        raw_csv = zf.read("tablature_dataset/tablature_dataset/timestamps.csv").decode("utf-8")
        for row in csv.DictReader(io.StringIO(raw_csv)):
            ts_map[row["frame"].strip()] = float(row["timestamp"])
    return ts_map


def inspect_strum_timing(ts_map, items):
    """Check where audio energy sits relative to each frame's timestamp."""
    by_cid = {}
    for it in items:
        by_cid.setdefault(it["cid"], []).append(it)
    for cid in sorted(by_cid.keys()):
        wav_p = os.path.join(AUDIO_DIR, f"{cid}.wav")
        y, sr = librosa.load(wav_p, sr=22050, mono=True)
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=256)
        it0 = by_cid[cid][0]
        t_fr = ts_map[f"{cid}_{it0['fi']}.png"]
        m = (times >= t_fr - 1.2) & (times <= t_fr + 1.2)
        t_pk = times[np.where(m)[0][np.argmax(rms[m])]]
        print(f"  clip {cid} sample {cid}_{it0['fi']}.png: frame_t={t_fr:.3f}s | rms_peak={t_pk:.3f}s (diff={t_pk - t_fr:+.3f}s)", flush=True)


def run_amt_for_ut(ts_map, items):
    """Run/load cached Neural AMT ensemble on pitch-corrected 18.wav..23.wav and extract chord audio
    around each frame's exact timestamp window."""
    by_cid = {}
    for idx, it in enumerate(items):
        by_cid.setdefault(it["cid"], []).append((idx, it))

    aud_by_idx = {}
    for cid in sorted(by_cid.keys()):
        wav_p = os.path.join(AUDIO_DIR, f"{cid}.wav")
        dur = librosa.get_duration(path=wav_p)
        amt = NA.get_or_run_amt_ensemble(f"ut{cid}_tuned", wav_p, 0.0, dur)
        ts_amt = amt["gaps"][0]
        fp_ens = 0.40 * amt["gaps"][1] + 0.50 * amt["fl"][1]
        op_ens = 0.40 * amt["gaps"][2] + 0.50 * amt["fl"][2]
        bp_t, bp_f, bp_o = amt["bp"]
        fp_ens = fp_ens + 0.10 * np.array([np.interp(ts_amt, bp_t, bp_f[:, k]) for k in range(88)]).T
        op_ens = op_ens + 0.10 * np.array([np.interp(ts_amt, bp_t, bp_o[:, k]) for k in range(88)]).T

        # Total guitar onset curve to locate exact chord strum within [t_frame - 0.9 .. t_frame + 0.6]
        onset_tot = op_ens[:, 19:56].sum(axis=1)
        frame_tot = fp_ens[:, 19:56].sum(axis=1)

        for idx, it in by_cid[cid]:
            t_fr = ts_map[f"{cid}_{it['fi']}.png"]
            # Each chord in UT-Austin is strummed ~0.70-0.90s before the middle frame and rings through it
            w_att = np.where((ts_amt >= t_fr - 1.15) & (ts_amt <= t_fr + 0.25))[0]
            if len(w_att):
                # Pick strongest strum onset in the chord's hold window
                t_att = float(ts_amt[w_att[int(np.argmax(onset_tot[w_att]))]])
            else:
                t_att = t_fr
            # Measure steady-state chord sustain + strum attack in [t_att .. t_att + 0.45]
            idx_on = np.where((ts_amt >= t_att - 0.02) & (ts_amt <= t_att + 0.12))[0]
            idx_fr = np.where((ts_amt >= t_att + 0.04) & (ts_amt <= t_att + 0.50))[0]
            if len(idx_on) == 0:
                idx_on = [int(np.argmin(np.abs(ts_amt - t_fr)))]
            if len(idx_fr) == 0:
                idx_fr = idx_on

            p_onset = np.max(op_ens[idx_on], axis=0)
            p_frame = np.percentile(fp_ens[idx_fr], 80, axis=0)
            p_midi = 0.65 * p_frame + 0.35 * p_onset

            p_bass_pc = np.zeros(12, dtype=np.float64)
            for m in range(40, 57):
                p_bass_pc[m % 12] = max(p_bass_pc[m % 12], p_midi[m - 21])
            p_full_pc = np.zeros(12, dtype=np.float64)
            for m in range(40, 77):
                p_full_pc[m % 12] = max(p_full_pc[m % 12], p_midi[m - 21])

            low_cands = [m for m in range(40, 65) if p_midi[m - 21] >= 0.28]
            bass_str = f"{NA.midi_str(low_cands[0])}({p_midi[low_cands[0] - 21]:.2f})" if low_cands else "none"
            note_hits = sorted(
                [(float(p_midi[m - 21]), m) for m in range(40, 77) if p_midi[m - 21] >= 0.20 and (not low_cands or m != low_cands[0])],
                reverse=True,
            )
            t_str = " ".join(f"{NA.midi_str(m)}({v:.2f})" for v, m in note_hits[:5]) or "none"
            aud_by_idx[idx] = {
                "P_midi": p_midi,
                "P_onset": p_onset,
                "P_bass_pc": p_bass_pc,
                "P_full_pc": p_full_pc,
                "peaks_str": f"Bass: {bass_str} | Notes: {t_str}",
                "t_fr": t_fr,
                "t_att": t_att,
            }
    return aud_by_idx


def grip_matches_gt(g, gt):
    """Exact playable chord match: same root + quality + same base fret (within 0 frets),
    ignoring optional high-e mute differences on identical barre shapes."""
    gt_f = [x if x is not None else -1 for x in gt["frets"]]
    g_f = g["frets"]
    # Exact tab match (allowing e1 muted vs barred on identical 5-string shape)
    exact6 = (g_f == gt_f)
    exact5 = (g_f[:5] == gt_f[:5])
    # Same chord identity + base fret
    pos_g = [f for f in g_f if f > 0]
    bf_g = min(pos_g) if pos_g else 0
    same_bf = (bf_g == gt["base_fret"])
    same_chord = (g["root_pc"] == gt["root_pc"] and g["quality"] == gt["quality"])
    return (exact6 or exact5 or (same_chord and same_bf)), same_chord, same_bf, exact6


def evaluate_config(label, grips, precomp, mode="A", vis_scale=1.0, aud_weight=1.15, win_pad=2, use_fair=False, verbose_misses=False):
    """Evaluate across all 62 shapes AND the 51 clean-aligned shapes (clips 18, 20-23)."""
    def eval_subset(subset_idxs):
        t1 = t3 = t5 = ch1 = bf1 = ex6 = 0
        misses = []
        for idx in subset_idxs:
            it, skel, fw_lo, fw_hi, aud_item, sv_raw_arr, sv_fair_arr, sa_arr = precomp[idx]
            gt = it["gt"]
            scored = []
            for gi, g in enumerate(grips):
                if mode != "audio_only":
                    pos_f = [f for f in g["frets"] if f > 0]
                    if not pos_f:
                        continue
                    if min(pos_f) < fw_lo - win_pad or max(pos_f) > fw_hi + win_pad:
                        continue
                    if fw_lo >= (5 if use_fair else 4) and (0 in g["frets"]):
                        continue
                sv = (sv_fair_arr[gi] if use_fair else sv_raw_arr[gi]) if mode != "audio_only" else 0.0
                sa = sa_arr[gi] if mode != "vision_only" else 0.0
                tot = vis_scale * sv + aud_weight * sa + g["prior"]
                scored.append((tot, sv, sa, g))
            scored.sort(key=lambda x: x[0], reverse=True)
            top5 = scored[:5]

            hit1, c1, b1, e6 = grip_matches_gt(top5[0][3], gt)
            hit3 = any(grip_matches_gt(x[3], gt)[0] for x in top5[:3])
            hit5 = any(grip_matches_gt(x[3], gt)[0] for x in top5[:5])
            if hit1: t1 += 1
            if hit3: t3 += 1
            if hit5: t5 += 1
            if c1: ch1 += 1
            if b1: bf1 += 1
            if e6: ex6 += 1
            if not hit1 and verbose_misses:
                # Find rank of GT in scored
                gt_rank = None
                gt_info = None
                for rk, x in enumerate(scored, 1):
                    if grip_matches_gt(x[3], gt)[0]:
                        gt_rank = rk
                        gt_info = x
                        break
                misses.append((it["cid"], it["fi"], gt, top5[0], gt_rank, gt_info, aud_item["peaks_str"]))
        n = len(subset_idxs)
        return {
            "n": n, "t1": 100*t1/n, "t3": 100*t3/n, "t5": 100*t5/n,
            "ch1": 100*ch1/n, "bf1": 100*bf1/n, "ex6": 100*ex6/n,
            "c_t1": t1, "misses": misses,
        }

    all_idxs = list(range(len(precomp)))
    clean_idxs = [i for i in all_idxs if precomp[i][0]["cid"] != 19]
    r_all = eval_subset(all_idxs)
    r_cln = eval_subset(clean_idxs)
    print(
        f"  {label:36s} | ALL62: Top1={r_all['t1']:5.1f}% ({r_all['c_t1']:2d}/62) Top3={r_all['t3']:5.1f}% Top5={r_all['t5']:5.1f}% Chord={r_all['ch1']:5.1f}% BF={r_all['bf1']:5.1f}%"
        f" || CLEAN51: Top1={r_cln['t1']:5.1f}% ({r_cln['c_t1']:2d}/51) Top3={r_cln['t3']:5.1f}% Chord={r_cln['ch1']:5.1f}%",
        flush=True,
    )
    if verbose_misses and r_cln["misses"]:
        print(f"    --- Clean-51 misses for {label} ({len(r_cln['misses'])}) ---")
        for cid, fi, gt, pred, gt_rk, gt_info, pk in r_cln["misses"]:
            p_tot, p_sv, p_sa, pg = pred
            ptab = "-".join("x" if x < 0 else str(x) for x in pg["frets"])
            gttab = "-".join("x" if (x is None or x < 0) else str(x) for x in gt["frets"])
            if gt_info:
                g_str = f"GT_rk={gt_rk:3d} [v={gt_info[1]:+.1f} a={gt_info[2]:+.1f} tot={gt_info[0]:+.1f}]"
            else:
                g_str = "GT_rk=OUT_OF_WINDOW/DICT"
            print(f"      c{cid} f{fi:3d} GT={gt['name']:6s}({gttab:13s}) | Pred={pg['name']:6s}({ptab:13s}) [v={p_sv:+.1f} a={p_sa:+.1f}] | {g_str} | {pk}")
    return r_all, r_cln


def main():
    grips = P.build_playable_grip_dictionary()
    items = json.load(open(CACHE_PATH, "r", encoding="utf-8"))
    ts_map = extract_ut_audio_and_timestamps()
    print(f"Loaded {len(grips)} grips, {len(items)} UT-Austin golden chord frames.", flush=True)
    inspect_strum_timing(ts_map, items)
    aud_by_idx = run_amt_for_ut(ts_map, items)

    # Precompute raw vision, fair vision, and neural AMT audio scores for all 62 shapes x 1193 grips
    print("\nPrecomputing Vision + Audio scores across 62 x 1,193...", flush=True)
    precomp = []
    for idx, it in enumerate(items):
        H, wN, w12 = H_from_quad(it["quad_960"])
        H_inv = np.linalg.inv(H)
        kp2d = np.array(it["kp2d"], dtype=np.float64)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        aud_item = aud_by_idx[idx]
        sv_raw = np.zeros(len(grips), dtype=np.float64)
        sv_fair = np.zeros(len(grips), dtype=np.float64)
        sa = np.zeros(len(grips), dtype=np.float64)
        for gi, g in enumerate(grips):
            svr, _ = P.score_grip_vision_detail(g, skel)
            sv_raw[gi] = svr
            sv_fair[gi] = fair_vision_score(g, skel, svr)
            sa[gi] = NA.score_grip_neural_amt(g, aud_item, "fused")
        precomp.append((it, skel, fw_lo, fw_hi, aud_item, sv_raw, sv_fair, sa))

    print("\n=== UT-AUSTIN JOINT AUDIO + VISION BENCHMARK (Zero Key Prior!) ===")
    evaluate_config("1. Vision-Only (V5c)", grips, precomp, mode="vision_only", vis_scale=1.0, aud_weight=0.0, win_pad=2, use_fair=False)
    evaluate_config("2. Audio-Only (Full 1,193 dict)", grips, precomp, mode="audio_only", vis_scale=0.0, aud_weight=1.0, win_pad=99, use_fair=False)
    evaluate_config("3. Audio-Only + Vision Fret Window", grips, precomp, mode="both", vis_scale=0.0, aud_weight=1.0, win_pad=2, use_fair=False)
    evaluate_config("4. Current A (1.0*rawV + 1.15*A)", grips, precomp, mode="both", vis_scale=1.0, aud_weight=1.15, win_pad=2, use_fair=False, verbose_misses=True)
    evaluate_config("5. Current A Fused-W (1.2V + 1.67A)", grips, precomp, mode="both", vis_scale=1.2, aud_weight=1.67, win_pad=2, use_fair=False)
    evaluate_config("6. Cand B Single (fairV + 1.65*A)", grips, precomp, mode="both", vis_scale=1.0, aud_weight=1.65, win_pad=3, use_fair=True)
    evaluate_config("7. Cand B Fused  (1.15*fairV+2.20A)", grips, precomp, mode="both", vis_scale=1.15, aud_weight=2.20, win_pad=3, use_fair=True, verbose_misses=True)

    print("\n=== WEIGHT SWEEP (Raw Vision vs Fair Vision) ===")
    for use_fair, name in [(False, "RawV"), (True, "FairV")]:
        for vs, aw in [(1.0, 1.5), (1.0, 2.0), (1.0, 2.5), (0.7, 2.0), (0.5, 2.0), (0.4, 2.5)]:
            evaluate_config(f"  {name} vis={vs:.1f} aud={aw:.1f} pad=3", grips, precomp, mode="both", vis_scale=vs, aud_weight=aw, win_pad=3, use_fair=use_fair)


if __name__ == "__main__":
    main()
