"""GuitarSet Jazz Comping Golden Benchmark Harness.
Evaluates Audio Engines (CQT vs Basic Pitch vs guitar-gaps vs guitar-fl vs Neural Trio)
and Bayesian Voicing Solver against EXACT hexaphonic string/fret ground-truth labels
across 6 different acoustic jazz guitarists (3x Jazz1-130-D + 3x Jazz3-150-C).

Caches all neural model probabilities to /tmp/guitarset/amt_cache_<stem>.npz so
subsequent scoring/weight iterations run in <3 seconds!
"""
import json
import os
import sys
import time
import numpy as np

SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRATCH)

import poc_grip_solver_sk1 as P
import neural_amt as NA

BENCH_TRACKS = [
    ("00_Jazz1-130-D_comp", 2, False),
    ("01_Jazz3-150-C_comp", 0, False),
    ("02_Jazz1-130-D_comp", 2, False),
    ("03_Jazz3-150-C_comp", 0, False),
    ("04_Jazz1-130-D_comp", 2, False),
    ("05_Jazz3-150-C_comp", 0, False),
]


def load_golden_strikes(stem):
    jp = f"/tmp/guitarset/jams/{stem}.jams"
    j = json.load(open(jp))
    dur = float(j["file_metadata"]["duration"])
    str_notes = {s: [] for s in range(6)}
    beats = []
    for ann in j["annotations"]:
        if ann["namespace"] == "note_midi":
            s = int(ann["annotation_metadata"]["data_source"])
            for ev in ann["data"]:
                m = int(round(ev["value"]))
                fr = m - P.OPEN_MIDI[s]
                if 0 <= fr <= 18:
                    str_notes[s].append((float(ev["time"]), float(ev["time"] + ev["duration"]), m, fr))
        elif ann["namespace"] == "beat_position":
            beats = [float(ev["time"]) for ev in ann["data"]]

    strikes = []
    for bi in range(len(beats) - 1):
        t0, t1 = beats[bi], beats[bi + 1]
        t_chk = t0 + 0.08
        frets = [-1] * 6
        midis = []
        for s in range(6):
            cands = [n for n in str_notes[s] if n[0] <= t_chk <= n[1] and (n[1] - n[0]) >= 0.06]
            if cands:
                cands.sort(key=lambda x: -x[0])
                frets[s] = cands[0][3]
                midis.append(cands[0][2])
        if len(midis) < 3:
            continue
        strikes.append({
            "bi": bi,
            "t": t0,
            "end": t1,
            "frets": frets,
            "midis": sorted(set(midis)),
            "pcs": set(m % 12 for m in midis),
            "bass_midi": min(midis),
            "bass_pc": min(midis) % 12,
        })
    return strikes, dur


def get_or_cache_track_amt(stem, wav_path, dur):
    cache_p = f"/tmp/guitarset/amt_cache_{stem}.npz"
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        return {
            "bp": (d["bp_t"], d["bp_f"], d["bp_o"]),
            "gaps": (d["gaps_t"], d["gaps_f"], d["gaps_o"]),
            "fl": (d["fl_t"], d["fl_f"], d["fl_o"]),
        }
    print(f"[{stem}] Running Neural Guitar-to-MIDI Trio (dur={dur:.1f}s)...", flush=True)
    t0 = time.time()
    bp = NA._run_basic_pitch_onnx(wav_path, 0.0, dur)
    gaps = NA._run_kong_guitar("/tmp/guitar_amt/guitar-gaps.pth", wav_path, 0.0, dur)
    fl = NA._run_kong_guitar("/tmp/guitar_amt/guitar-fl.pth", wav_path, 0.0, dur)
    print(f"[{stem}] Done in {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(
        cache_p,
        bp_t=bp[0], bp_f=bp[1], bp_o=bp[2],
        gaps_t=gaps[0], gaps_f=gaps[1], gaps_o=gaps[2],
        fl_t=fl[0], fl_f=fl[1], fl_o=fl[2],
    )
    return {"bp": bp, "gaps": gaps, "fl": fl}


def agg_amt_weights(amt_dict, strikes, weights, frame_w=0.62, onset_w=0.38):
    out = {}
    for st in strikes:
        t0, t1 = st["t"], min(st["end"], st["t"] + 0.24)
        p_midi = np.zeros(88, dtype=np.float64)
        for mk, w in weights:
            if w <= 0:
                continue
            ts, fp, op = amt_dict[mk]
            idx = np.where((ts >= t0 - 0.015) & (ts <= t1))[0]
            if len(idx) == 0:
                idx = [int(np.argmin(np.abs(ts - 0.5 * (t0 + t1))))]
            f85 = np.percentile(fp[idx], 85, axis=0)
            o_mx = np.max(op[idx], axis=0)
            p_midi += w * (frame_w * f85 + onset_w * o_mx)
        p_bass_pc = np.zeros(12, dtype=np.float64)
        for m in range(40, 57):
            p_bass_pc[m % 12] = max(p_bass_pc[m % 12], p_midi[m - 21])
        p_full_pc = np.zeros(12, dtype=np.float64)
        for m in range(40, 77):
            p_full_pc[m % 12] = max(p_full_pc[m % 12], p_midi[m - 21])
        out[st["bi"]] = {
            "P_midi": p_midi,
            "P_bass_pc": p_bass_pc,
            "P_full_pc": p_full_pc,
        }
    return out


def eval_note_metrics(strikes, aud_map, is_cqt=False, thresh=0.22):
    tp_m = fp_m = fn_m = 0
    tp_pc = fp_pc = fn_pc = 0
    bass_exact = 0
    bass_pc_ok = 0
    for st in strikes:
        a = aud_map[st["bi"]]
        gt_m = set(st["midis"])
        gt_pc = set(st["pcs"])
        if is_cqt:
            Zf = a["Z_full"]  # idx m - 36
            Zb = a["Z_bass"]
            pred_m = {m for m in range(40, 77) if Zf[m - 36] >= thresh}
            bm_pred = 40 + int(np.argmax(Zb[4:21]))
        else:
            Pm = a["P_midi"]  # idx m - 21
            pred_m = {m for m in range(40, 77) if Pm[m - 21] >= thresh}
            bm_pred = 40 + int(np.argmax(Pm[19:36]))
        pred_pc = {m % 12 for m in pred_m}
        tp_m += len(pred_m & gt_m)
        fp_m += len(pred_m - gt_m)
        fn_m += len(gt_m - pred_m)
        tp_pc += len(pred_pc & gt_pc)
        fp_pc += len(pred_pc - gt_pc)
        fn_pc += len(gt_pc - pred_pc)
        if bm_pred == st["bass_midi"]:
            bass_exact += 1
        if bm_pred % 12 == st["bass_pc"]:
            bass_pc_ok += 1
    f1_m = 2 * tp_m / max(1, 2 * tp_m + fp_m + fn_m)
    f1_pc = 2 * tp_pc / max(1, 2 * tp_pc + fp_pc + fn_pc)
    n = max(1, len(strikes))
    return f1_m, f1_pc, bass_exact / n, bass_pc_ok / n


def sim_wilor_skel(frets, rng):
    """Synthesize a realistic noisy WiLoR skeleton for a ground-truth 6-string fret vector
    (matching observed WiLoR noise: sigma_f=0.45 fret, sigma_v=0.16 string) to benchmark
    our full Audio+Vision Bayesian solver cleanly.
    """
    active = [(s, f) for s, f in enumerate(frets) if f > 0]
    if not active:
        return None, 1, 4
    # Assign fingers heuristically by ascending fret then string
    active_sorted = sorted(active, key=lambda x: (x[1], -x[0]))
    f_min = min(f for _, f in active)
    skel = {}
    # Thumb sits behind/top near f_min
    has_low_e = (frets[0] > 0 and frets[0] == f_min)
    skel["T"] = {
        "f_c": float(f_min - 0.85 + rng.normal(0, 0.55)),
        "v": float((-0.05 if has_low_e else -0.35) + rng.normal(0, 0.12)),
        "v_pip": -0.2, "v_mcp": -0.5, "is_flat": False, "on_board": False,
    }
    used = {}
    for idx_k, fk in enumerate(("1", "2", "3", "4")):
        if idx_k < len(active_sorted):
            s, f = active_sorted[idx_k]
            used[fk] = (s, f)
            fc = float(f - 0.5 + rng.normal(0, 0.45))
            vt = float(P.STR_V[s] + rng.normal(0, 0.14))
            skel[fk] = {
                "f_c": fc, "v": vt, "v_pip": vt + 0.18, "v_mcp": vt + 0.45,
                "is_flat": False, "on_board": True,
            }
        else:
            # Unused finger hovers off-board below neck
            fc = float(f_min + 1.0 + rng.normal(0, 0.7))
            skel[fk] = {
                "f_c": fc, "v": 1.15, "v_pip": 1.35, "v_mcp": 1.60,
                "is_flat": False, "on_board": False,
            }
    f_vals = [skel[fk]["f_c"] for fk in ("1", "2", "3", "4")]
    fw_lo = max(1, int(np.floor(min(f_vals) - 1.5)))
    fw_hi = min(15, int(np.ceil(max(f_vals) + 1.5)))
    return skel, fw_lo, fw_hi


def eval_solver_on_dataset(grips, track_data, aud_key, aud_weight=1.15, use_vision=False, seed=42):
    rng = np.random.default_rng(seed)
    grip_frets_set = {tuple(g["frets"]) for g in grips}
    n_tot = 0
    n_in_dict = 0
    pc_top1 = pc_top3 = 0
    bass_pc_top1 = 0
    tab_top1 = tab_top3 = 0
    near_tab_top1 = 0  # >= 75% sounding notes exact match

    for stem, key_pc, is_minor, strikes, aud_maps in track_data:
        aud_map = aud_maps[aud_key]
        for st in strikes:
            a = aud_map[st["bi"]]
            ft_gt = tuple(st["frets"])
            in_dict = ft_gt in grip_frets_set
            pos_gt = [f for f in st["frets"] if f > 0]
            if not pos_gt:
                continue
            n_tot += 1
            if in_dict:
                n_in_dict += 1

            if use_vision:
                skel, fw_lo, fw_hi = sim_wilor_skel(st["frets"], rng)
                rk, _, _ = P.solve_frame(grips, skel, fw_lo, fw_hi, a, "boom", aud_weight=aud_weight, key_pc=key_pc, is_minor=is_minor)
            else:
                # Audio-only + key prior across all grips (with hand-position window +-2 frets to isolate voicing selection)
                cands = []
                f_lo, f_hi = max(1, min(pos_gt) - 2), min(15, max(pos_gt) + 2)
                for g in grips:
                    pf = [f for f in g["frets"] if f > 0]
                    if not pf or min(pf) < f_lo or max(pf) > f_hi:
                        continue
                    kp = P.key_harmonic_prior(g, key_pc, is_minor=is_minor)
                    sa = NA.score_grip_neural_amt(g, a, "boom") if "P_midi" in a else P.score_grip_audio(g, a, "boom")
                    cands.append((kp + aud_weight * sa + g["prior"], 0.0, sa, kp, g, g["fingers"]))
                rk, _, _ = P._finalize_candidates(cands)

            top3_g = [x[3] for x in rk[:3]]
            g0 = top3_g[0]
            if g0["pcs"] == st["pcs"]:
                pc_top1 += 1
            if any(g["pcs"] == st["pcs"] for g in top3_g):
                pc_top3 += 1
            if g0["pcs"] == st["pcs"] and (g0["bass_midi"] % 12 == st["bass_pc"]):
                bass_pc_top1 += 1

            # Exact MIDI overlap
            gt_m = set(st["midis"])
            p_m = set(g0["midi"])
            if len(gt_m & p_m) / max(1, len(gt_m | p_m)) >= 0.75:
                near_tab_top1 += 1

            if in_dict:
                if tuple(g0["frets"]) == ft_gt:
                    tab_top1 += 1
                if any(tuple(g["frets"]) == ft_gt for g in top3_g):
                    tab_top3 += 1

    return {
        "n_tot": n_tot,
        "n_in_dict": n_in_dict,
        "pc_top1": 100 * pc_top1 / max(1, n_tot),
        "pc_top3": 100 * pc_top3 / max(1, n_tot),
        "bass_pc_top1": 100 * bass_pc_top1 / max(1, n_tot),
        "near_midi_top1": 100 * near_tab_top1 / max(1, n_tot),
        "tab_top1": 100 * tab_top1 / max(1, n_in_dict),
        "tab_top3": 100 * tab_top3 / max(1, n_in_dict),
    }


def main():
    grips = P.build_playable_grip_dictionary()
    print(f"Grip dictionary size: {len(grips)}", flush=True)

    track_data = []
    for stem, key_pc, is_minor in BENCH_TRACKS:
        wav_p = f"/tmp/guitarset/wav/{stem}_mic.wav"
        strikes, dur = load_golden_strikes(stem)
        amt_raw = get_or_cache_track_amt(stem, wav_p, dur)

        beats_for_cqt = [(f"b{st['bi']}", st["bi"], "boom", st["t"], min(st["end"], st["t"] + 0.35)) for st in strikes]
        cqt_map = P.extract_resonance_cancelled_cqt(wav_p, beats_for_cqt, clip_t0=0.0, clip_t1=dur)

        aud_maps = {
            "CQT": cqt_map,
            "BP_only": agg_amt_weights(amt_raw, strikes, [("bp", 1.0)]),
            "GAPS_only": agg_amt_weights(amt_raw, strikes, [("gaps", 1.0)]),
            "FL_only": agg_amt_weights(amt_raw, strikes, [("fl", 1.0)]),
            "Trio_45_30_25": agg_amt_weights(amt_raw, strikes, [("gaps", 0.45), ("fl", 0.30), ("bp", 0.25)]),
            "Trio_55_25_20": agg_amt_weights(amt_raw, strikes, [("gaps", 0.55), ("fl", 0.25), ("bp", 0.20)]),
            "GAPS_FL_60_40": agg_amt_weights(amt_raw, strikes, [("gaps", 0.60), ("fl", 0.40)]),
        }
        track_data.append((stem, key_pc, is_minor, strikes, aud_maps))

    total_st = sum(len(td[3]) for td in track_data)
    print(f"\n=== 1) RAW POLYPHONIC AUDIO-TO-MIDI ACCURACY ({total_st} golden jazz chords, 6 guitarists) ===")
    print(f"{'Engine':16s} | {'MIDI F1':>8s} | {'PC F1':>8s} | {'Bass Exact':>10s} | {'Bass PC':>8s}")
    print("-" * 62)
    for eng in ("CQT", "BP_only", "GAPS_only", "FL_only", "Trio_45_30_25", "Trio_55_25_20", "GAPS_FL_60_40"):
        is_cqt = (eng == "CQT")
        thr = 0.38 if is_cqt else 0.24
        all_st = [st for td in track_data for st in td[3]]
        # Aggregate per-track cleanly
        f1ms, f1pcs, bes, bpcs = [], [], [], []
        for td in track_data:
            f1m, f1pc, be, bpc = eval_note_metrics(td[3], td[4][eng], is_cqt=is_cqt, thresh=thr)
            f1ms.append(f1m); f1pcs.append(f1pc); bes.append(be); bpcs.append(bpc)
        print(f"{eng:16s} | {100*np.mean(f1ms):7.1f}% | {100*np.mean(f1pcs):7.1f}% | {100*np.mean(bes):9.1f}% | {100*np.mean(bpcs):7.1f}%")

    print(f"\n=== 2) BAYESIAN VOICING SOLVER — AUDIO + HAND WINDOW (NO FINGERTIP VISION) ===")
    print(f"{'Engine':16s} | {'PC Top1':>8s} | {'PC Top3':>8s} | {'Bass+PC':>8s} | {'75%MIDI':>8s} | {'Tab Top1':>8s} | {'Tab Top3':>8s}")
    print("-" * 80)
    for eng in ("CQT", "BP_only", "GAPS_only", "FL_only", "Trio_45_30_25", "Trio_55_25_20", "GAPS_FL_60_40"):
        r = eval_solver_on_dataset(grips, track_data, eng, aud_weight=1.15, use_vision=False)
        print(f"{eng:16s} | {r['pc_top1']:7.1f}% | {r['pc_top3']:7.1f}% | {r['bass_pc_top1']:7.1f}% | {r['near_midi_top1']:7.1f}% | {r['tab_top1']:7.1f}% | {r['tab_top3']:7.1f}%")

    print(f"\n=== 3) BAYESIAN VOICING SOLVER — AUDIO + SIMULATED NOISY WILOR VISION ===")
    print(f"{'Engine':16s} | {'PC Top1':>8s} | {'PC Top3':>8s} | {'Bass+PC':>8s} | {'75%MIDI':>8s} | {'Tab Top1':>8s} | {'Tab Top3':>8s}")
    print("-" * 80)
    for eng in ("CQT", "BP_only", "GAPS_only", "FL_only", "Trio_45_30_25", "Trio_55_25_20", "GAPS_FL_60_40"):
        r = eval_solver_on_dataset(grips, track_data, eng, aud_weight=1.15, use_vision=True)
        print(f"{eng:16s} | {r['pc_top1']:7.1f}% | {r['pc_top3']:7.1f}% | {r['bass_pc_top1']:7.1f}% | {r['near_midi_top1']:7.1f}% | {r['tab_top1']:7.1f}% | {r['tab_top3']:7.1f}%")


if __name__ == "__main__":
    main()
