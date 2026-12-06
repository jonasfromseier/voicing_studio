#!/usr/bin/env python3
"""
Step 2: Beat & Pitch Analysis
- Uses Demucs (htdemucs_6s if available, else htdemucs) to separate guitar/bass from fiddle.
- Detects tune sections (March, Strathspey, Reel) via tempogram/energy analysis, or accepts
  verified section boundaries.
- Tracks beats & bars with librosa, and estimates for every beat:
  1. Lowest prominent guitar bass pitch (MIDI, Hz, note name, pitch class, confidence)
     prioritizing the sub-fiddle register (E2=82Hz to F#3=185Hz, below fiddle G3=196Hz).
  2. 12-bin normalized CQT chroma vector from the isolated guitar harmonic signal.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(midi_num: int) -> str:
    return f"{NOTE_NAMES[midi_num % 12]}{(midi_num // 12) - 1}"


def run_demucs_separation(wav_path: Path, stems_dir: Path, force: bool = False) -> Path | None:
    """Separate guitar/bass from fiddle using Demucs htdemucs_6s (or fallback htdemucs)."""
    if shutil.which("demucs") is None:
        print("[step2] demucs CLI not found; falling back to spectral/HPSS guitar isolation.")
        return None

    isolated_wav = stems_dir / "guitar_isolated.wav"
    if isolated_wav.exists() and not force:
        print(f"[step2] Reusing existing Demucs guitar stem: {isolated_wav}")
        return isolated_wav

    stems_dir.mkdir(parents=True, exist_ok=True)
    # Try htdemucs_6s first (has explicit guitar + bass stems)
    for model_name in ("htdemucs_6s", "htdemucs"):
        cmd = [
            "demucs",
            "-n", model_name,
            "-d", "cpu",
            "-j", "2",
            "-o", str(stems_dir),
            str(wav_path),
        ]
        print(f"[step2] Running Demucs ({model_name}): {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, text=True)
        if res.returncode == 0:
            model_out = stems_dir / model_name / wav_path.stem
            guitar_p = model_out / "guitar.wav"
            bass_p = model_out / "bass.wav"
            other_p = model_out / "other.wav"
            parts = []
            sr_out = None
            if guitar_p.exists():
                y_g, sr_out = sf.read(guitar_p)
                parts.append(y_g)
                print(f"[step2] Loaded Demucs guitar stem ({guitar_p.name})")
            if bass_p.exists():
                y_b, sr_b = sf.read(bass_p)
                sr_out = sr_out or sr_b
                parts.append(y_b)
                print(f"[step2] Loaded Demucs bass stem ({bass_p.name})")
            if not parts and other_p.exists():
                y_o, sr_out = sf.read(other_p)
                parts.append(y_o)
            if parts and sr_out is not None:
                min_len = min(len(p) for p in parts)
                mix = sum(p[:min_len] for p in parts)
                # Normalize safely
                peak = float(np.max(np.abs(mix))) or 1.0
                if peak > 0.98:
                    mix = mix * (0.95 / peak)
                sf.write(isolated_wav, mix, sr_out)
                print(f"[step2] Saved combined guitar+bass stem to {isolated_wav}")
                return isolated_wav
        print(f"[step2] Demucs model {model_name} failed (exit {res.returncode}); trying next...")
    return None


def bandpass_filter(y: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = scipy.signal.butter(order, [low_hz / nyq, high_hz / nyq], btype="band")
    return scipy.signal.filtfilt(b, a, y)


def detect_bass_pitch_for_segment(
    y_bass_band: np.ndarray,
    cqt_bass_eq: np.ndarray,
    sr: int,
    hop_length: int,
    t_start: float,
    t_end: float,
    fmin_midi: int = 40,   # E2 (82.41 Hz)
    n_bins: int = 13,      # E2 (40) through E3 (52): true guitar bass register below fiddle G3 (55)
) -> dict:
    """
    Estimate lowest prominent guitar bass note in [t_start, t_end].
    Uses smooth-EQ-compensated 36-bpo->semitone CQT harmonic summation (f0 + 0.55*H2 + 0.25*H3)
    strictly over guitar bass fundamentals E2..E3 (82-165 Hz, below fiddle's G3=196 Hz),
    plus YIN fundamental confirmation.
    """
    f_start = max(0, int(librosa.time_to_frames(t_start, sr=sr, hop_length=hop_length)))
    # Emphasize the attack/first 75% of the beat where the bass pluck rings clearest
    t_focus_end = t_start + 0.78 * (t_end - t_start)
    f_end = max(f_start + 1, int(librosa.time_to_frames(t_focus_end, sr=sr, hop_length=hop_length)))
    f_end = min(cqt_bass_eq.shape[1], f_end)

    if f_start >= cqt_bass_eq.shape[1]:
        return {
            "note": None, "midi": None, "pc": None, "hz": None,
            "confidence": 0.0, "method": "out_of_range", "candidates": []
        }

    seg_cqt = np.mean(cqt_bass_eq[:, f_start:f_end], axis=1)
    scores = np.zeros(n_bins, dtype=np.float64)
    for idx in range(n_bins):
        f0_e = float(seg_cqt[idx])
        h2_e = float(seg_cqt[idx + 12]) if idx + 12 < len(seg_cqt) else 0.0
        h3_e = float(seg_cqt[idx + 19]) if idx + 19 < len(seg_cqt) else 0.0
        score = f0_e + 0.55 * h2_e + 0.25 * h3_e
        # Penalize E3 (idx=12) slightly if E2 (idx=0) has strong fundamental energy
        if idx == 12 and seg_cqt[0] >= 0.55 * f0_e:
            score *= 0.72
        scores[idx] = score

    # YIN confirmation on bandpass-filtered bass signal (78-175 Hz)
    s0 = max(0, int(t_start * sr))
    s1 = min(len(y_bass_band), int(t_focus_end * sr))
    yin_midi = None
    if s1 - s0 >= 1024:
        y_win = y_bass_band[s0:s1]
        rms_bass = float(np.sqrt(np.mean(y_win ** 2)))
        if rms_bass > 0.004:
            f0 = librosa.yin(y_win, fmin=78.0, fmax=175.0, sr=sr, frame_length=2048)
            valid = f0[(f0 >= 80.0) & (f0 <= 172.0)]
            if len(valid) > 0:
                med_hz = float(np.median(valid))
                yin_midi = int(round(librosa.hz_to_midi(med_hz)))
                yin_idx = yin_midi - fmin_midi
                if 0 <= yin_idx < n_bins:
                    scores[yin_idx] *= 1.25

    total_score = float(np.sum(scores)) + 1e-9
    order = np.argsort(scores)[::-1]
    best_idx = int(order[0])
    best_midi = fmin_midi + best_idx
    best_hz = float(librosa.midi_to_hz(best_midi))

    top1 = float(scores[order[0]])
    top2 = float(scores[order[1]]) if len(order) > 1 else 0.0
    dominance = (top1 - top2) / (top1 + 1e-9)
    rel_energy = top1 / total_score
    conf = float(np.clip(0.50 * dominance + 1.6 * rel_energy, 0.0, 1.0))
    if yin_midi == best_midi:
        conf = float(np.clip(conf + 0.15, 0.0, 1.0))

    candidates = [
        {
            "note": midi_to_name(fmin_midi + int(i)),
            "midi": fmin_midi + int(i),
            "score": round(float(scores[i] / (top1 + 1e-9)), 3),
        }
        for i in order[:3]
    ]

    return {
        "note": midi_to_name(best_midi),
        "midi": best_midi,
        "pc": best_midi % 12,
        "pc_name": NOTE_NAMES[best_midi % 12],
        "hz": round(best_hz, 2),
        "yin_midi": yin_midi,
        "confidence": round(conf, 3),
        "candidates": candidates,
    }


def analyze_section_beats(
    y: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    start_bpm: float = 115.0,
    tightness: float = 120.0,
) -> tuple[float, np.ndarray]:
    """Track beats inside a specific tune section [t_start, t_end]."""
    s0 = max(0, int(t_start * sr))
    s1 = min(len(y), int(t_end * sr))
    y_sec = y[s0:s1]
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y_sec, sr=sr, hop_length=hop_length)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        start_bpm=start_bpm,
        tightness=tightness,
    )
    tempo_val = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length) + t_start
    return tempo_val, beat_times


def main() -> None:
    parser = argparse.ArgumentParser(description="Run beat, bass pitch, and chroma analysis.")
    parser.add_argument("--root", default=".", help="Workspace root directory")
    parser.add_argument("--skip-demucs", action="store_true", help="Skip Demucs separation")
    parser.add_argument("--sections-json", default=None, help="Optional JSON defining tune sections [{name,start,end,start_bpm,beats_per_bar}]")
    parser.add_argument("--force-demucs", action="store_true", help="Force re-running Demucs")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    wav_path = root / "media" / "segment.wav"
    stems_dir = root / "media" / "stems"
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if not wav_path.exists():
        raise FileNotFoundError(f"Missing {wav_path}. Run pipeline/01_extract_media.py first.")

    # 1. Separate guitar from fiddle with Demucs if available
    guitar_wav = None
    if not args.skip_demucs:
        guitar_wav = run_demucs_separation(wav_path, stems_dir, force=args.force_demucs)

    sr = 22050
    hop_length = 512
    print(f"[step2] Loading audio at {sr} Hz...", flush=True)
    y_full, _ = librosa.load(wav_path, sr=sr, mono=True)
    duration = float(len(y_full) / sr)

    if guitar_wav and guitar_wav.exists():
        y_guitar, _ = librosa.load(guitar_wav, sr=sr, mono=True)
        # Match length
        min_n = min(len(y_full), len(y_guitar))
        y_full = y_full[:min_n]
        y_guitar = y_guitar[:min_n]
        source_used = "demucs_guitar_plus_bass"
    else:
        y_guitar = y_full.copy()
        source_used = "full_mix_filtered"

    # Compute harmonic/percussive separation on guitar track
    y_harm, y_perc = librosa.effects.hpss(y_guitar)

    # Sub-fiddle bass band (75-210 Hz) from a blend of isolated guitar + full mix
    # (Full mix below 190 Hz is guaranteed guitar bass since fiddle bottoms out at G3=196 Hz!)
    y_bass_blend = 0.65 * y_guitar + 0.35 * y_full
    y_bass_band = bandpass_filter(y_bass_blend, sr, 75.0, 215.0, order=4)

    # High-resolution 36-bpo CQT from E2 (MIDI 40) spanning 4 octaves (48 semitones: E2..D#6)
    # Center-pooled per semitone + smooth frequency-shelf EQ to compensate camcorder bass roll-off
    print("[step2] Computing CQT and guitar chroma...", flush=True)
    cqt_bass_36 = np.abs(
        librosa.cqt(
            y_bass_blend,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.midi_to_hz(40),  # E2
            n_bins=144,
            bins_per_octave=36,
        )
    )
    cqt_bass_48 = 0.25 * cqt_bass_36[0::3] + 0.50 * cqt_bass_36[1::3] + 0.25 * cqt_bass_36[2::3]
    bass_freqs = librosa.midi_to_hz(np.arange(40, 88))
    bass_eq = np.clip((185.0 / bass_freqs) ** 0.85, 1.0, 2.8)[:, None]
    cqt_bass = cqt_bass_48 * bass_eq

    # Guitar-focused chroma: compute sharp 36-bpo CQT from E2 (MIDI 40) to E5 (MIDI 76 = 36 semitones),
    # taking exact semitone centers (1::3) to prevent adjacent-semitone bleed, weighting guitar body higher
    cqt_guitar_36 = np.abs(
        librosa.cqt(
            y_harm,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.midi_to_hz(40),  # E2 (pc = 4)
            n_bins=108,                   # 36 semitones * 3 bins/st (E2..D#5)
            bins_per_octave=36,
        )
    )
    cqt_guitar = cqt_guitar_36[1::3]
    # Build 12-bin chroma with octave weighting [1.0 (E2..D#3), 1.15 (E3..D#4), 0.70 (E4..D#5)]
    octave_weights = np.array([1.0] * 12 + [1.15] * 12 + [0.70] * 12)[:, None]
    weighted_cqt = cqt_guitar * octave_weights
    chroma_12 = np.zeros((12, weighted_cqt.shape[1]), dtype=np.float64)
    for b in range(36):
        pc = (40 + b) % 12  # E2 is MIDI 40 -> pc 4
        chroma_12[pc] += weighted_cqt[b]

    # RMS curve (for silence/transition inspection)
    rms = librosa.feature.rms(y=y_full, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Load section definitions if provided, else detect single/multi-section beats
    if args.sections_json and Path(args.sections_json).exists():
        sections_spec = json.loads(Path(args.sections_json).read_text())
    else:
        sections_spec = [
            {"name": "Full MSR Set", "start": 0.0, "end": duration, "start_bpm": 115.0, "beats_per_bar": 4}
        ]

    # Use percussion + bass onset mix for strong guitar rhythm beat tracking
    y_rhythm = 0.5 * y_full + 0.5 * y_guitar

    all_beats = []
    all_bars = []
    section_summaries = []
    global_beat_idx = 0
    global_bar_idx = 0

    for sec in sections_spec:
        s_name = sec["name"]
        s_start = max(0.0, float(sec["start"]))
        s_end = min(duration, float(sec["end"]))
        s_bpm_hint = float(sec.get("start_bpm", 115.0))
        bpb = int(sec.get("beats_per_bar", 1))
        subdiv = int(sec.get("subdivisions_per_beat", 1))
        measure_beats = int(sec.get("measure_beats", 4))
        pickup_beats = int(sec.get("pickup_beats", 0))

        tempo_est, beat_times = analyze_section_beats(
            y_rhythm, sr, s_start, s_end, start_bpm=s_bpm_hint
        )

        # Subdivide quarter-note beats into eighth-note (or finer) slots when subdiv > 1
        med_dt = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
        slot_bounds: list[tuple[float, float, int]] = []
        for i, bt in enumerate(beat_times):
            t_b0 = float(bt)
            t_b1 = float(beat_times[i + 1]) if i + 1 < len(beat_times) else min(s_end, t_b0 + med_dt)
            for k in range(subdiv):
                u0 = t_b0 + (t_b1 - t_b0) * (k / subdiv)
                u1 = t_b0 + (t_b1 - t_b0) * ((k + 1) / subdiv)
                slot_bounds.append((u0, u1, k))

        print(
            f"[step2] Section '{s_name}' [{s_start:.2f}s–{s_end:.2f}s]: "
            f"tempo={tempo_est:.1f} BPM, beats={len(beat_times)}, slots={len(slot_bounds)} (subdiv={subdiv})"
        )

        slots_per_measure = measure_beats * subdiv
        sec_beats = []
        for i, (t0, t1, sub_k) in enumerate(slot_bounds):
            # Bass pitch (allow E2..G3 = 16 semitones so climbing bass runs onto D/G strings are tracked!)
            bass_info = detect_bass_pitch_for_segment(
                y_bass_band, cqt_bass, sr, hop_length, t0, t1, fmin_midi=40, n_bins=16
            )

            # Chroma vector & low-vs-upper energy balance on Demucs guitar stem
            f0 = max(0, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length)))
            f1 = max(f0 + 1, int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length)))
            f1 = min(chroma_12.shape[1], f1)
            c_vec = np.mean(chroma_12[:, f0:f1], axis=1)
            c_max = float(np.max(c_vec)) or 1.0
            c_norm = (c_vec / c_max).tolist()
            top_pcs = [NOTE_NAMES[int(idx)] for idx in np.argsort(c_vec)[::-1][:4]]

            # Bass register (E2..F#3 = bins 0..14) vs Upper harmony (G3..D#5 = bins 15..35)
            f1_g = min(cqt_guitar.shape[1], max(f0 + 1, f1))
            low_e = float(np.mean(cqt_guitar[:15, f0:f1_g])) if f0 < cqt_guitar.shape[1] else 0.0
            high_e = float(np.mean(cqt_guitar[15:, f0:f1_g])) if f0 < cqt_guitar.shape[1] else 0.0
            bass_dom = low_e / (low_e + high_e + 1e-6)

            b_rms = float(np.mean(rms[f0:f1])) if f0 < len(rms) else 0.0

            global_beat_idx += 1
            beat_in_bar = ((i - pickup_beats) % bpb) + 1 if i >= pickup_beats else 0
            bar_local_num = ((i - pickup_beats) // bpb) + 1 if i >= pickup_beats else 0

            # Musical measure & beat subdivision label (e.g. m.1 beat "1", "1&", "2", "2&", ..., "4&")
            measure_num = (i // slots_per_measure) + 1
            pos_in_measure = i % slots_per_measure
            beat_num_in_m = (pos_in_measure // subdiv) + 1
            sub_lbl = f"{beat_num_in_m}" if sub_k == 0 else f"{beat_num_in_m}&"

            beat_obj = {
                "beat_id": global_beat_idx,
                "section": s_name,
                "section_beat_idx": i,
                "bar_local": bar_local_num,
                "beat_in_bar": beat_in_bar,
                "measure_num": measure_num,
                "sub_in_measure": pos_in_measure + 1,
                "slots_per_measure": slots_per_measure,
                "sub_label": sub_lbl,
                "is_offbeat": sub_k != 0,
                "start": round(t0, 3),
                "end": round(t1, 3),
                "rms": round(b_rms, 4),
                "bass_dominance": round(float(bass_dom), 3),
                "bass": bass_info,
                "chroma": [round(v, 3) for v in c_norm],
                "top_pitch_classes": top_pcs,
                "is_bass_run": False,
            }
            sec_beats.append(beat_obj)
            all_beats.append(beat_obj)

        # Second pass: detect single-note eighth-note walking bass runs
        for idx, b in enumerate(sec_beats):
            cur_m = b["bass"].get("midi")
            if cur_m is None:
                continue
            prev_m = sec_beats[idx - 1]["bass"].get("midi") if idx > 0 else None
            next_m = sec_beats[idx + 1]["bass"].get("midi") if idx + 1 < len(sec_beats) else None

            step_from_prev = prev_m is not None and 1 <= abs(cur_m - prev_m) <= 3
            step_to_next = next_m is not None and 1 <= abs(next_m - cur_m) <= 3
            is_chromatic_or_scalar_pass = b["is_offbeat"] and (step_from_prev or step_to_next) and (cur_m != prev_m)
            is_solo_bass_pluck = b["bass_dominance"] >= 0.56 and (b["is_offbeat"] or step_to_next)

            if is_chromatic_or_scalar_pass or is_solo_bass_pluck:
                b["is_bass_run"] = True

        # Group slots into output bars/events (bpb=1 => each eighth-note slot is its own event!)
        bars_map: dict[int, list[dict]] = {}
        for b in sec_beats:
            if b["bar_local"] <= 0:
                continue
            bars_map.setdefault(b["bar_local"], []).append(b)

        sec_bar_count = 0
        for local_num in sorted(bars_map.keys()):
            blist = bars_map[local_num]
            if len(blist) < max(1, bpb // 2):
                continue
            global_bar_idx += 1
            sec_bar_count += 1
            bar_start = blist[0]["start"]
            bar_end = blist[-1]["end"]
            bar_chroma = np.mean([np.array(b["chroma"]) for b in blist], axis=0)
            bar_chroma = bar_chroma / (float(np.max(bar_chroma)) or 1.0)
            bar_top_pcs = [NOTE_NAMES[int(idx)] for idx in np.argsort(bar_chroma)[::-1][:4]]

            bass_votes: dict[str, float] = {}
            for b in blist:
                bn = b["bass"]["note"]
                if not bn:
                    continue
                w = 1.6 if b["beat_in_bar"] == 1 else (1.2 if b["beat_in_bar"] == 3 else 0.85)
                bass_votes[bn] = bass_votes.get(bn, 0.0) + w * max(0.2, b["bass"]["confidence"])
            primary_bass = max(bass_votes.items(), key=lambda kv: kv[1])[0] if bass_votes else None

            is_run_slot = len(blist) == 1 and bool(blist[0].get("is_bass_run"))

            all_bars.append({
                "bar_id": global_bar_idx,
                "section": s_name,
                "section_bar_num": sec_bar_count,
                "measure_num": blist[0]["measure_num"],
                "sub_in_measure": blist[0]["sub_in_measure"],
                "slots_per_measure": blist[0]["slots_per_measure"],
                "sub_label": blist[0]["sub_label"],
                "is_offbeat": blist[0]["is_offbeat"],
                "event_type": "bass_run" if is_run_slot else "chord",
                "bass_dominance": blist[0]["bass_dominance"],
                "beats_per_bar": bpb,
                "start": round(bar_start, 3),
                "end": round(bar_end, 3),
                "duration": round(bar_end - bar_start, 3),
                "primary_bass_note": primary_bass,
                "beat1_bass_note": blist[0]["bass"]["note"],
                "bass_line": [b["bass"]["note"] for b in blist],
                "chroma": [round(float(v), 3) for v in bar_chroma],
                "top_pitch_classes": bar_top_pcs,
                "beat_ids": [b["beat_id"] for b in blist],
                "beats": blist,
            })

        section_summaries.append({
            "name": s_name,
            "start": round(s_start, 3),
            "end": round(s_end, 3),
            "tempo_bpm": round(tempo_est, 2),
            "beats_per_bar": bpb,
            "subdivisions_per_beat": subdiv,
            "slots_per_measure": slots_per_measure,
            "num_beats": len(sec_beats),
            "num_bars": sec_bar_count,
        })

    # Also save compact energy/tempo profile at 0.5s steps for inspection/debugging
    profile_step = 0.5
    profile = []
    for t in np.arange(0, duration, profile_step):
        idx = int(np.argmin(np.abs(rms_times - t)))
        profile.append({"t": round(float(t), 2), "rms": round(float(rms[idx]), 4)})

    out = {
        "source_audio": str(wav_path.relative_to(root)),
        "guitar_isolation": source_used,
        "guitar_stem_path": str(guitar_wav.relative_to(root)) if (guitar_wav and guitar_wav.exists()) else None,
        "duration_sec": round(duration, 3),
        "note_names": NOTE_NAMES,
        "sections": section_summaries,
        "num_beats": len(all_beats),
        "num_bars": len(all_bars),
        "bars": all_bars,
        "energy_profile": profile,
    }
    out_path = data_dir / "audio_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[step2] Saved {out_path} ({len(all_bars)} bars, {len(all_beats)} beats, source={source_used})")


if __name__ == "__main__":
    main()
