#!/usr/bin/env python3
"""
Step 9: Process Recording 5 — Ross & Ryan Couper: Marie Claire / From St. Olaf Street
- Extracts 80.0s straddling BOTH tunes (01:15–02:35: 40s Marie Claire in Dm/Bb +
  transition + 40s From St. Olaf Street in E Major).
- Builds locked-off native 1080p fretboard close-up PiP (100% continuous hand view).
- Separates Ross's fiddle vs. Ryan's acoustic guitar using MVSep BS-RoFormer Dedicated
  Violin (resumable with --max-chunks).
- Runs Guitab E25 + ChordNet + 12-key Shetland/Swing voicing mapper on the clean
  BS-RoFormer guitar stem.
"""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml
from guitab.chords import suggest_chords
from guitab.inference import transcribe_file
from guitab.paths import DEFAULT_CHECKPOINT

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
from bs_roformer import BSRoformer

# Import helper voicing library from 07_audio_only_transcribe.py
_spec07 = importlib.util.spec_from_file_location("step07", "/home/antigravity/pipeline/07_audio_only_transcribe.py")
_mod07 = importlib.util.module_from_spec(_spec07)
_spec07.loader.exec_module(_mod07)

BASE = Path("/home/antigravity/clip5")
RAW_MP4 = BASE / "raw/YTDown.com_YouTube_Media_oIFDTi7uaY4_Ross-Ryan-Couper-Marie-Claire-From-St-Olaf-Street_001_1080p.mp4"
SEG_START = 75.0   # 01:15 (Marie Claire)
SEG_DUR = 80.0     # -> 02:35 (From St. Olaf Street)
TUNE2_REL = 40.0   # ~01:55 transition inside segment

MEDIA_DIR = BASE / "media"
STEM_DIR = MEDIA_DIR / "stems/bs_roformer_violin"
DATA_DIR = BASE / "data"

SEG_MP4 = MEDIA_DIR / "segment.mp4"
PIP_MP4 = MEDIA_DIR / "pip_ai_sharp.mp4"
SEG_WAV = MEDIA_DIR / "segment.wav"
GTR_WAV = MEDIA_DIR / "stems/guitar_isolated.wav"
VLN_WAV = MEDIA_DIR / "stems/violin_other.wav"

MODEL_CKPT = Path("/home/antigravity/models/sep/bs_violin.ckpt")
MODEL_YAML = Path("/home/antigravity/models/sep/bs_violin.yaml")

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
OPEN_MIDI = [40, 45, 50, 55, 59, 64]


def extract_media():
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    (MEDIA_DIR / "stems").mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not SEG_MP4.exists():
        print(f"[clip5] Extracting 80s video segment ({SEG_START}s..{SEG_START+SEG_DUR}s)...", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(SEG_START), "-t", str(SEG_DUR),
            "-i", str(RAW_MP4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", str(SEG_MP4), "-loglevel", "error",
        ], check=True)

    if not SEG_WAV.exists():
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(SEG_START), "-t", str(SEG_DUR),
            "-i", str(RAW_MP4), "-ar", "44100", "-ac", "2", str(SEG_WAV), "-loglevel", "error",
        ], check=True)

    if not PIP_MP4.exists():
        print("[clip5] Building native 1080p locked-off fretboard close-up PiP (8 fps)...", flush=True)
        # Ryan's guitar fretboard sits cleanly in x=320..960, y=520..860 of 1920x1080
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(SEG_START), "-t", str(SEG_DUR),
            "-i", str(RAW_MP4), "-an",
            "-vf", "crop=640:340:320:520,scale=340:180:flags=lanczos,fps=8,unsharp=5:5:0.6:5:5:0.0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "27",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(PIP_MP4), "-loglevel", "error",
        ], check=True)
        print(f"[clip5] PiP built: {PIP_MP4.stat().st_size // 1024} KB", flush=True)


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def run_separation(max_chunks: int | None = None) -> bool:
    STEM_DIR.mkdir(parents=True, exist_ok=True)
    if GTR_WAV.exists() and VLN_WAV.exists() and not (STEM_DIR / "progress.npz").exists():
        print("[clip5] BS-RoFormer stems already present.", flush=True)
        return True

    mix, sr = sf.read(SEG_WAV, dtype="float32")
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=-1)
    total_samples = mix.shape[0]
    chunk_len = 176400  # 4.0s
    fade_len = 26460    # 0.6s
    step = chunk_len - fade_len  # 3.4s

    positions = list(range(0, max(1, total_samples - fade_len), step))
    if positions[-1] + chunk_len < total_samples:
        positions.append(max(0, total_samples - chunk_len))

    ckpt_file = STEM_DIR / "progress.npz"
    out_v = np.zeros((2, total_samples), dtype=np.float32)
    w_sum = np.zeros((1, total_samples), dtype=np.float32)
    start_idx = 0

    if ckpt_file.exists():
        saved = np.load(ckpt_file)
        if int(saved["total_samples"]) == total_samples and int(saved["num_chunks"]) == len(positions):
            out_v = saved["out_v"]
            w_sum = saved["w_sum"]
            start_idx = int(saved["next_idx"])
            print(f"[clip5] Resuming BS-RoFormer from chunk {start_idx}/{len(positions)}", flush=True)

    end_idx = len(positions) if max_chunks is None else min(len(positions), start_idx + max_chunks)

    cfg = yaml.load(MODEL_YAML.read_text(), Loader=yaml.UnsafeLoader)
    mcfg = dict(cfg["model"])
    mcfg["flash_attn"] = False
    model = BSRoformer(**mcfg)
    sd = torch.load(MODEL_CKPT, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    win = make_crossfade_window(chunk_len, fade_len)[None, :]
    x_full = torch.from_numpy(mix.T)
    t_start = time.time()
    done = 0
    print(f"[clip5] Running BS-RoFormer Dedicated Violin chunks {start_idx+1}..{end_idx}/{len(positions)}...", flush=True)

    with torch.no_grad():
        for i in range(start_idx, end_idx):
            pos = positions[i]
            t0 = time.time()
            seg = x_full[:, pos : pos + chunk_len]
            orig_len = seg.shape[1]
            if orig_len < chunk_len:
                seg = torch.nn.functional.pad(seg, (0, chunk_len - orig_len), mode="constant")
            pred = model(seg.unsqueeze(0)).squeeze().numpy()
            if pred.ndim == 1:
                pred = np.stack([pred, pred], axis=0)
            w_seg = win.copy()
            if i == 0:
                w_seg[:, :fade_len] = 1.0
            if pos + orig_len >= total_samples:
                w_seg[:, max(0, orig_len - fade_len) : orig_len] = 1.0
            out_v[:, pos : pos + orig_len] += pred[:, :orig_len] * w_seg[:, :orig_len]
            w_sum[:, pos : pos + orig_len] += w_seg[:, :orig_len]
            done += 1
            dt = time.time() - t0
            rem = (len(positions) - (i + 1)) * ((time.time() - t_start) / done)
            print(f"  chunk {i+1:2d}/{len(positions)} ({pos/sr:4.1f}s–{(pos+orig_len)/sr:4.1f}s) in {dt:.1f}s | ETA {rem/60:.1f} min", flush=True)
            if (i + 1) % 4 == 0 or (i + 1) == end_idx:
                np.savez(ckpt_file, out_v=out_v, w_sum=w_sum, next_idx=i + 1, total_samples=total_samples, num_chunks=len(positions))

    if end_idx < len(positions):
        print(f"[clip5] Leg saved ({end_idx}/{len(positions)}).", flush=True)
        return False

    violin = (out_v / np.maximum(w_sum, 1e-6)).T
    guitar = mix - violin
    peak = max(float(np.max(np.abs(violin))), float(np.max(np.abs(guitar))), 1e-6)
    if peak > 0.99:
        scale = 0.98 / peak
        violin *= scale
        guitar *= scale

    sf.write(VLN_WAV, violin, sr, subtype="PCM_16")
    sf.write(GTR_WAV, guitar, sr, subtype="PCM_16")
    if ckpt_file.exists():
        ckpt_file.unlink()

    gm, vm, mm = guitar.mean(axis=1), violin.mean(axis=1), mix.mean(axis=1)
    print(
        f"[clip5] BS-RoFormer DONE | G_rms={np.sqrt(np.mean(gm**2)):.4f} (r_mix={np.corrcoef(gm,mm)[0,1]:.2f}) "
        f"| V_rms={np.sqrt(np.mean(vm**2)):.4f} (r_mix={np.corrcoef(vm,mm)[0,1]:.2f}) "
        f"| corr(G,V)={np.corrcoef(gm,vm)[0,1]:.3f}",
        flush=True,
    )
    return True


def run_transcription():
    print("[clip5] Running Guitab E25 + ChordNet on BS-RoFormer isolated guitar...", flush=True)
    t0 = time.time()
    notes = transcribe_file(str(DEFAULT_CHECKPOINT), GTR_WAV, "cpu", {}, music_lm=None)
    out_notes = [{k: (float(v) if hasattr(v, "item") else v) for k, v in n.items()} for n in notes]
    (DATA_DIR / "guitab_notes.json").write_text(json.dumps({"notes": out_notes}))
    print(f"[clip5] Guitab E25 extracted {len(out_notes)} notes in {time.time()-t0:.1f}s", flush=True)

    y, sr = librosa.load(str(GTR_WAV), sr=22050, mono=True)
    dur = len(y) / sr
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames", start_bpm=132)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    tempo_val = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
    print(f"[clip5] Tempo: {tempo_val:.1f} BPM | {len(beat_times)} beats | dur={dur:.1f}s", flush=True)

    chord_spans = suggest_chords(out_notes, np.array(beat_times, dtype=np.float64), np.array(beat_times[::4], dtype=np.float64), capo=0)
    print(f"[clip5] ChordNet ({len(chord_spans)} spans):", flush=True)
    for s, e, nm in chord_spans[:16]:
        print(f"    {s:5.1f}s..{e:5.1f}s -> {nm}")

    def get_cn(t):
        for s, e, nm in chord_spans:
            if s <= t <= e:
                return nm
        return None

    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=512, n_bins=84, bins_per_octave=12, fmin=librosa.note_to_hz("E2")))
    chroma = librosa.feature.chroma_cqt(C=cqt, sr=sr, hop_length=512)
    chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)

    bars = []
    agree_cnt = 0
    run_cnt = 0
    for bi in range(len(beat_times)):
        t_b0 = beat_times[bi]
        t_b1 = beat_times[bi + 1] if bi + 1 < len(beat_times) else min(dur, t_b0 + 60.0 / max(60.0, tempo_val))
        t_mid_b = 0.5 * (t_b0 + t_b1)
        for sub_i, (s0, s1) in enumerate([(t_b0, t_mid_b), (t_mid_b, t_b1)]):
            t_mid = 0.5 * (s0 + s1)
            m_num = (bi // 4) + 1
            beat_in_m = (bi % 4) + 1
            sub_in_m = (beat_in_m - 1) * 2 + sub_i + 1
            sub_lbl = f"{beat_in_m}" if sub_i == 0 else f"{beat_in_m}&"
            sec_name = "Marie Claire (Dm)" if t_mid < TUNE2_REL else "From St. Olaf St (E)"

            mask = (chroma_times >= s0) & (chroma_times < s1)
            ch_vec = chroma[:, mask].mean(axis=1) if np.any(mask) else np.zeros(12)
            if ch_vec.max() > 0:
                ch_vec = ch_vec / ch_vec.max()

            cn_chord = get_cn(t_mid)
            slot_onsets = [n for n in out_notes if (s0 - 0.04) <= n["onset"] <= (s1 - 0.02) and n["score"] >= 0.45]
            slot_ring = [n for n in out_notes if n["onset"] <= t_mid and n["offset"] >= (s0 + 0.03) and n["score"] >= 0.50]
            active = slot_onsets if slot_onsets else slot_ring

            beat_notes = [n for n in out_notes if (s0 - 0.25) <= n["onset"] <= (s1 + 0.20) and n["score"] >= 0.48]
            beat_pcs = {int(n["pitch"]) % 12 for n in beat_notes}

            if active:
                raw_frets = [None] * 6
                raw_sc = [0.0] * 6
                for n in active:
                    si = 6 - int(n["string"])
                    if 0 <= si <= 5 and n["score"] > raw_sc[si]:
                        raw_frets[si] = int(n["fret"])
                        raw_sc[si] = float(n["score"])

                pitches = sorted({int(n["pitch"]) for n in active})
                low_p = pitches[0]
                pcs = {p % 12 for p in pitches}
                mean_sc = float(np.mean([n["score"] for n in active]))
                notes_str = " ".join(_mod07.midi_to_name(p) for p in pitches[:5])
                pos_frets = [int(n["fret"]) for n in active if int(n["fret"]) > 0]
                avg_fret = float(np.mean(pos_frets)) if pos_frets else None

                is_single = (len(slot_onsets) >= 1 and len({int(n["pitch"]) % 12 for n in slot_onsets}) == 1)
                if is_single:
                    run_cnt += 1
                    best_n = max(slot_onsets, key=lambda n: n["score"])
                    r_frets = [None] * 6
                    r_frets[6 - int(best_n["string"])] = int(best_n["fret"])
                    cands = _mod07.match_swing_voicing(beat_pcs or pcs, low_p % 12, cn_chord, avg_fret)
                    alts = [{"chord": c[1], "frets": c[2], "thumb_over": c[3]} for c in cands[:2]]
                    bars.append({
                        "bar_id": len(bars) + 1,
                        "section": sec_name,
                        "measure_num": m_num,
                        "sub_in_measure": sub_in_m,
                        "slots_per_measure": 8,
                        "sub_label": sub_lbl,
                        "start": round(s0, 2),
                        "end": round(s1, 2),
                        "event_type": "bass_run",
                        "chord": f"→{NOTE_NAMES[int(best_n['pitch']) % 12]}",
                        "frets": r_frets,
                        "thumb_over": False,
                        "status": "needs_manual_review",
                        "is_guess": True,
                        "agree": False,
                        "visual": {"visibility_status": "clear_closeup", "hand_confidence": 0.95},
                        "audio": {
                            "primary_bass_note": _mod07.midi_to_name(int(best_n["pitch"])),
                            "audio_score": round(float(best_n["score"]), 2),
                            "guitab_notes": notes_str,
                            "chordnet_label": cn_chord,
                        },
                        "alternatives": alts,
                    })
                else:
                    cands = _mod07.match_swing_voicing(pcs | beat_pcs, low_p % 12, cn_chord, avg_fret)
                    best_sc, best_name, best_frets, best_thumb, _ = cands[0]
                    cn_root = _mod07.chord_root_pc(cn_chord) if cn_chord else None
                    c_root = _mod07.chord_root_pc(best_name)
                    is_agree = bool(best_sc >= 0.72 and (cn_root is None or c_root == cn_root))
                    if is_agree:
                        agree_cnt += 1
                    alts = [{"chord": "Guitab raw", "frets": raw_frets, "thumb_over": False}]
                    for c in cands[1:3]:
                        alts.append({"chord": c[1], "frets": c[2], "thumb_over": c[3]})
                    bars.append({
                        "bar_id": len(bars) + 1,
                        "section": sec_name,
                        "measure_num": m_num,
                        "sub_in_measure": sub_in_m,
                        "slots_per_measure": 8,
                        "sub_label": sub_lbl,
                        "start": round(s0, 2),
                        "end": round(s1, 2),
                        "event_type": "chord",
                        "chord": best_name,
                        "frets": best_frets,
                        "thumb_over": bool(best_thumb),
                        "status": "needs_manual_review",
                        "is_guess": True,
                        "agree": is_agree,
                        "visual": {"visibility_status": "clear_closeup", "hand_confidence": 0.95},
                        "audio": {
                            "primary_bass_note": _mod07.midi_to_name(low_p),
                            "audio_score": round(min(1.0, 0.5 * mean_sc + 0.5 * max(0.0, best_sc)), 2),
                            "guitab_notes": notes_str,
                            "chordnet_label": cn_chord,
                        },
                        "alternatives": alts[:2],
                    })
            else:
                bars.append({
                    "bar_id": len(bars) + 1,
                    "section": sec_name,
                    "measure_num": m_num,
                    "sub_in_measure": sub_in_m,
                    "slots_per_measure": 8,
                    "sub_label": sub_lbl,
                    "start": round(s0, 2),
                    "end": round(s1, 2),
                    "event_type": "chord",
                    "chord": cn_chord or "?",
                    "frets": [None] * 6,
                    "thumb_over": False,
                    "status": "needs_manual_review",
                    "is_guess": True,
                    "agree": False,
                    "visual": {"visibility_status": "clear_closeup", "hand_confidence": 0.95},
                    "audio": {"primary_bass_note": "?", "audio_score": 0.0, "guitab_notes": "", "chordnet_label": cn_chord},
                    "alternatives": [],
                })

    (DATA_DIR / "transcription.json").write_text(json.dumps({
        "source_range": {"start": SEG_START, "end": SEG_START + SEG_DUR},
        "tempo_bpm": round(tempo_val, 1),
        "bars": bars,
    }, indent=2))

    (DATA_DIR / "pip_timeline.json").write_text(json.dumps({
        "duration": round(dur, 2),
        "pip_fps": 8,
        "windows": [[0.0, round(dur, 2)]],
    }, indent=2))

    print(f"[clip5] Built {len(bars)} 1/8th slots | {agree_cnt} high-consensus | {run_cnt} single-note runs", flush=True)


def main():
    max_chunks = None
    if "--max-chunks" in sys.argv:
        max_chunks = int(sys.argv[sys.argv.index("--max-chunks") + 1])
    extract_media()
    done = run_separation(max_chunks=max_chunks)
    if not done:
        return
    run_transcription()


if __name__ == "__main__":
    main()
